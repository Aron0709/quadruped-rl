"""Compare policies on rough terrain and under pushes (same terrains, same seeds for every policy).

Example:
    python -m quadruped_rl.eval_rough --policy flat=models/go1_ppo \\
        --policy curriculum=models/go1_rough_s0 --seeds 50 --out results/rough_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quadruped_rl.evaluate import Policy, load_policy
from quadruped_rl.recovery import recover
from quadruped_rl.rough import Go1RoughEnv, PushConfig, RoughEnvConfig, terrain_params

# (name, terrain, difficulty in [0, 1]); parameters are recorded in the results.
TERRAIN_SUITE: tuple[tuple[str, str, float], ...] = (
    ("flat", "flat", 0.0),
    ("slope_low", "slope", 0.25),
    ("slope_mid", "slope", 0.5),
    ("slope_high", "slope", 1.0),
    ("stairs_low", "stairs", 0.25),
    ("stairs_mid", "stairs", 0.5),
    ("stairs_high", "stairs", 1.0),
    ("rough_mid", "rough", 0.5),
    ("rough_high", "rough", 1.0),
)
PUSH_FORCES_N: tuple[float, ...] = (0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0)
RECOVERY_FORCES_N: tuple[float, ...] = (250.0, 400.0)


def eval_config(episode_seconds: float = 20.0) -> RoughEnvConfig:
    """Evaluation env: DR and actuator model on, no random pushes, no curriculum."""
    return RoughEnvConfig(episode_seconds=episode_seconds, curriculum=False,
                          push=PushConfig(enabled=False))


def run(env: Go1RoughEnv, policy: Policy, seed: int, options: dict[str, Any]) -> dict[str, float]:
    obs, _ = env.reset(seed=seed, options=options)
    x0 = float(env.data.qpos[0])
    steps, fell = 0, False
    while True:
        obs, _, term, trunc, _ = env.step(policy(obs))
        steps += 1
        if term or trunc:
            fell = bool(term)
            break
    return {"fell": float(fell), "distance_m": float(env.data.qpos[0]) - x0,
            "seconds": steps * env.cfg.control_dt}


def terrain_suite(policy: Policy, seeds: int, command_vx: float = 0.6,
                  suite: tuple[tuple[str, str, float], ...] = TERRAIN_SUITE,
                  seed0: int = 10_000) -> dict[str, dict[str, Any]]:
    cfg = eval_config()
    env = Go1RoughEnv(cfg)
    goal = 0.5 * command_vx * cfg.episode_seconds
    out: dict[str, dict[str, Any]] = {}
    for name, kind, d in suite:
        eps = [run(env, policy, seed0 + i, {"terrain": kind, "difficulty": d,
                                            "command_vx": command_vx}) for i in range(seeds)]
        fell = np.array([e["fell"] for e in eps])
        dist = np.array([e["distance_m"] for e in eps])
        secs = np.array([e["seconds"] for e in eps])
        out[name] = {
            "terrain": kind, "difficulty": d, **terrain_params(kind, d, cfg.terrain),
            "episodes": seeds,
            # success: the full 20 s without a fall AND at least half the commanded distance
            "success_rate": float(np.mean((fell == 0) & (dist >= goal))),
            "fall_rate": float(fell.mean()),
            "falls_per_minute": float(fell.sum() / (secs.sum() / 60.0)),
            "mean_distance_m": float(dist.mean()),
            "std_distance_m": float(dist.std()),
        }
    env.close()
    return out


def push_sweep(policy: Policy, seeds: int, forces: tuple[float, ...] = PUSH_FORCES_N,
               command_vx: float = 0.6, push_time: float = 3.0,
               seed0: int = 20_000) -> dict[str, dict[str, float]]:
    """Lateral push (0.2 s) at t = 3 s on flat ground; recovered = no fall within 8 s."""
    env = Go1RoughEnv(eval_config(episode_seconds=8.0))
    out: dict[str, dict[str, float]] = {}
    for f in forces:
        eps = []
        for i in range(seeds):
            sign = 1.0 if i % 2 == 0 else -1.0  # half the pushes to the left, half to the right
            eps.append(run(env, policy, seed0 + i, {"terrain": "flat", "command_vx": command_vx,
                                                    "pushes": [(push_time, 0.0, sign * f)]}))
        fell = np.array([e["fell"] for e in eps])
        out[f"{f:g}"] = {"force_n": f, "impulse_ns": f * env.cfg.push.duration_s,
                         "episodes": seeds, "recovery_rate": float(1.0 - fell.mean())}
    env.close()
    return out


def fall_recovery_eval(policy: Policy, seeds: int, forces: tuple[float, ...] = RECOVERY_FORCES_N,
                       seed0: int = 30_000) -> dict[str, dict[str, float]]:
    """Strong lateral push at t = 3 s; on a fall the scripted get-up takes over, then the walking
    policy resumes. 'walking_again' = upright after the get-up and no new fall for 4 s."""
    env = Go1RoughEnv(eval_config(episode_seconds=30.0))
    out: dict[str, dict[str, float]] = {}
    for f in forces:
        n_fell = n_up = n_walk = 0
        getup_s: list[float] = []
        for i in range(seeds):
            sign = 1.0 if i % 2 == 0 else -1.0
            obs, _ = env.reset(seed=seed0 + i, options={
                "terrain": "flat", "command_vx": 0.6, "pushes": [(3.0, 0.0, sign * f)]})
            fell = False
            for _ in range(int(6.0 / env.cfg.control_dt)):
                obs, _, term, _, _ = env.step(policy(obs))
                if term:
                    fell = True
                    break
            if not fell:
                continue
            n_fell += 1
            ok, secs = recover(env)
            if not ok:
                continue
            n_up += 1
            getup_s.append(secs)
            env._prev_action = np.zeros(12)  # noqa: SLF001
            obs = env._obs()  # noqa: SLF001
            walked = True
            for _ in range(int(4.0 / env.cfg.control_dt)):
                obs, _, term, _, _ = env.step(policy(obs))
                if term:
                    walked = False
                    break
            n_walk += walked
        out[f"{f:g}"] = {
            "force_n": f, "episodes": seeds, "falls": n_fell,
            "getup_success_rate": n_up / n_fell if n_fell else float("nan"),
            "walking_again_rate": n_walk / n_fell if n_fell else float("nan"),
            "mean_getup_seconds": float(np.mean(getup_s)) if getup_s else float("nan"),
        }
    env.close()
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", action="append", required=True, help="label=run_dir")
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--out", type=Path, default=Path("results/rough_eval.json"))
    p.add_argument("--gif", type=Path, default=None, help="render the comparison GIF only")
    args = p.parse_args(argv)

    if args.gif is not None:
        pols = {}
        for pair in args.policy:
            label, path = pair.split("=", 1)
            pols[label] = load_policy(Path(path))
        print(json.dumps(render_comparison(pols, args.gif), indent=2))
        return

    results: dict[str, Any] = {"seeds": args.seeds, "command_vx": 0.6, "policies": {}}
    for pair in args.policy:
        label, path = pair.split("=", 1)
        pol = load_policy(Path(path))
        results["policies"][label] = {
            "run": path,
            "terrains": terrain_suite(pol, args.seeds),
            "pushes": push_sweep(pol, args.seeds),
            "fall_recovery": fall_recovery_eval(pol, args.seeds),
        }
        print(label, json.dumps(results["policies"][label], indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))



# ------------------------------------------------------------------ GIF
GIF_SCENES: tuple[tuple[str, dict[str, Any], float], ...] = (
    ("11.5 deg slope", {"terrain": "slope", "difficulty": 0.5}, 10.0),
    ("4 cm rough", {"terrain": "rough", "difficulty": 0.5}, 8.0),
    ("5 cm stairs", {"terrain": "stairs", "difficulty": 0.25}, 10.0),
    ("lateral push 75 N", {"terrain": "flat", "pushes": [(2.0, 0.0, 75.0)]}, 5.0),
)


def _label(img: NDArray[np.uint8], text: str, color: tuple[int, int, int]) -> NDArray[np.uint8]:
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, im.width, 18), fill=(0, 0, 0))
    draw.text((5, 3), text, fill=color)
    return np.asarray(im)


def render_scene(policy: Policy, options: dict[str, Any], seconds: float, title: str,
                 size: tuple[int, int], frame_every: int, seed: int,
                 ) -> tuple[list[NDArray[np.uint8]], bool]:
    """Frames of one policy in one scene. After a fall the sim keeps running for 1 s, then the
    last frame is frozen and marked FELL."""
    # Same randomized physics + actuator model as the evaluation (eval_config).
    cfg = RoughEnvConfig(episode_seconds=seconds, curriculum=False, push=PushConfig(enabled=False))
    env = Go1RoughEnv(cfg, render_mode="rgb_array", render_size=size)
    env.camera = (1.7, 115.0, -12.0)
    obs, _ = env.reset(seed=seed, options={"command_vx": 0.6, **options})
    frames: list[NDArray[np.uint8]] = []
    fell_at: int | None = None
    n = int(seconds / cfg.control_dt)
    for i in range(n):
        obs, _, term, _, _ = env.step(policy(obs))
        if term and fell_at is None:
            fell_at = i
        if i % frame_every == 0:
            if fell_at is not None and i > fell_at + 50:
                frames.append(_label(frames[-1], f"{title}: FELL", (255, 80, 80)))
                continue
            img = env.render()
            assert img is not None
            if env._push_until > env._time():  # noqa: SLF001
                img = _push_arrow(img)
            color = (255, 80, 80) if fell_at is not None else (255, 255, 255)
            frames.append(_label(img, title + (": FELL" if fell_at is not None else ""), color))
    env.close()
    return frames, fell_at is not None


def _push_arrow(img: NDArray[np.uint8]) -> NDArray[np.uint8]:
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.text((w // 2 - 20, h - 22), "PUSH!", fill=(255, 220, 0))
    return np.asarray(im)


def render_comparison(policies: dict[str, Policy], out: Path, size: tuple[int, int] = (180, 240),
                      fps: int = 10, seed: int = 10_002) -> dict[str, dict[str, bool]]:
    """Side-by-side GIF (one column per policy) of the GIF_SCENES, one after the other."""
    import imageio.v2 as imageio

    every = 50 // fps
    all_frames: list[NDArray[np.uint8]] = []
    outcome: dict[str, dict[str, bool]] = {}
    for scene, opts, secs in GIF_SCENES:
        cols = []
        outcome[scene] = {}
        for label, pol in policies.items():
            frames, fell = render_scene(pol, opts, secs, f"{label} | {scene}", size, every, seed)
            cols.append(frames)
            outcome[scene][label] = fell
        sep = np.full((size[0], 4, 3), 255, dtype=np.uint8)
        for k in range(min(len(c) for c in cols)):
            row: list[NDArray[np.uint8]] = []
            for c in cols:
                row += [c[k], sep]
            all_frames.append(np.concatenate(row[:-1], axis=1))
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, all_frames, duration=1000 / fps, loop=0)  # type: ignore[arg-type]
    return outcome


def render_getup(policy: Policy, out: Path, force: float = 400.0, seed: int = 30_000,
                 size: tuple[int, int] = (240, 320), fps: int = 12) -> bool:
    """GIF: walk, get knocked over by a strong push, scripted get-up, walk on."""
    import imageio.v2 as imageio

    from quadruped_rl.recovery import GetUpController

    every = 50 // fps
    cfg = eval_config(episode_seconds=30.0)
    env = Go1RoughEnv(cfg, render_mode="rgb_array", render_size=size)
    env.camera = (1.6, 115.0, -15.0)
    obs, _ = env.reset(seed=seed, options={"terrain": "flat", "command_vx": 0.6,
                                           "pushes": [(2.0, 0.0, force)]})
    frames: list[NDArray[np.uint8]] = []
    mode, k, ctrl, after = "walk", 0, GetUpController(), 0
    while k < int(14.0 / cfg.control_dt):
        if mode == "walk":
            obs, _, term, _, _ = env.step(policy(obs))
            if term and after == 0:
                mode = "fallen"
        elif mode == "fallen":  # let the fall play out for 0.6 s
            env.step(np.zeros(12))
            after += 1
            if after > 30:
                mode = "getup"
                ctrl.start(env)
        else:
            env._simulate(np.clip(ctrl.target(env), env._ctrl_low, env._ctrl_high))  # noqa: SLF001
            env._step += 1  # noqa: SLF001
            if ctrl.phase == "done":
                mode = "walk"
                env._prev_action = np.zeros(12)  # noqa: SLF001
                obs = env._obs()  # noqa: SLF001
        if k % every == 0:
            img = env.render()
            assert img is not None
            text = {"walk": "walking policy", "fallen": f"pushed {force:g} N -> fell",
                    "getup": f"scripted get-up: {ctrl.phase}"}[mode]
            frames.append(_label(img, text, (255, 255, 255)))
        k += 1
    up = GetUpController.is_upright(env)
    env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=1000 / fps, loop=0)  # type: ignore[arg-type]
    return up


def plot_curriculum(runs: dict[str, Path], out: Path, k: int = 100) -> None:
    """Training curves of the curriculum runs: mean terrain level, push level, fall rate."""
    import glob

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for label, run in runs.items():
        files = sorted(glob.glob(str(run / "monitor_*.monitor.csv")))
        df = pd.concat([pd.read_csv(f, skiprows=1) for f in files]).sort_values("t")
        steps = df["l"].cumsum().to_numpy(dtype=float) / 1e6
        for ax, col in zip(axes, ("curriculum_level", "push_level", "fell"), strict=True):
            y = df[col].to_numpy(dtype=float)
            kk = max(1, min(k, len(y)))
            ax.plot(steps[kk - 1:], np.convolve(y, np.ones(kk) / kk, mode="valid"), label=label)
    titles = ("mean terrain level (slope/stairs/rough, 0-9)", "push level (0-9)",
              "fall rate per episode")
    for ax, title in zip(axes, titles, strict=True):
        ax.set(xlabel="fine-tuning env steps (millions)", title=title)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
