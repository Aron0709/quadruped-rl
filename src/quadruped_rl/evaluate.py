"""Evaluate a trained policy (and a random baseline), plot learning curves, render a GIF.

Example:
    python -m quadruped_rl.evaluate --run runs/main --episodes 20 --gif media/go1_walk.gif
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from quadruped_rl.env import EnvConfig, Go1WalkEnv

Policy = Callable[[NDArray[np.float32]], NDArray[np.float32]]


@dataclass
class EpisodeStats:
    command_vx: float
    mean_vx: float
    distance_m: float
    fell: bool
    steps: int
    ep_return: float
    mean_power_w: float  # mean absolute mechanical power sum_j |tau_j * qdot_j|


def load_policy(run: Path, checkpoint: str | None = None) -> Policy:
    """Load a PPO policy and its observation normalizer as a plain obs -> action function."""
    from stable_baselines3 import PPO

    if checkpoint is None:
        model_path, norm_path = run / "policy.zip", run / "vecnormalize.pkl"
    else:
        model_path = run / "checkpoints" / f"policy_{checkpoint}_steps.zip"
        norm_path = run / "checkpoints" / f"policy_vecnormalize_{checkpoint}_steps.pkl"
    model = PPO.load(model_path, device="cpu")
    with open(norm_path, "rb") as f:
        vecnorm = pickle.load(f)
    mean, var = vecnorm.obs_rms.mean, vecnorm.obs_rms.var
    clip, eps = vecnorm.clip_obs, vecnorm.epsilon

    def policy(obs: NDArray[np.float32]) -> NDArray[np.float32]:
        norm = np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)
        action, _ = model.predict(norm, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return policy


def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)

    def policy(obs: NDArray[np.float32]) -> NDArray[np.float32]:
        return rng.uniform(-1.0, 1.0, size=12).astype(np.float32)

    return policy


def zero_policy(obs: NDArray[np.float32]) -> NDArray[np.float32]:
    """Hold the default stance (a 'do nothing' baseline)."""
    return np.zeros(12, dtype=np.float32)


def run_episode(env: Go1WalkEnv, policy: Policy, seed: int, command_vx: float | None = None,
                frames: list[NDArray[np.uint8]] | None = None,
                frame_every: int = 2) -> EpisodeStats:
    obs, _ = env.reset(seed=seed, options={"command_vx": command_vx})
    start_x = float(env.data.qpos[0])
    ret, vx_sum, power_sum, steps, fell = 0.0, 0.0, 0.0, 0, False
    while True:
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += r
        steps += 1
        vx_sum += info["forward_velocity"]
        power_sum += float(np.sum(np.abs(env.data.actuator_force * env.data.qvel[6:])))
        if frames is not None and steps % frame_every == 0:
            img = env.render()
            if img is not None:
                frames.append(img)
        if term or trunc:
            fell = bool(term)
            break
    return EpisodeStats(
        command_vx=float(env._command[0]),
        mean_vx=vx_sum / steps,
        distance_m=float(env.data.qpos[0]) - start_x,
        fell=fell,
        steps=steps,
        ep_return=ret,
        mean_power_w=power_sum / steps,
    )


def evaluate(policy: Policy, episodes: int, cfg: EnvConfig | None = None, seed0: int = 1000,
             command_vx: float | None = None) -> dict[str, float]:
    env = Go1WalkEnv(cfg)
    stats = [run_episode(env, policy, seed0 + i, command_vx) for i in range(episodes)]
    env.close()
    vx = np.array([s.mean_vx for s in stats])
    cmd = np.array([s.command_vx for s in stats])
    return {
        "episodes": episodes,
        "mean_forward_speed_mps": float(vx.mean()),
        "std_forward_speed_mps": float(vx.std()),
        "mean_command_mps": float(cmd.mean()),
        "mean_abs_tracking_error_mps": float(np.abs(vx - cmd).mean()),
        "fall_rate": float(np.mean([s.fell for s in stats])),
        "mean_distance_m": float(np.mean([s.distance_m for s in stats])),
        "mean_return": float(np.mean([s.ep_return for s in stats])),
        "mean_episode_seconds": float(np.mean([s.steps for s in stats])) * env.cfg.control_dt,
        "mean_mech_power_w": float(np.mean([s.mean_power_w for s in stats])),
    }


def load_monitor(run: Path) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (cumulative env steps, episode return, episode mean v_x) ordered by wall time."""
    import pandas as pd

    files = sorted(glob.glob(str(run / "monitor_*.monitor.csv")))
    df = pd.concat([pd.read_csv(f, skiprows=1) for f in files]).sort_values("t")
    steps = df["l"].cumsum().to_numpy(dtype=float)
    return steps, df["r"].to_numpy(dtype=float), df["ep_mean_vx"].to_numpy(dtype=float)


def _smooth(y: NDArray[np.float64], k: int = 50) -> NDArray[np.float64]:
    k = max(1, min(k, len(y)))
    return np.convolve(y, np.ones(k) / k, mode="valid")


def plot_learning_curves(runs: dict[str, Path], out: Path,
                         mark_steps: float | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, run in runs.items():
        steps, ret, vx = load_monitor(run)
        k = 50
        axes[0].plot(steps[k - 1:] / 1e6, _smooth(ret, k), label=label, lw=1.6)
        axes[1].plot(steps[k - 1:] / 1e6, _smooth(vx, k), label=label, lw=1.6)
    axes[0].set(xlabel="environment steps (millions)", ylabel="episode return",
                title="Episode return (50-episode moving avg)")
    axes[1].set(xlabel="environment steps (millions)", ylabel="mean forward velocity [m/s]",
                title="Forward velocity (command ~ U[0.3, 1.0] m/s)")
    axes[1].axhline(0.65, color="grey", ls="--", lw=1, label="mean command")
    for ax in axes:
        if mark_steps is not None:
            ax.axvline(mark_steps / 1e6, color="tab:red", ls=":", lw=1, label="released checkpoint")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def render_gif(policy: Policy, out: Path, seconds: float = 8.0, command_vx: float = 0.8,
               size: tuple[int, int] = (255, 340), fps: int = 25, seed: int = 7) -> EpisodeStats:
    import imageio.v2 as imageio

    cfg = EnvConfig(episode_seconds=seconds, domain_randomization=False)
    env = Go1WalkEnv(cfg, render_mode="rgb_array", render_size=size)
    frames: list[NDArray[np.uint8]] = []
    stats = run_episode(env, policy, seed, command_vx, frames=frames, frame_every=50 // fps)
    env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, list(frames),  # type: ignore[arg-type]
                    duration=1000 / fps, loop=0)
    imageio.imwrite(out.with_suffix(".png"), frames[len(frames) // 2])
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/main"))
    p.add_argument("--checkpoint", default=None, help="e.g. 2000000 (mid-training ckpt)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--baselines", action="store_true", help="also evaluate random/zero policies")
    p.add_argument("--gif", type=Path, default=None)
    p.add_argument("--plot", type=Path, default=None)
    p.add_argument("--compare", nargs="*", default=[], help="label=run_dir pairs for the plot")
    p.add_argument("--out", type=Path, default=None, help="write metrics JSON here")
    p.add_argument("--plot-only", action="store_true", help="only draw the learning curves")
    p.add_argument("--mark-steps", type=float, default=None, help="vertical line on the plot")
    args = p.parse_args(argv)

    if args.plot_only:
        plot_learning_curves({"PPO (full reward)": args.run}, args.plot or Path("media/curve.png"),
                             args.mark_steps)
        return
    results: dict[str, object] = {}
    policy = load_policy(args.run, args.checkpoint)
    results["ppo"] = evaluate(policy, args.episodes)
    results["ppo_no_domain_rand"] = evaluate(
        policy, args.episodes, EnvConfig(domain_randomization=False))
    if args.baselines:
        results["random"] = evaluate(random_policy(), args.episodes)
        results["stand_still"] = evaluate(zero_policy, args.episodes)
    if args.gif is not None:
        results["gif_episode"] = asdict(render_gif(policy, args.gif))
    if args.plot is not None:
        runs = {"full reward": args.run}
        for pair in args.compare:
            label, path = pair.split("=", 1)
            runs[label] = Path(path)
        plot_learning_curves(runs, args.plot, args.mark_steps)
    text = json.dumps(results, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
