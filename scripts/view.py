"""Live MuJoCo viewer: a trained policy walking over flat ground, a slope, stairs and rough terrain.

The terrains are cycled one episode after the other. The heightfield is rewritten in place on
every reset, so the viewer is told to re-upload it (``viewer.update_hfield``).

Examples (on macOS the passive viewer needs ``mjpython``, which ships with the mujoco wheel):
    mjpython scripts/view.py --policy models/go1_perceptive
    mjpython scripts/view.py --policy models/go1_rough_s0 --terrains stairs --step-height 0.075
    python scripts/view.py --policy models/go1_perceptive          # Linux / Windows
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from quadruped_rl.eval_rough import eval_config, is_perceptive, make_env, stairs_difficulty
from quadruped_rl.evaluate import load_policy

DEFAULT_DIFFICULTY = {"flat": 0.0, "slope": 0.5, "stairs": 0.5, "rough": 0.5}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", type=Path, default=Path("models/go1_perceptive"),
                   help="run dir with policy.zip + vecnormalize.pkl")
    p.add_argument("--terrains", nargs="+", default=["flat", "slope", "stairs", "rough"],
                   choices=("flat", "slope", "stairs", "rough"))
    p.add_argument("--difficulty", type=float, default=None,
                   help="terrain difficulty in [0, 1] (default: 0.5 = 11.5 deg / 7.5 cm / 4 cm)")
    p.add_argument("--step-height", type=float, default=None, help="stairs step height (m)")
    p.add_argument("--command", type=float, default=0.6, help="forward speed command (m/s)")
    p.add_argument("--seconds", type=float, default=15.0, help="episode length per terrain")
    p.add_argument("--episodes", type=int, default=0, help="stop after N episodes (0 = forever)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import mujoco.viewer

    policy = load_policy(args.policy)
    env = make_env(eval_config(episode_seconds=args.seconds,
                               perceptive=is_perceptive(args.policy)))
    dt = env.cfg.control_dt
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.5, -15.0, 120.0
        episode = 0
        while viewer.is_running() and (args.episodes == 0 or episode < args.episodes):
            terrain = args.terrains[episode % len(args.terrains)]
            d = DEFAULT_DIFFICULTY[terrain] if args.difficulty is None else args.difficulty
            if terrain == "stairs" and args.step_height is not None:
                d = stairs_difficulty(args.step_height)
            obs, info = env.reset(seed=args.seed + episode,
                                  options={"terrain": terrain, "difficulty": d,
                                           "command_vx": args.command})
            viewer.update_hfield(env._hfield_id)  # noqa: SLF001 - heightfield changed in place
            print(f"episode {episode}: {terrain} difficulty {d:.2f} "
                  f"{ {k: round(v, 3) for k, v in info.items() if k.endswith(('_m', '_deg'))} }",
                  flush=True)
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                obs, _, term, trunc, _ = env.step(policy(obs))
                done = term or trunc
                with viewer.lock():
                    viewer.cam.lookat[:] = env.data.qpos[:3]
                viewer.sync()
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
            if term:
                print("  fell", flush=True)
            episode += 1
    env.close()


if __name__ == "__main__":
    main()
