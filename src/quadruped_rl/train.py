"""Train a PPO walking policy for the Go1.

Example:
    python -m quadruped_rl.train --timesteps 5_000_000 --out runs/main
    python -m quadruped_rl.train --timesteps 1_500_000 --ablate feet_air_time --out runs/no_air
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecNormalize

from quadruped_rl.env import EnvConfig, Go1WalkEnv, RewardWeights

MONITOR_KEYS = ("ep_mean_vx", "command_vx", "fell")


def make_config(ablate: list[str] | None = None, domain_randomization: bool = True) -> EnvConfig:
    weights = RewardWeights()
    for name in ablate or []:
        if not hasattr(weights, name):
            raise ValueError(f"unknown reward term {name!r}")
        setattr(weights, name, 0.0)
    return EnvConfig(rewards=weights, domain_randomization=domain_randomization)


def make_env_fn(cfg: EnvConfig, rank: int, log_dir: Path, seed: int) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        torch.set_num_threads(1)
        env: gym.Env = Go1WalkEnv(cfg)
        env = Monitor(env, str(log_dir / f"monitor_{rank}"), info_keywords=MONITOR_KEYS)
        env.reset(seed=seed + rank)
        return env

    return _init


class WallClockLimit(BaseCallback):
    """Stop training gracefully (the final policy is still saved) after a time budget."""

    def __init__(self, max_minutes: float) -> None:
        super().__init__()
        self.deadline = time.time() + 60.0 * max_minutes

    def _on_step(self) -> bool:
        return time.time() < self.deadline


def build_vec_env(cfg: EnvConfig, n_envs: int, log_dir: Path, seed: int) -> VecEnv:
    fns = [make_env_fn(cfg, i, log_dir, seed) for i in range(n_envs)]
    return SubprocVecEnv(fns, start_method="fork")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/main"))
    p.add_argument("--ablate", nargs="*", default=[], help="reward terms to zero out")
    p.add_argument("--no-dr", action="store_true", help="disable domain randomization")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--checkpoint-every", type=int, default=1_000_000, help="total env steps")
    p.add_argument("--max-minutes", type=float, default=None, help="wall-clock budget")
    args = p.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = make_config(args.ablate, domain_randomization=not args.no_dr)
    (args.out / "config.json").write_text(
        json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "env": asdict(cfg)},
                   indent=2)
    )

    venv = VecNormalize(build_vec_env(cfg, args.n_envs, args.out, args.seed), norm_obs=True,
                        norm_reward=True, clip_obs=10.0, gamma=0.99)
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=1024,  # x4 envs = 4096 transitions per update
        batch_size=1024,
        n_epochs=5,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        max_grad_norm=1.0,
        target_kl=0.03,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
            activation_fn=torch.nn.ELU,
            log_std_init=-1.0,
        ),
        seed=args.seed,
        verbose=0,
        device="cpu",
    )
    t0 = time.time()
    ckpt = CheckpointCallback(
        save_freq=max(1, args.checkpoint_every // args.n_envs),
        save_path=str(args.out / "checkpoints"),
        name_prefix="policy",
        save_vecnormalize=True,
    )
    callbacks: list[BaseCallback] = [ckpt]
    if args.max_minutes is not None:
        callbacks.append(WallClockLimit(args.max_minutes))
    model.learn(total_timesteps=args.timesteps, callback=CallbackList(callbacks),
                progress_bar=False)
    elapsed = time.time() - t0
    done_steps = int(model.num_timesteps)
    model.save(args.out / "policy.zip")
    venv.save(str(args.out / "vecnormalize.pkl"))
    (args.out / "train_time.json").write_text(
        json.dumps({"seconds": elapsed, "timesteps": done_steps,
                    "steps_per_second": done_steps / elapsed}, indent=2)
    )
    print(f"done: {done_steps} steps in {elapsed / 60:.1f} min -> {args.out}")
    venv.close()


if __name__ == "__main__":
    main()
