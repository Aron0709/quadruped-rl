"""Train a PPO walking policy for the Go1.

Example:
    python -m quadruped_rl.train --timesteps 5_000_000 --out runs/main
    python -m quadruped_rl.train --timesteps 1_500_000 --ablate feet_air_time --out runs/no_air
    # rough terrain + pushes + curriculum, fine-tuned from the flat-ground policy
    python -m quadruped_rl.train --env rough --init-from models/go1_ppo --out runs/rough
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecNormalize

from quadruped_rl.env import EnvConfig, Go1WalkEnv, RewardWeights
from quadruped_rl.perceptive import (
    BLIND_OBS_DIM,
    Go1PerceptiveEnv,
    PerceptiveEnvConfig,
    PerceptiveRewardWeights,
    expand_blind_policy,
    scan_statistics,
)
from quadruped_rl.rough import Go1RoughEnv, RoughEnvConfig

MONITOR_KEYS = ("ep_mean_vx", "command_vx", "fell")
ROUGH_MONITOR_KEYS = MONITOR_KEYS + ("terrain", "difficulty", "distance_m", "curriculum_level",
                                     "push_level")


def make_config(ablate: list[str] | None = None, domain_randomization: bool = True,
                env: str = "flat") -> EnvConfig:
    weights = PerceptiveRewardWeights() if env == "perceptive" else RewardWeights()
    for name in ablate or []:
        if not hasattr(weights, name):
            raise ValueError(f"unknown reward term {name!r}")
        setattr(weights, name, 0.0)
    if env == "perceptive":
        return PerceptiveEnvConfig(rewards=weights, domain_randomization=domain_randomization)
    if env == "rough":
        return RoughEnvConfig(rewards=weights, domain_randomization=domain_randomization)
    return EnvConfig(rewards=weights, domain_randomization=domain_randomization)


def make_env_fn(cfg: EnvConfig, rank: int, log_dir: Path, seed: int) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        torch.set_num_threads(1)
        rough = isinstance(cfg, RoughEnvConfig)
        env: gym.Env
        if isinstance(cfg, PerceptiveEnvConfig):
            env = Go1PerceptiveEnv(cfg)
        elif isinstance(cfg, RoughEnvConfig):
            env = Go1RoughEnv(cfg)
        else:
            env = Go1WalkEnv(cfg)
        keys = ROUGH_MONITOR_KEYS if rough else MONITOR_KEYS
        env = Monitor(env, str(log_dir / f"monitor_{rank}"), info_keywords=keys)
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


def _obs_dim(run: Path) -> int:
    import pickle

    with open(run / "vecnormalize.pkl", "rb") as f:
        return int(pickle.load(f).obs_rms.mean.shape[0])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--n-steps", type=int, default=1024, help="rollout length per env")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/main"))
    p.add_argument("--ablate", nargs="*", default=[], help="reward terms to zero out")
    p.add_argument("--no-dr", action="store_true", help="disable domain randomization")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--checkpoint-every", type=int, default=1_000_000, help="total env steps")
    p.add_argument("--max-minutes", type=float, default=None, help="wall-clock budget")
    p.add_argument("--env", choices=("flat", "rough", "perceptive"), default="flat")
    p.add_argument("--init-from", type=Path, default=None,
                   help="run dir with policy.zip + vecnormalize.pkl to fine-tune from")
    p.add_argument("--start-level", type=int, default=0,
                   help="initial terrain-curriculum level (fine-tuning from a curriculum run)")
    p.add_argument("--terrain-probs", type=float, nargs=4, default=None,
                   metavar=("FLAT", "SLOPE", "STAIRS", "ROUGH"),
                   help="terrain sampling probabilities (rough/perceptive envs)")
    p.add_argument("--hard-stairs-prob", type=float, default=0.0,
                   help="perceptive env: share of stair episodes at 6.6-10.2 cm off-curriculum")
    p.add_argument("--stairs-push-scale", type=float, default=None,
                   help="perceptive env: scale of the random pushes on stairs")
    p.add_argument("--actuator-mode", default="model", choices=("model", "nonideal", "net"),
                   help="motor model in the simulator (rough/perceptive envs)")
    p.add_argument("--init-log-std", type=float, default=-1.2,
                   help="reset the action noise when fine-tuning (exploration on new terrain)")
    args = p.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = make_config(args.ablate, domain_randomization=not args.no_dr, env=args.env)
    if isinstance(cfg, RoughEnvConfig):
        cfg.start_level = args.start_level
        cfg.actuator.mode = args.actuator_mode
    if isinstance(cfg, PerceptiveEnvConfig):
        cfg.hard_stairs_prob = args.hard_stairs_prob
        if args.stairs_push_scale is not None:
            cfg.stairs_push_scale = args.stairs_push_scale
        if args.terrain_probs is not None:
            cfg.terrain_probs = tuple(args.terrain_probs)  # type: ignore[assignment]
    (args.out / "config.json").write_text(
        json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "env": asdict(cfg)},
                   indent=2)
    )

    raw_venv = build_vec_env(cfg, args.n_envs, args.out, args.seed)
    ppo_kwargs: dict[str, Any] = dict(
        n_steps=args.n_steps,  # x n_envs transitions per update (1024 x 4 = 4096)
        batch_size=1024,
        n_epochs=5,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        max_grad_norm=1.0,
        target_kl=0.03,
        seed=args.seed,
        verbose=0,
        device="cpu",
    )
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 128], vf=[256, 128]),
        activation_fn=torch.nn.ELU,
        log_std_init=-1.0,
    )
    expand = (args.init_from is not None and isinstance(cfg, PerceptiveEnvConfig)
              and _obs_dim(args.init_from) == BLIND_OBS_DIM)
    if expand:
        # Blind -> perceptive: zero-initialised scan inputs, rescaled action layer, blind
        # normalizer statistics plus scan statistics measured on random terrains.
        venv = VecNormalize(raw_venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, policy_kwargs=policy_kwargs, **ppo_kwargs)
        expand_blind_policy(model, args.init_from, venv,
                            new_action_scale=cfg.action_scale)
        mean, var = scan_statistics(5000, seed=args.seed)
        rms: Any = venv.obs_rms
        rms.mean[BLIND_OBS_DIM:] = mean
        rms.var[BLIND_OBS_DIM:] = var
        with torch.no_grad():
            model.policy.log_std.fill_(args.init_log_std)
    elif args.init_from is not None:
        # Fine-tune: keep the flat policy's weights and its observation statistics.
        venv = VecNormalize.load(str(args.init_from / "vecnormalize.pkl"), raw_venv)
        venv.training, venv.norm_reward = True, True
        model = PPO.load(args.init_from / "policy.zip", env=venv, custom_objects=ppo_kwargs,
                         **{k: v for k, v in ppo_kwargs.items() if k in ("device", "seed")})
        with torch.no_grad():
            model.policy.log_std.fill_(args.init_log_std)
    else:
        venv = VecNormalize(raw_venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, policy_kwargs=policy_kwargs, **ppo_kwargs)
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
