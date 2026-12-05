"""Perceptive locomotion: the rough-terrain env plus a terrain height scan in the observation.

:class:`Go1PerceptiveEnv` extends :class:`~quadruped_rl.rough.Go1RoughEnv` with

* a **height scan**: terrain heights sampled on a grid of points around and ahead of the robot
  (rotated with the robot's heading), read from the heightfield, with per-point measurement noise
  and a per-episode bias. It is appended to the 48-d blind observation, so a blind policy can be
  turned into a perceptive one by zero-initialising the new input weights
  (:func:`expand_blind_policy`);
* a **forward-progress reward** that is linear in the forward speed (so standing in front of a
  step is clearly worse than trying), and a stronger velocity-tracking weight;
* a **stair-heavy curriculum**: stairs are sampled most often, and a terrain level also goes
  *down* when the robot covers too little distance (not only when it falls), so "stop in front
  of the stairs" no longer keeps a level;
* a **collision penalty** for thigh / calf contacts with the ground (round 2: on 6-7.5 cm
  stairs the rear thighs and calves caught on the step edges and the robot got stuck halfway);
* a larger **action scale** (0.45 instead of 0.3 rad per unit action), so the feet can be lifted
  high enough for 10-12 cm steps. :func:`expand_blind_policy` rescales the output layer so that
  the expanded policy initially commands the same joint targets as the blind one.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quadruped_rl.env import FloatArray, ObsArray, RewardWeights
from quadruped_rl.rough import Go1RoughEnv, PushConfig, RoughEnvConfig

BLIND_OBS_DIM = 48
PREV_ACTION_SLICE = slice(30, 42)  # previous action inside the 48-d blind observation


@dataclass
class ScanConfig:
    xs: tuple[float, ...] = tuple(np.round(np.arange(-0.4, 0.81, 0.1), 3))  # body x (forward)
    ys: tuple[float, ...] = tuple(np.round(np.arange(-0.3, 0.31, 0.1), 3))  # body y (left)
    offset: float = 0.28  # nominal trunk height; obs = base_z - offset - ground height
    noise: float = 0.02  # uniform per-point noise per step (m)
    bias: float = 0.02  # uniform per-episode offset of the whole scan (m)
    clip: float = 1.0

    @property
    def n_points(self) -> int:
        return len(self.xs) * len(self.ys)


@dataclass
class PerceptiveRewardWeights(RewardWeights):
    tracking_lin_vel: float = 2.0
    forward_progress: float = 1.0  # clip(v_x world / command, -1, 1): linear, no plateau at v=0
    feet_clearance: float = 0.25  # swing feet: height above the ground below them, up to 8 cm
    collision: float = -1.0  # per thigh / knee contact with the ground


@dataclass
class PerceptiveEnvConfig(RoughEnvConfig):
    scan: ScanConfig = field(default_factory=ScanConfig)
    rewards: RewardWeights = field(default_factory=PerceptiveRewardWeights)
    action_scale: float = 0.45
    terrain_probs: tuple[float, float, float, float] = (0.15, 0.15, 0.5, 0.2)
    demote_fraction: float = 0.25  # level goes down if distance < this * cmd * T (or a fall)
    # Fewer, capped pushes than the blind run (every 2-4 s, up to 120 N): there the push level
    # settled where ~40 % of episodes ended in a fall, which kept demoting the terrain levels.
    push: PushConfig = field(default_factory=lambda: PushConfig(interval_s=(5.0, 9.0),
                                                                max_force_n=(0.0, 80.0)))
    stairs_push_scale: float = 0.5  # weaker random pushes on stairs, so falls there mostly
    # come from the steps themselves and the stair level is not held down by the push level
    # Round 2: a share of the stair episodes ignores the curriculum and uses a step height drawn
    # from hard_stairs_range (6.6-10.2 cm), so the policy keeps seeing the steps it fails on
    # even while the stair level is stuck low. These episodes do not change the level.
    hard_stairs_prob: float = 0.0
    hard_stairs_range: tuple[float, float] = (0.4, 0.8)


class Go1PerceptiveEnv(Go1RoughEnv):
    """Rough-terrain env whose observation is ``[blind 48-d obs, height scan]``."""

    cfg: PerceptiveEnvConfig

    def __init__(self, config: PerceptiveEnvConfig | None = None,
                 render_mode: str | None = None,
                 render_size: tuple[int, int] = (480, 640)) -> None:
        cfg = config or PerceptiveEnvConfig()
        super().__init__(cfg, render_mode=render_mode, render_size=render_size)
        sc = cfg.scan
        gx, gy = np.meshgrid(np.asarray(sc.xs), np.asarray(sc.ys), indexing="ij")
        self._scan_body = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (n, 2) in body yaw frame
        from gymnasium import spaces

        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(BLIND_OBS_DIM + sc.n_points,),
                                            dtype=np.float32)
        self._scan_bias = 0.0
        self._hard_episode = False
        # Leg geoms that should never touch the ground: thigh capsules and the upper calf
        # capsule (knee). The lower calf capsule ends right at the foot sphere and touches the
        # ground in a normal stance, so it is not counted.
        m = self.model
        feet = set(int(g) for g in self._foot_geom_ids)
        leg_bodies = {b for b in range(m.nbody)
                      if (m.body(b).name or "").endswith(("_thigh", "_calf"))}
        self._leg_geom = np.zeros(m.ngeom, dtype=bool)
        for g in range(m.ngeom):
            near_foot = float(m.geom_pos[g][2]) < -0.12  # lower calf capsule (z = -0.165)
            if int(m.geom_bodyid[g]) in leg_bodies and g not in feet and not near_foot:
                self._leg_geom[g] = True
        self._ground_geoms = {self._floor_id, int(m.geom("terrain").id)}

    def leg_collisions(self) -> int:
        """Number of thigh / calf contacts with the ground (floor or terrain)."""
        n = 0
        for c in self.data.contact[: self.data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._ground_geoms and self._leg_geom[g2]) or (
                    g2 in self._ground_geoms and self._leg_geom[g1]):
                n += 1
        return n

    # ----------------------------------------------------------------- terrain
    def terrain_heights(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """Vectorised :meth:`terrain_height` (nearest heightfield sample, 0 outside)."""
        tc = self.cfg.terrain
        nrow, ncol = self._heights.shape
        j = np.clip(np.round((x - tc.x_min) / tc.cell), 0, ncol - 1).astype(int)
        i = np.clip(np.round((y + tc.half_width) / tc.cell), 0, nrow - 1).astype(int)
        inside = (x >= tc.x_min) & (x <= tc.x_max) & (np.abs(y) <= tc.half_width)
        return np.where(inside, self._heights[i, j] + 0.005, 0.0)

    def scan_points(self) -> FloatArray:
        """World (x, y) of the scan points: body-frame grid rotated by the trunk's yaw."""
        rot = self.data.xmat[self._trunk_id].reshape(3, 3)
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        c, s = np.cos(yaw), np.sin(yaw)
        r = np.array([[c, -s], [s, c]])
        return np.asarray(self.data.qpos[:2] + self._scan_body @ r.T, dtype=np.float64)

    def height_scan(self, noisy: bool = True) -> FloatArray:
        sc = self.cfg.scan
        pts = self.scan_points()
        ground = self.terrain_heights(pts[:, 0], pts[:, 1])
        scan = float(self.data.qpos[2]) - sc.offset - ground
        if noisy:
            scan = scan + self._scan_bias + self.np_random.uniform(-sc.noise, sc.noise,
                                                                    size=scan.shape)
        return np.asarray(np.clip(scan, -sc.clip, sc.clip), dtype=np.float64)

    # --------------------------------------------------------------- gym API
    def _obs(self) -> ObsArray:
        return np.concatenate([super()._obs(), self.height_scan()]).astype(np.float32)

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[ObsArray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        if self._kind == "stairs" and "push_scale" not in (options or {}):
            self._push_max *= self.cfg.stairs_push_scale
        b = self.cfg.scan.bias
        self._scan_bias = float(self.np_random.uniform(-b, b)) if self.cfg.domain_randomization \
            else 0.0
        return self._obs(), info

    def _sample_difficulty(self, kind: str) -> float:
        self._hard_episode = False
        if (kind == "stairs" and self.cfg.curriculum
                and self.np_random.random() < self.cfg.hard_stairs_prob):
            self._hard_episode = True
            return float(self.np_random.uniform(*self.cfg.hard_stairs_range))
        return super()._sample_difficulty(kind)

    def _reward_terms(self, action: FloatArray) -> dict[str, float]:
        terms = super()._reward_terms(action)
        cmd = max(float(self._command[0]), 1e-3)
        terms["forward_progress"] = float(np.clip(self.data.qvel[0] / cmd, -1.0, 1.0))
        terms["feet_clearance"] = self.feet_clearance()
        terms["collision"] = float(self.leg_collisions())
        return terms

    def feet_clearance(self, target: float = 0.08, foot_radius: float = 0.02) -> float:
        """Sum over swing feet of min(height above the terrain below the foot, target) / target."""
        feet = self.data.site_xpos[self._foot_site_ids]
        clear = feet[:, 2] - foot_radius - self.terrain_heights(feet[:, 0], feet[:, 1])
        swing = ~self._last_contact  # contact state updated by the base reward terms
        return float(np.sum(np.clip(clear, 0.0, target) / target * swing))

    def _update_curriculum(self, distance: float, fell: bool) -> None:
        if self._hard_episode:
            return
        goal = float(self._command[0]) * self.cfg.episode_seconds
        top = self.cfg.n_levels - 1
        k = self._kind
        if not fell and distance >= self.cfg.promote_fraction * goal:
            self.levels[k] = min(top, self.levels[k] + 1)
            self.push_level = min(top, self.push_level + 1)
        elif fell or distance < self.cfg.demote_fraction * goal:
            self.levels[k] = max(0, self.levels[k] - 1)
            if fell:
                self.push_level = max(0, self.push_level - 1)


def perceptive_eval_config(episode_seconds: float = 20.0) -> PerceptiveEnvConfig:
    """Evaluation settings identical to :func:`quadruped_rl.eval_rough.eval_config`."""
    return PerceptiveEnvConfig(episode_seconds=episode_seconds, curriculum=False,
                               push=PushConfig(enabled=False))


def expand_blind_policy(model: Any, blind_run: Path, new_vecnorm: Any,
                        old_action_scale: float = 0.3, new_action_scale: float = 0.45) -> None:
    """Initialise a perceptive PPO ``model`` from a blind run (policy.zip + vecnormalize.pkl).

    * first layers of actor and critic: copy the 48 blind input columns, zero the scan columns,
      so the expanded network computes exactly the blind network's features at first;
    * actor output layer scaled by ``old_action_scale / new_action_scale`` so that the joint
      targets stay the same with the larger action scale;
    * observation normalizer: blind statistics are copied (previous-action entries rescaled the
      same way); the scan statistics keep whatever ``new_vecnorm`` already holds.
    """
    import torch
    from stable_baselines3 import PPO

    old = PPO.load(blind_run / "policy.zip", device="cpu")
    with open(blind_run / "vecnormalize.pkl", "rb") as f:
        old_norm = pickle.load(f)
    k = old_action_scale / new_action_scale
    src = old.policy.state_dict()
    dst = model.policy.state_dict()
    with torch.no_grad():
        for name, w in src.items():
            if name.endswith("_net.0.weight") and name.startswith("mlp_extractor"):
                dst[name].zero_()
                dst[name][:, :BLIND_OBS_DIM] = w
            elif name.startswith("action_net"):
                dst[name].copy_(w * k)
            else:
                dst[name].copy_(w)
    model.policy.load_state_dict(dst)
    rms = new_vecnorm.obs_rms
    rms.mean[:BLIND_OBS_DIM] = old_norm.obs_rms.mean
    rms.var[:BLIND_OBS_DIM] = old_norm.obs_rms.var
    rms.mean[PREV_ACTION_SLICE] *= k
    rms.var[PREV_ACTION_SLICE] *= k * k
    rms.count = old_norm.obs_rms.count  # keep the blind statistics from being overwritten
    new_vecnorm.ret_rms = old_norm.ret_rms


def scan_statistics(n_steps: int = 3000, seed: int = 0) -> tuple[FloatArray, FloatArray]:
    """Mean / variance of the scan entries while standing on random terrains (normalizer init)."""
    env = Go1PerceptiveEnv()
    rng = np.random.default_rng(seed)
    scans: list[NDArray[np.float64]] = []
    obs, _ = env.reset(seed=seed)
    for _ in range(n_steps):
        obs, _, term, trunc, _ = env.step(rng.normal(0.0, 0.2, 12))
        scans.append(np.asarray(obs[BLIND_OBS_DIM:], dtype=np.float64))
        if term or trunc or rng.random() < 0.01:
            # random spot on the terrain so the scan sees slopes, stairs and bumps
            obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
            env.data.qpos[0] = rng.uniform(0.0, 15.0)
            env.data.qpos[2] += env.terrain_height(float(env.data.qpos[0]), 0.0)
    env.close()
    s = np.stack(scans)
    return s.mean(axis=0), s.var(axis=0) + 1e-4
