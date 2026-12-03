"""Gymnasium environment: Unitree Go1 learning to walk on flat ground.

The policy outputs joint-position offsets around a default standing pose; a PD
loop inside MuJoCo turns them into torques. The reward is a weighted sum of
named terms (see :class:`RewardWeights`) so that individual terms can be
ablated from the command line.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib import resources
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ObsArray = NDArray[np.float32]

FOOT_NAMES = ("FR", "FL", "RR", "RL")
DEFAULT_POSE = np.array([0.0, 0.9, -1.8] * 4)


def scene_path() -> str:
    """Absolute path to the vendored MuJoCo Menagerie Go1 scene."""
    return str(resources.files("quadruped_rl") / "assets" / "unitree_go1" / "scene.xml")


@dataclass
class RewardWeights:
    """Weights of each reward term. Every term is multiplied by the control dt."""

    tracking_lin_vel: float = 1.5  # exp(-|v_xy - cmd|^2 / sigma)
    tracking_ang_vel: float = 0.5  # exp(-(w_z - 0)^2 / sigma)
    lin_vel_z: float = -2.0  # bouncing
    ang_vel_xy: float = -0.05  # rolling / pitching rate
    orientation: float = -5.0  # tilt: |projected gravity_xy|^2  (keeps it upright)
    torques: float = -2e-4  # energy proxy: |tau|^2
    action_rate: float = -0.01  # smoothness: |a_t - a_{t-1}|^2
    feet_slip: float = -0.1  # |v_foot_xy|^2 for feet in contact
    feet_air_time: float = 1.0  # rewards stepping instead of shuffling
    alive: float = 0.0
    termination: float = -1.0  # one-off penalty when the robot falls (not scaled by dt)


@dataclass
class EnvConfig:
    sim_dt: float = 0.004
    control_dt: float = 0.02  # 50 Hz policy
    episode_seconds: float = 20.0
    action_scale: float = 0.3  # rad offset per unit action
    kp: float = 35.0
    kd: float = 0.5
    cmd_vx_range: tuple[float, float] = (0.3, 1.0)
    tracking_sigma: float = 0.25
    min_base_height: float = 0.18
    min_upright: float = 0.5  # cos(tilt) below this counts as a fall (~60 deg)
    domain_randomization: bool = True
    friction_range: tuple[float, float] = (0.5, 1.25)
    added_mass_range: tuple[float, float] = (-0.5, 1.5)  # kg on the trunk
    reset_noise: float = 0.05
    rewards: RewardWeights = field(default_factory=RewardWeights)


class Go1WalkEnv(gym.Env[ObsArray, ObsArray]):
    """Velocity-tracking locomotion for the Unitree Go1.

    Observation (48-d):
        base linear velocity (body frame, 3) | base angular velocity (body, 3) |
        projected gravity (body, 3) | joint pos - default (12) |
        joint vel (12, scaled 0.05) | previous action (12) | command v_x (1)
        | command v_y, yaw-rate (2, zero in this task, kept for extension)
    Action (12-d, in [-1, 1]): joint target = default + action_scale * a.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        config: EnvConfig | None = None,
        render_mode: str | None = None,
        render_size: tuple[int, int] = (480, 640),
    ) -> None:
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self._render_size = render_size

        self.model = self._load_model()
        # Speed: 4 ms physics step, and a default (pyramidal-friendly) impratio. The
        # Menagerie file sets impratio=100 which is accurate but ~2x slower.
        self.model.opt.timestep = self.cfg.sim_dt
        self.model.opt.impratio = 1.0
        # Replace the stock P-only actuators with a PD law: tau = kp (q* - q) - kd qdot.
        self.model.actuator_gainprm[:, 0] = self.cfg.kp
        self.model.actuator_biasprm[:, 1] = -self.cfg.kp
        self.model.actuator_biasprm[:, 2] = -self.cfg.kd
        self.data = mujoco.MjData(self.model)
        self.n_substeps = int(round(self.cfg.control_dt / self.cfg.sim_dt))
        self.max_steps = int(self.cfg.episode_seconds / self.cfg.control_dt)

        self._trunk_id = self.model.body("trunk").id
        self._floor_id = self.model.geom("floor").id
        self._foot_geom_ids = np.array([self.model.geom(n).id for n in FOOT_NAMES])
        self._foot_site_ids = np.array([self.model.site(n).id for n in FOOT_NAMES])
        self._home_qpos = self.model.key("home").qpos.copy()
        self._nominal_friction = self.model.geom_friction[:, 0].copy()
        self._nominal_trunk_mass = float(self.model.body_mass[self._trunk_id])
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(12,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(48,), dtype=np.float32)

        self._renderer: mujoco.Renderer | None = None
        self.camera = (1.1, 125.0, -15.0)  # tracking camera: distance, azimuth, elevation
        self._prev_action = np.zeros(12)
        self._command = np.zeros(3)
        self._air_time = np.zeros(4)
        self._last_contact = np.zeros(4, dtype=bool)
        self._prev_foot_pos = np.zeros((4, 3))
        self._step = 0
        self._sum_vx = 0.0

    # ------------------------------------------------------------------ helpers
    def _load_model(self) -> mujoco.MjModel:
        """Build the MjModel (overridden by the rough-terrain env to add a heightfield)."""
        return mujoco.MjModel.from_xml_path(scene_path())

    def _base_state(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return (lin vel body, ang vel body, projected gravity body)."""
        rot = self.data.xmat[self._trunk_id].reshape(3, 3)  # body -> world
        lin_world = self.data.qvel[0:3]
        lin_body = rot.T @ lin_world
        ang_body = self.data.qvel[3:6].copy()  # free-joint angular vel is in body frame
        gravity_body = rot.T @ np.array([0.0, 0.0, -1.0])
        return lin_body, ang_body, gravity_body

    def _simulate(self, target: FloatArray) -> None:
        """Advance physics by one control period with joint position targets ``target``."""
        self.data.ctrl[:] = target
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)

    def _base_height(self) -> float:
        """Trunk height above the ground under the robot."""
        return float(self.data.qpos[2])

    def _foot_contacts(self) -> NDArray[np.bool_]:
        contact = np.zeros(4, dtype=bool)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for g in (c.geom1, c.geom2):
                hit = np.nonzero(self._foot_geom_ids == g)[0]
                if hit.size:
                    contact[hit[0]] = True
        return contact

    def _obs(self) -> ObsArray:
        lin, ang, grav = self._base_state()
        qpos = self.data.qpos[7:] - DEFAULT_POSE
        qvel = self.data.qvel[6:] * 0.05
        return np.concatenate(
            [lin * 2.0, ang * 0.25, grav, qpos, qvel, self._prev_action, self._command]
        ).astype(np.float32)

    def _randomize(self) -> None:
        if not self.cfg.domain_randomization:
            return
        scale = self.np_random.uniform(*self.cfg.friction_range)
        self.model.geom_friction[:, 0] = self._nominal_friction * scale
        self.model.body_mass[self._trunk_id] = self._nominal_trunk_mass + self.np_random.uniform(
            *self.cfg.added_mass_range
        )

    # --------------------------------------------------------------- gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsArray, dict[str, Any]]:
        super().reset(seed=seed)
        self._randomize()
        mujoco.mj_resetData(self.model, self.data)
        qpos = self._home_qpos.copy()
        qpos[7:] += self.np_random.uniform(-self.cfg.reset_noise, self.cfg.reset_noise, 12)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = DEFAULT_POSE
        mujoco.mj_forward(self.model, self.data)

        vx = (options or {}).get("command_vx")
        if vx is None:
            vx = self.np_random.uniform(*self.cfg.cmd_vx_range)
        self._command = np.array([float(vx), 0.0, 0.0])
        self._prev_action = np.zeros(12)
        self._air_time = np.zeros(4)
        self._last_contact = np.ones(4, dtype=bool)
        self._prev_foot_pos = self.data.site_xpos[self._foot_site_ids].copy()
        self._step = 0
        self._sum_vx = 0.0
        return self._obs(), {"command_vx": vx}

    def step(
        self, action: NDArray[Any]
    ) -> tuple[ObsArray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = np.clip(
            DEFAULT_POSE + self.cfg.action_scale * action, self._ctrl_low, self._ctrl_high
        )
        self._simulate(target)
        self._step += 1

        terms = self._reward_terms(action)
        w = asdict(self.cfg.rewards)
        dt = self.cfg.control_dt
        reward = sum(w[k] * v for k, v in terms.items()) * dt

        lin, _, grav = self._base_state()
        height = self._base_height()
        fell = height < self.cfg.min_base_height or -grav[2] < self.cfg.min_upright
        if fell:
            reward += self.cfg.rewards.termination
        truncated = self._step >= self.max_steps
        self._prev_action = action
        world_vx = float(self.data.qvel[0])
        self._sum_vx += world_vx

        info: dict[str, Any] = {
            "reward_terms": terms,
            "forward_velocity": world_vx,
            "command_vx": float(self._command[0]),
            "fell": bool(fell),
            # Read by the Monitor wrapper at the end of every episode.
            "ep_mean_vx": self._sum_vx / self._step,
        }
        return self._obs(), float(reward), bool(fell), bool(truncated and not fell), info

    def _reward_terms(self, action: FloatArray) -> dict[str, float]:
        lin, ang, grav = self._base_state()
        sigma = self.cfg.tracking_sigma
        cmd = self._command

        contact = self._foot_contacts()
        foot_pos = self.data.site_xpos[self._foot_site_ids].copy()
        foot_vel = (foot_pos - self._prev_foot_pos) / self.cfg.control_dt
        self._prev_foot_pos = foot_pos

        # Air time (legged_gym style): reward each touchdown by how long the foot was up.
        first_contact = contact & ~self._last_contact
        self._air_time += self.cfg.control_dt
        air_reward = float(np.sum((self._air_time - 0.25) * first_contact))
        self._air_time[contact] = 0.0
        self._last_contact = contact

        return {
            "tracking_lin_vel": float(np.exp(-np.sum((cmd[:2] - lin[:2]) ** 2) / sigma)),
            "tracking_ang_vel": float(np.exp(-((cmd[2] - ang[2]) ** 2) / sigma)),
            "lin_vel_z": float(lin[2] ** 2),
            "ang_vel_xy": float(np.sum(ang[:2] ** 2)),
            "orientation": float(np.sum(grav[:2] ** 2)),
            "torques": float(np.sum(self.data.actuator_force**2)),
            "action_rate": float(np.sum((action - self._prev_action) ** 2)),
            "feet_slip": float(np.sum(np.sum(foot_vel[:, :2] ** 2, axis=1) * contact)),
            "feet_air_time": air_reward,
            "alive": 1.0,
        }

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            h, w = self._render_size
            self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, w)
            self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, h)
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self._trunk_id
        cam.distance, cam.azimuth, cam.elevation = self.camera
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
