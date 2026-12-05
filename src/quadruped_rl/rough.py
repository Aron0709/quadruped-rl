"""Blind locomotion on rough terrain: heightfield terrains, pushes, curriculum, actuator model.

:class:`Go1RoughEnv` extends the flat-ground :class:`~quadruped_rl.env.Go1WalkEnv` with

* a MuJoCo **heightfield** that is regenerated every episode: flat ground, up/down slopes,
  up/down stairs or random rough patches (see :func:`make_heightmap`);
* random **pushes** on the trunk (an external force held for 0.2 s) in the middle of the episode;
* a per-terrain **curriculum**: every terrain type has a difficulty level that goes up when the
  robot walks far enough without falling and down when it falls (``legged_gym`` style, kept
  inside each environment process so it works with ``SubprocVecEnv``);
* **domain randomization** of friction, trunk mass, motor strength and actuator latency;
* a simple **actuator model** for sim-to-real: PD law evaluated in Python with a random
  command latency, a first-order torque lag and a torque-speed (motor back-EMF) limit.

The observation is exactly the 48-d observation of the flat env (no height scan, i.e. blind),
so the flat-ground policy can be evaluated on these terrains and used as the starting point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from quadruped_rl.env import EnvConfig, FloatArray, Go1WalkEnv, ObsArray, scene_path

TERRAINS = ("flat", "slope", "stairs", "rough")


@dataclass
class TerrainConfig:
    x_min: float = -2.0  # heightfield extent along the walking direction (m)
    x_max: float = 22.0
    half_width: float = 3.0  # extent in y: [-half_width, half_width]
    cell: float = 0.05  # grid resolution (m)
    max_elevation: float = 1.0  # hfield elevation scale; heights must lie in [0, max_elevation]
    start_flat: float = 1.0  # terrain features start at this x (robot spawns at x = 0)
    # Difficulty d in [0, 1] -> terrain parameters (linear interpolation easy -> hard).
    slope_deg: tuple[float, float] = (3.0, 20.0)
    step_height: tuple[float, float] = (0.03, 0.12)
    step_tread: float = 0.30
    steps_per_flight: int = 5
    rough_amplitude: tuple[float, float] = (0.01, 0.07)  # peak-to-peak bump height


@dataclass
class PushConfig:
    enabled: bool = True
    interval_s: tuple[float, float] = (2.0, 4.0)  # time between pushes
    duration_s: float = 0.2
    max_force_n: tuple[float, float] = (0.0, 120.0)  # max force at difficulty 0 / 1


@dataclass
class ActuatorConfig:
    enabled: bool = True
    latency_s: tuple[float, float] = (0.0, 0.02)  # sampled per episode, quantized to sim steps
    lag_tau_s: float = 0.005  # first-order lag of the motor torque
    strength: tuple[float, float] = (0.85, 1.15)  # per-joint motor strength scale (DR)
    knee_speed: float = 15.0  # rad/s: torque limit starts to drop above this joint speed
    max_speed: float = 30.0  # rad/s: no motoring torque left at this speed
    # "model": the first-order model above (training); "nonideal": the harsher motor model of
    # quadruped_rl.actuator_net (fixed latency, friction, soft saturation); "net": the MLP
    # actuator network fitted to "nonideal" data, loaded from net_path.
    mode: str = "model"
    net_path: str = "models/actuator_net.npz"


@dataclass
class RoughEnvConfig(EnvConfig):
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    push: PushConfig = field(default_factory=PushConfig)
    actuator: ActuatorConfig = field(default_factory=ActuatorConfig)
    curriculum: bool = True
    n_levels: int = 10
    terrain_probs: tuple[float, float, float, float] = (0.1, 0.3, 0.35, 0.25)
    promote_fraction: float = 0.5  # success: no fall and distance >= this * cmd * T
    start_level: int = 0  # initial curriculum level of every terrain (fine-tuning runs)
    min_base_height: float = 0.15  # relative to the local ground (flat env: 0.18 above z = 0)


def terrain_params(kind: str, difficulty: float, tc: TerrainConfig) -> dict[str, float]:
    """Human-readable parameters of a terrain at a given difficulty.

    The curriculum uses [0, 1]; evaluation may extrapolate up to 2 (e.g. 12.5 cm stairs)."""
    d = float(np.clip(difficulty, 0.0, 2.0))

    def lerp(r: tuple[float, float]) -> float:
        return r[0] + d * (r[1] - r[0])

    if kind == "slope":
        return {"slope_deg": lerp(tc.slope_deg)}
    if kind == "stairs":
        return {"step_height_m": lerp(tc.step_height)}
    if kind == "rough":
        return {"amplitude_m": lerp(tc.rough_amplitude)}
    if kind == "flat":
        return {}
    raise ValueError(f"unknown terrain {kind!r}")


def grid_shape(tc: TerrainConfig) -> tuple[int, int]:
    """(nrow, ncol) of the heightfield: rows along y, columns along x."""
    ncol = int(round((tc.x_max - tc.x_min) / tc.cell)) + 1
    nrow = int(round(2 * tc.half_width / tc.cell)) + 1
    return nrow, ncol


def make_heightmap(kind: str, difficulty: float, rng: np.random.Generator,
                   tc: TerrainConfig) -> NDArray[np.float64]:
    """Terrain heights (m, >= 0) on the heightfield grid, shape (nrow, ncol).

    All features start after ``tc.start_flat`` and are periodic along x so the robot meets them
    repeatedly during an episode. Slopes and stairs always go up *and* down again.
    """
    nrow, ncol = grid_shape(tc)
    x = np.linspace(tc.x_min, tc.x_max, ncol)
    u = x - tc.start_flat  # distance into the feature zone
    p = terrain_params(kind, difficulty, tc)
    h = np.zeros((nrow, ncol), dtype=np.float64)
    if kind == "flat":
        return h
    if kind == "slope":
        ramp, top, bottom = 2.0, 1.0, 1.0
        rise = ramp * np.tan(np.deg2rad(p["slope_deg"]))
        period = 2 * ramp + top + bottom
        s = np.mod(u, period)
        prof = np.where(
            s < ramp, s / ramp,
            np.where(s < ramp + top, 1.0, np.where(s < 2 * ramp + top,
                                                   1.0 - (s - ramp - top) / ramp, 0.0)))
        prof = np.where(u < 0, 0.0, prof)
        h[:] = rise * prof
    elif kind == "stairs":
        n, tread = tc.steps_per_flight, tc.step_tread
        flight, top, bottom = n * tread, 1.0, 1.0
        period = 2 * flight + top + bottom
        s = np.mod(u, period)
        up = np.minimum(np.floor(s / tread) + 1, n)
        down = n - np.floor((s - flight - top) / tread) - 1
        steps = np.where(s < flight, up,
                         np.where(s < flight + top, n,
                                  np.where(s < 2 * flight + top, down, 0)))
        steps = np.where(u < 0, 0, steps)
        h[:] = p["step_height_m"] * steps
    elif kind == "rough":
        a = p["amplitude_m"]
        # Random bumps on a 0.1 m grid (2x2 cells), upsampled to the heightfield grid.
        coarse = rng.uniform(0.0, a, size=((nrow + 1) // 2, (ncol + 1) // 2))
        fine = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)[:nrow, :ncol]
        h[:] = np.where(u[None, :] < 0, 0.0, fine)
    return np.clip(h, 0.0, tc.max_elevation)


def torque_speed_limit(tau: FloatArray, qd: FloatArray, tau_max: FloatArray,
                       ac: ActuatorConfig) -> FloatArray:
    """Clip motor torques to a linear torque-speed curve (DC motor back-EMF).

    While *motoring* (torque and joint velocity have the same sign) the available torque falls
    linearly from ``tau_max`` at ``knee_speed`` to 0 at ``max_speed``. Braking torque is only
    limited by ``tau_max``.
    """
    speed_frac = np.clip((ac.max_speed - np.abs(qd)) / (ac.max_speed - ac.knee_speed), 0.0, 1.0)
    lim = np.where(tau * qd > 0, tau_max * speed_frac, tau_max)
    return np.asarray(np.clip(tau, -lim, lim), dtype=np.float64)


class Go1RoughEnv(Go1WalkEnv):
    """Go1 velocity tracking on procedurally generated rough terrain with pushes.

    ``reset(options=...)`` accepts, besides ``command_vx``:
        ``terrain``: one of :data:`TERRAINS` (default: sampled by the curriculum)
        ``difficulty``: float in [0, 1] (default: the curriculum level of that terrain)
        ``pushes``: list of ``(time_s, fx_N, fy_N)`` to replace random pushes (eval)
        ``push_scale``: max random push force in N (overrides the curriculum)
    """

    cfg: RoughEnvConfig

    def __init__(self, config: RoughEnvConfig | None = None, render_mode: str | None = None,
                 render_size: tuple[int, int] = (480, 640)) -> None:
        cfg = config or RoughEnvConfig()
        super().__init__(cfg, render_mode=render_mode, render_size=render_size)
        self._hfield_id = self.model.hfield("terrain").id
        self._heights = np.zeros(grid_shape(cfg.terrain))
        self._hfield_dirty = True
        self._sim_dt = float(self.model.opt.timestep)
        if cfg.actuator.enabled:
            # Turn the position servos into torque motors; the PD law runs in _simulate.
            self._tau_max = self.model.actuator_forcerange[:, 1].copy()
            self.model.actuator_gainprm[:, 0] = 1.0
            self.model.actuator_biasprm[:, :3] = 0.0
            self.model.actuator_ctrlrange[:, 0] = -self._tau_max
            self.model.actuator_ctrlrange[:, 1] = self._tau_max
        self.levels = {k: cfg.start_level for k in TERRAINS}
        self.push_level = 0
        self._kind = "flat"
        self._difficulty = 0.0
        self._from_curriculum = False
        self._pushes: list[tuple[float, float, float]] = []
        self._next_push_t = np.inf
        self._push_until = -1.0
        self._push_force = np.zeros(2)
        self._push_max = 0.0
        self._latency_steps = 0
        self._strength = np.ones(12)
        self._tau = np.zeros(12)
        self._prev_target = self._default_target()
        self._x0 = 0.0
        self.n_pushes = 0
        # Optional (features, torques) lists filled at every physics step (actuator-net data).
        self.record_actuator: tuple[list[FloatArray], list[FloatArray]] | None = None
        self._motor: Any = None
        self._net: Any = None
        self._hist: Any = None
        if cfg.actuator.enabled and cfg.actuator.mode != "model":
            from quadruped_rl.actuator_net import ActuatorNet, History, NonIdealActuator

            self._hist = History()
            self._motor = NonIdealActuator(cfg.kp, cfg.kd, self._tau_max, self._sim_dt)
            if cfg.actuator.mode == "net":
                self._net = ActuatorNet.load(cfg.actuator.net_path)

    # ----------------------------------------------------------------- model
    def _load_model(self) -> mujoco.MjModel:
        tc = self.cfg.terrain if isinstance(self.cfg, RoughEnvConfig) else TerrainConfig()
        spec = mujoco.MjSpec.from_file(scene_path())
        nrow, ncol = grid_shape(tc)
        rx, ry = (tc.x_max - tc.x_min) / 2, tc.half_width
        spec.add_hfield(name="terrain", size=[rx, ry, tc.max_elevation, 0.1],
                        nrow=nrow, ncol=ncol, userdata=[0.0] * (nrow * ncol))
        spec.add_texture(name="terrain_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=64, height=64,
                         rgb1=[0.62, 0.56, 0.46], rgb2=[0.5, 0.45, 0.37])
        mat = spec.add_material(name="terrain_mat", texrepeat=[2.0, 2.0], texuniform=True)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "terrain_tex"
        # Raised 5 mm above the floor plane so feet touch only the heightfield on top of it.
        spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                                hfieldname="terrain", pos=[tc.x_min + rx, 0.0, 0.005],
                                material="terrain_mat")
        return spec.compile()

    def _default_target(self) -> FloatArray:
        from quadruped_rl.env import DEFAULT_POSE

        return DEFAULT_POSE.copy()

    def terrain_height(self, x: float, y: float) -> float:
        """Ground height (m, world frame) at (x, y): nearest heightfield sample."""
        tc = self.cfg.terrain
        nrow, ncol = self._heights.shape
        j = int(np.clip(round((x - tc.x_min) / tc.cell), 0, ncol - 1))
        i = int(np.clip(round((y + tc.half_width) / tc.cell), 0, nrow - 1))
        inside = tc.x_min <= x <= tc.x_max and abs(y) <= tc.half_width
        return float(self._heights[i, j]) + 0.005 if inside else 0.0

    def set_terrain(self, kind: str, difficulty: float) -> None:
        self._kind, self._difficulty = kind, float(difficulty)
        self._heights = make_heightmap(kind, difficulty, self.np_random, self.cfg.terrain)
        adr = self.model.hfield_adr[self._hfield_id]
        n = self._heights.size
        self.model.hfield_data[adr:adr + n] = (
            self._heights / self.cfg.terrain.max_elevation).ravel().astype(np.float32)
        self._hfield_dirty = True

    # ----------------------------------------------------------- randomization
    def _randomize(self) -> None:
        super()._randomize()
        ac = self.cfg.actuator
        if not ac.enabled:
            return
        if self.cfg.domain_randomization:
            self._strength = self.np_random.uniform(*ac.strength, size=12)
            lat = self.np_random.uniform(*ac.latency_s)
        else:
            self._strength = np.ones(12)
            lat = 0.5 * (ac.latency_s[0] + ac.latency_s[1])
        self._latency_steps = int(round(lat / self.cfg.sim_dt))

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[ObsArray, dict[str, Any]]:
        opts = dict(options or {})
        if seed is not None:
            # Seed np_random before sampling the terrain (super().reset reseeds identically).
            super(Go1WalkEnv, self).reset(seed=seed)
        kind = opts.get("terrain")
        self._from_curriculum = kind is None
        if kind is None:
            probs = np.asarray(self.cfg.terrain_probs, dtype=np.float64)
            kind = str(self.np_random.choice(TERRAINS, p=probs / probs.sum()))
        difficulty = opts.get("difficulty")
        if difficulty is None:
            difficulty = self._sample_difficulty(kind)
        self.set_terrain(kind, float(difficulty))

        obs, info = super().reset(seed=None, options=opts)
        # Spawn on the local ground (the start zone is flat, but keep this general).
        self.data.qpos[2] += self.terrain_height(0.0, 0.0)
        mujoco.mj_forward(self.model, self.data)
        self._x0 = float(self.data.qpos[0])
        self._tau = np.zeros(12)
        self._prev_target = self._default_target()
        self.data.xfrc_applied[:] = 0.0
        if self._hist is not None:
            self._hist.reset()
            self._motor.reset(self._prev_target)

        pc = self.cfg.push
        self._pushes = [tuple(p) for p in opts.get("pushes", [])]  # type: ignore[misc]
        if "push_scale" in opts:
            self._push_max = float(opts["push_scale"])
        else:
            d = self.push_level / max(1, self.cfg.n_levels - 1) if self.cfg.curriculum else 1.0
            self._push_max = pc.max_force_n[0] + d * (pc.max_force_n[1] - pc.max_force_n[0])
        random_pushes = pc.enabled and "pushes" not in opts
        self._next_push_t = (float(self.np_random.uniform(*pc.interval_s))
                             if random_pushes else np.inf)
        self._push_until = -1.0
        self.n_pushes = 0
        info.update(terrain=kind, difficulty=float(difficulty), **terrain_params(
            kind, float(difficulty), self.cfg.terrain))
        return self._obs(), info

    def _sample_difficulty(self, kind: str) -> float:
        """Difficulty of a training episode: the terrain's curriculum level (or the hardest)."""
        lvl = self.levels[kind] if self.cfg.curriculum else self.cfg.n_levels - 1
        return lvl / max(1, self.cfg.n_levels - 1)

    # ---------------------------------------------------------------- physics
    def _time(self) -> float:
        return self._step * self.cfg.control_dt

    def _update_push(self) -> None:
        t = self._time()
        pc = self.cfg.push
        if self._pushes and t >= self._pushes[0][0]:
            _, fx, fy = self._pushes.pop(0)
            self._push_force = np.array([fx, fy])
            self._push_until = t + pc.duration_s
            self.n_pushes += 1
        elif t >= self._next_push_t:
            mag = self.np_random.uniform(0.5, 1.0) * self._push_max
            ang = self.np_random.uniform(0.0, 2 * np.pi)
            self._push_force = mag * np.array([np.cos(ang), np.sin(ang)])
            self._push_until = t + pc.duration_s
            self._next_push_t = t + float(self.np_random.uniform(*pc.interval_s))
            self.n_pushes += 1
        active = t < self._push_until
        self.data.xfrc_applied[self._trunk_id, :2] = self._push_force if active else 0.0

    def _simulate(self, target: FloatArray) -> None:
        self._update_push()
        ac = self.cfg.actuator
        if not ac.enabled:
            super()._simulate(target)
            return
        kp, kd = self.cfg.kp, self.cfg.kd
        alpha = self._sim_dt / (ac.lag_tau_s + self._sim_dt)
        tau_max = self._tau_max * self._strength
        if ac.mode != "model":
            self._simulate_motor(target, tau_max)
            return
        for i in range(self.n_substeps):
            tgt = self._prev_target if i < self._latency_steps else target
            q, qd = self.data.qpos[7:], self.data.qvel[6:]
            tau_cmd = self._strength * (kp * (tgt - q) - kd * qd)
            self._tau += alpha * (tau_cmd - self._tau)
            self.data.ctrl[:] = torque_speed_limit(self._tau, qd, tau_max, ac)
            mujoco.mj_step(self.model, self.data)
        self._prev_target = target.copy()

    def _simulate_motor(self, target: FloatArray, tau_max: FloatArray) -> None:
        """Physics steps with the non-ideal motor model or the learned actuator network."""
        for _ in range(self.n_substeps):
            q, qd = self.data.qpos[7:].copy(), self.data.qvel[6:].copy()
            feats = self._hist.push(target - q, qd)
            if self._net is not None:
                tau = self._net(feats)
            else:
                tau = self._motor(target, q, qd)
                if self.record_actuator is not None:
                    self.record_actuator[0].append(feats)
                    self.record_actuator[1].append(tau.copy())
            self.data.ctrl[:] = np.clip(self._strength * tau, -tau_max, tau_max)
            mujoco.mj_step(self.model, self.data)
        self._prev_target = target.copy()

    def _base_height(self) -> float:
        x, y = float(self.data.qpos[0]), float(self.data.qpos[1])
        # Mean ground height under the trunk footprint (front hip, centre, rear hip), so that a
        # nose-down posture on a staircase is not mistaken for a fall.
        g = float(np.mean([self.terrain_height(x + dx, y) for dx in (-0.19, 0.0, 0.19)]))
        return float(self.data.qpos[2]) - g

    # ------------------------------------------------------------------- step
    def step(self, action: NDArray[Any]) -> tuple[ObsArray, float, bool, bool, dict[str, Any]]:
        obs, reward, term, trunc, info = super().step(action)
        info["terrain"] = self._kind
        info["difficulty"] = self._difficulty
        if term or trunc:
            dist = float(self.data.qpos[0]) - self._x0
            info["distance_m"] = dist
            if self._from_curriculum and self.cfg.curriculum:
                self._update_curriculum(dist, fell=term)
            info["curriculum_level"] = float(np.mean([self.levels[k] for k in TERRAINS[1:]]))
            info["push_level"] = float(self.push_level)
        return obs, reward, term, trunc, info

    def _update_curriculum(self, distance: float, fell: bool) -> None:
        target = self.cfg.promote_fraction * float(self._command[0]) * self.cfg.episode_seconds
        top = self.cfg.n_levels - 1
        k = self._kind
        if not fell and distance >= target:
            self.levels[k] = min(top, self.levels[k] + 1)
            self.push_level = min(top, self.push_level + 1)
        elif fell:
            self.levels[k] = max(0, self.levels[k] - 1)
            self.push_level = max(0, self.push_level - 1)

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            super().render()  # creates the renderer
        if self._hfield_dirty and self._renderer is not None:
            ctx = self._renderer._mjr_context  # noqa: SLF001
            mujoco.mjr_uploadHField(self.model, ctx, self._hfield_id)
            self._hfield_dirty = False
        return super().render()
