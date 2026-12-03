"""Scripted fall recovery (get-up) for the Go1.

When the walking policy has fallen, :class:`GetUpController` takes over the joint targets:

1. ``tuck``  - fold all legs against the body (small footprint, nothing to snag);
2. ``roll``  - if the robot lies on its side or back, swing the legs on the lower side to lever
               the trunk over onto its belly (the side is chosen from the gravity vector);
3. ``stand`` - from the belly, interpolate the joint targets from the tucked pose to the
               default stance, which lifts the trunk;
then hands control back to the walking policy.

The roll postures are parameterized per "down side"/"up side" leg pair and were tuned with a
small random search over fall states produced by strong pushes (``scripts/tune_getup.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quadruped_rl.env import DEFAULT_POSE, FloatArray, Go1WalkEnv

RIGHT_LEGS = (0, 2)  # FR, RR  (leg order FR, FL, RR, RL; joints abduction, hip, knee)
LEFT_LEGS = (1, 3)
TUCK = np.array([0.0, 1.2, -2.7])


@dataclass
class GetUpParams:
    """Roll postures: (abduction, hip, knee) for down-side and up-side legs, two phases.

    Abduction is expressed for the *left* legs; it is mirrored (negated) for right legs.
    """

    # Found by scripts/tune_getup.py (see results/getup_tuning.json). Hip angles near pi swing
    # the legs over the back so the feet can push against the ground when lying on the side/back.
    roll1_down: tuple[float, float, float] = (-0.15, 2.78, -1.45)
    roll1_up: tuple[float, float, float] = (0.74, -0.07, -1.41)
    roll2_down: tuple[float, float, float] = (0.74, 3.85, -2.77)
    roll2_up: tuple[float, float, float] = (0.63, 3.91, -0.98)
    tuck_s: float = 0.4
    roll_s: float = 0.6  # per roll phase
    stand_s: float = 1.0
    settle_s: float = 0.6


@dataclass
class GetUpController:
    params: GetUpParams = field(default_factory=GetUpParams)
    phase: str = "idle"
    t: float = 0.0
    down_left: bool = True
    attempts: int = 0

    def start(self, env: Go1WalkEnv) -> None:
        self.phase, self.t = "tuck", 0.0
        self.attempts += 1

    @staticmethod
    def is_upright(env: Go1WalkEnv) -> bool:
        _, _, g = env._base_state()  # noqa: SLF001
        return bool(-g[2] > 0.85)

    def _pose(self, down: tuple[float, float, float], up: tuple[float, float, float]) -> FloatArray:
        q = np.zeros(12)
        for leg in range(4):
            left = leg in LEFT_LEGS
            pair = down if left == self.down_left else up
            a, h, k = pair
            q[3 * leg: 3 * leg + 3] = (a if left else -a, h, k)
        return q

    def target(self, env: Go1WalkEnv) -> FloatArray:
        """Joint targets for this control step; advances the state machine."""
        p, dt = self.params, env.cfg.control_dt
        self.t += dt
        tuck = np.tile(TUCK, 4)
        if self.phase == "tuck":
            if self.t >= p.tuck_s:
                _, _, g = env._base_state()  # noqa: SLF001
                # Lying on the left side <=> the body's +y axis points down (gravity_y > 0).
                self.down_left = bool(g[1] >= 0.0)
                self.phase, self.t = ("stand" if self.is_upright(env) else "roll1"), 0.0
            return tuck
        if self.phase == "roll1":
            if self.t >= p.roll_s:
                self.phase, self.t = "roll2", 0.0
            return self._pose(p.roll1_down, p.roll1_up)
        if self.phase == "roll2":
            if self.t >= p.roll_s:
                # Not on the belly yet: tuck and try again; otherwise stand up.
                self.phase, self.t = ("stand" if self.is_upright(env) else "tuck"), 0.0
                if self.phase == "tuck":
                    self.attempts += 1
            return self._pose(p.roll2_down, p.roll2_up)
        if self.phase == "stand":
            s = min(1.0, self.t / p.stand_s)
            if self.t >= p.stand_s + p.settle_s:
                self.phase = "done"
            return (1 - s) * tuck + s * DEFAULT_POSE
        return DEFAULT_POSE.copy()


def recover(env: Go1WalkEnv, max_seconds: float = 6.0,
            params: GetUpParams | None = None) -> tuple[bool, float]:
    """Run the get-up script from the current (fallen) state.

    Returns (success, seconds). Success = trunk upright and at walking height afterwards.
    """
    ctrl = GetUpController(params or GetUpParams())
    ctrl.start(env)
    steps = 0
    max_steps = int(max_seconds / env.cfg.control_dt)
    while ctrl.phase != "done" and steps < max_steps:
        env._simulate(np.clip(ctrl.target(env), env._ctrl_low, env._ctrl_high))  # noqa: SLF001
        env._step += 1  # noqa: SLF001  (keeps the env clock, e.g. push windows, consistent)
        steps += 1
    ok = ctrl.is_upright(env) and env._base_height() > 0.22  # noqa: SLF001
    return ok, steps * env.cfg.control_dt
