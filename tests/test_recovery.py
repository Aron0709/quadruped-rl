"""Scripted get-up: the robot is knocked over by a strong push and must stand up again."""

from __future__ import annotations

import numpy as np

from quadruped_rl.recovery import GetUpController, recover
from quadruped_rl.rough import Go1RoughEnv, PushConfig, RoughEnvConfig


def _knock_over(env: Go1RoughEnv, seed: int, force: float) -> bool:
    env.reset(seed=seed, options={"terrain": "flat", "pushes": [(0.2, 0.0, force)]})
    fell = False
    for _ in range(100):
        *_, term, _, _ = env.step(np.zeros(12))
        fell = fell or term
    return fell


def test_getup_after_push() -> None:
    env = Go1RoughEnv(RoughEnvConfig(push=PushConfig(enabled=False), curriculum=False))
    successes = 0
    for seed, force in ((1, 400.0), (2, -400.0), (3, 300.0)):
        assert _knock_over(env, seed, force)
        ok, secs = recover(env)
        successes += ok
        assert secs <= 6.0
    assert successes >= 2
    env.close()


def test_controller_mirrors_sides() -> None:
    c = GetUpController()
    c.down_left = True
    a = c._pose((0.5, 1.0, -1.5), (-0.3, 0.8, -2.0))
    c.down_left = False
    b = c._pose((0.5, 1.0, -1.5), (-0.3, 0.8, -2.0))
    # FR (right) leg with left side down uses the up-side posture, mirrored abduction.
    np.testing.assert_allclose(a[0:3], [0.3, 0.8, -2.0])
    np.testing.assert_allclose(b[0:3], [-0.5, 1.0, -1.5])
    np.testing.assert_allclose(a[3:6], [0.5, 1.0, -1.5])  # FL (left, down side)
