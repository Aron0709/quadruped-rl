"""Fast tests for the rough-terrain env, curriculum, pushes and actuator model (no training)."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from quadruped_rl.eval_rough import push_sweep, terrain_suite
from quadruped_rl.evaluate import zero_policy
from quadruped_rl.rough import (
    TERRAINS,
    ActuatorConfig,
    Go1RoughEnv,
    PushConfig,
    RoughEnvConfig,
    TerrainConfig,
    grid_shape,
    make_heightmap,
    terrain_params,
    torque_speed_limit,
)


@pytest.fixture
def env() -> Go1RoughEnv:
    e = Go1RoughEnv()
    yield e
    e.close()


def test_gymnasium_api(env: Go1RoughEnv) -> None:
    check_env(env, skip_render_check=True)


def test_observation_matches_flat_env(env: Go1RoughEnv) -> None:
    obs, info = env.reset(seed=0, options={"terrain": "stairs", "difficulty": 0.5})
    assert obs.shape == (48,) and obs.dtype == np.float32  # blind: same obs as the flat policy
    assert info["terrain"] == "stairs" and info["step_height_m"] == pytest.approx(0.075)


@pytest.mark.parametrize("kind", TERRAINS)
def test_heightmaps(kind: str) -> None:
    tc = TerrainConfig()
    rng = np.random.default_rng(0)
    h = make_heightmap(kind, 1.0, rng, tc)
    assert h.shape == grid_shape(tc)
    assert h.min() >= 0.0 and h.max() <= tc.max_elevation
    x = np.linspace(tc.x_min, tc.x_max, h.shape[1])
    assert np.all(h[:, x < tc.start_flat - 1e-9] == 0.0)  # flat spawn zone
    if kind == "flat":
        assert h.max() == 0.0
    else:
        assert h.max() > 0.0


def test_stairs_geometry() -> None:
    tc = TerrainConfig()
    h = make_heightmap("stairs", 1.0, np.random.default_rng(0), tc)[0]
    step = terrain_params("stairs", 1.0, tc)["step_height_m"]
    levels = np.unique(np.round(h / step, 6))
    np.testing.assert_allclose(levels, np.arange(tc.steps_per_flight + 1))  # up AND down again


def test_slope_angle() -> None:
    tc = TerrainConfig()
    h = make_heightmap("slope", 0.5, np.random.default_rng(0), tc)[0]
    grad = np.max(np.diff(h)) / tc.cell
    expected = np.tan(np.deg2rad(terrain_params("slope", 0.5, tc)["slope_deg"]))
    assert grad == pytest.approx(expected, rel=1e-6)


def test_heightfield_is_loaded_into_mujoco(env: Go1RoughEnv) -> None:
    env.reset(seed=0, options={"terrain": "slope", "difficulty": 1.0})
    x = 1.0 + 2.0 + 0.5  # middle of the first plateau
    expected = 2.0 * np.tan(np.deg2rad(20.0)) + 0.005
    assert env.terrain_height(x, 0.0) == pytest.approx(expected, abs=1e-3)
    # A ray cast straight down hits the heightfield at the same height.
    import mujoco

    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(env.model, env.data, np.array([x, 0.0, 2.0]),
                         np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
    assert 2.0 - dist == pytest.approx(expected, abs=2e-3)


def test_standing_on_terrain_does_not_fall(env: Go1RoughEnv) -> None:
    env.reset(seed=1, options={"terrain": "rough", "difficulty": 1.0, "pushes": []})
    for _ in range(100):
        _, _, term, _, _ = env.step(np.zeros(12))
        assert not term
    assert env.data.qpos[2] > 0.2


def test_push_is_applied_and_strong_push_topples(env: Go1RoughEnv) -> None:
    env.reset(seed=0, options={"terrain": "flat", "pushes": [(0.1, 0.0, 400.0)]})
    vy = []
    fell = False
    for _ in range(100):
        _, _, term, _, _ = env.step(np.zeros(12))
        vy.append(float(env.data.qvel[1]))
        if term:
            fell = True
            break
    assert env.n_pushes == 1
    assert max(vy) > 1.0  # 400 N for 0.2 s on a ~13 kg robot
    assert fell


def test_random_pushes_follow_curriculum() -> None:
    e = Go1RoughEnv(RoughEnvConfig(push=PushConfig(interval_s=(0.2, 0.3))))
    e.reset(seed=0, options={"terrain": "flat"})
    assert e._push_max == pytest.approx(0.0)  # level 0 -> no push force
    e.push_level = e.cfg.n_levels - 1
    e.reset(seed=0, options={"terrain": "flat"})
    assert e._push_max == pytest.approx(e.cfg.push.max_force_n[1])
    for _ in range(30):
        e.step(np.zeros(12))
    assert e.n_pushes >= 2
    e.close()


def test_curriculum_promotes_and_demotes(env: Go1RoughEnv) -> None:
    env.reset(seed=0)
    env._kind = "stairs"
    env._command[0] = 0.5
    env._update_curriculum(distance=100.0, fell=False)
    assert env.levels["stairs"] == 1 and env.push_level == 1
    env._update_curriculum(distance=0.5, fell=False)  # too slow: stay
    assert env.levels["stairs"] == 1
    env._update_curriculum(distance=0.5, fell=True)
    assert env.levels["stairs"] == 0
    env._update_curriculum(distance=0.5, fell=True)
    assert env.levels["stairs"] == 0  # clipped at the easiest level


def test_curriculum_sets_difficulty_on_reset(env: Go1RoughEnv) -> None:
    env.levels = {k: env.cfg.n_levels - 1 for k in TERRAINS}
    _, info = env.reset(seed=3)
    assert info["difficulty"] == pytest.approx(1.0)


def test_actuator_model_matches_pd_when_ideal() -> None:
    """With zero latency/lag and nominal strength the Python PD equals MuJoCo's PD servo."""
    ideal = ActuatorConfig(latency_s=(0.0, 0.0), lag_tau_s=0.0, strength=(1.0, 1.0),
                           knee_speed=1e6, max_speed=2e6)
    a = Go1RoughEnv(RoughEnvConfig(actuator=ideal, push=PushConfig(enabled=False),
                                   domain_randomization=False))
    b = Go1RoughEnv(RoughEnvConfig(actuator=ActuatorConfig(enabled=False),
                                   push=PushConfig(enabled=False), domain_randomization=False))
    oa, _ = a.reset(seed=0, options={"terrain": "flat", "command_vx": 0.5})
    ob, _ = b.reset(seed=0, options={"terrain": "flat", "command_vx": 0.5})
    rng = np.random.default_rng(0)
    for _ in range(25):
        act = rng.uniform(-0.5, 0.5, 12)
        oa, *_ = a.step(act)
        ob, *_ = b.step(act)
    np.testing.assert_allclose(oa, ob, atol=1e-2)


def test_torque_speed_limit() -> None:
    ac = ActuatorConfig(knee_speed=15.0, max_speed=30.0)
    tau_max = np.full(4, 20.0)
    tau = np.array([50.0, 50.0, 50.0, -50.0])
    qd = np.array([0.0, 22.5, 40.0, 40.0])
    out = torque_speed_limit(tau, qd, tau_max, ac)
    # slow: full torque | half way down the curve | too fast: none | braking: full torque
    np.testing.assert_allclose(out, [20.0, 10.0, 0.0, -20.0])


def test_latency_is_randomized() -> None:
    e = Go1RoughEnv()
    lat = set()
    for s in range(20):
        e.reset(seed=s)
        lat.add(e._latency_steps)
        assert 0 <= e._latency_steps <= 5
    assert len(lat) > 1
    assert not np.allclose(e._strength, 1.0)
    e.close()


def test_eval_helpers_run() -> None:
    res = terrain_suite(zero_policy, seeds=1, suite=(("flat", "flat", 0.0),))
    assert set(res["flat"]) >= {"success_rate", "falls_per_minute", "mean_distance_m"}
    push = push_sweep(zero_policy, seeds=2, forces=(0.0,))
    assert push["0"]["recovery_rate"] == 1.0
