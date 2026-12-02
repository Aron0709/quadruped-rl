"""Fast sanity tests for the Go1 environment (run in a few seconds)."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from quadruped_rl import EnvConfig, Go1WalkEnv
from quadruped_rl.env import DEFAULT_POSE
from quadruped_rl.evaluate import evaluate, random_policy, zero_policy
from quadruped_rl.train import make_config


@pytest.fixture
def env() -> Go1WalkEnv:
    e = Go1WalkEnv()
    yield e
    e.close()


def test_gymnasium_api(env: Go1WalkEnv) -> None:
    check_env(env, skip_render_check=True)


def test_spaces_and_obs(env: Go1WalkEnv) -> None:
    obs, info = env.reset(seed=0)
    assert obs.shape == (48,) and obs.dtype == np.float32
    assert env.action_space.shape == (12,)
    assert 0.3 <= info["command_vx"] <= 1.0
    # Command is the last block of the observation.
    assert obs[-3] == pytest.approx(info["command_vx"])


def test_command_override(env: Go1WalkEnv) -> None:
    obs, _ = env.reset(seed=0, options={"command_vx": 0.42})
    assert obs[-3] == pytest.approx(0.42)


def test_reset_is_deterministic() -> None:
    a, b = Go1WalkEnv(), Go1WalkEnv()
    oa, _ = a.reset(seed=123)
    ob, _ = b.reset(seed=123)
    np.testing.assert_allclose(oa, ob)
    for _ in range(20):
        act = np.full(12, 0.3)
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(act)
    np.testing.assert_allclose(oa, ob)
    assert ra == pytest.approx(rb)


def test_default_stance_is_stable(env: Go1WalkEnv) -> None:
    env.reset(seed=0)
    for _ in range(100):  # 2 seconds
        _, _, term, _, info = env.step(np.zeros(12))
        assert not term
    assert env.data.qpos[2] > 0.2  # trunk still up
    np.testing.assert_allclose(env.data.qpos[7:], DEFAULT_POSE, atol=0.3)  # PD sag under gravity


def test_reward_terms_finite(env: Go1WalkEnv) -> None:
    env.reset(seed=0)
    _, r, _, _, info = env.step(env.action_space.sample())
    terms = info["reward_terms"]
    assert set(terms) >= {"tracking_lin_vel", "orientation", "torques", "action_rate", "feet_slip"}
    assert all(np.isfinite(v) for v in terms.values())
    assert np.isfinite(r)


def test_fall_terminates(env: Go1WalkEnv) -> None:
    env.reset(seed=0)
    env.data.qpos[3:7] = [0.0, 1.0, 0.0, 0.0]  # flip upside down (180 deg about x)
    _, r, term, trunc, info = env.step(np.zeros(12))
    assert term and not trunc and info["fell"]
    assert r < 0


def test_truncation_at_time_limit() -> None:
    env = Go1WalkEnv(EnvConfig(episode_seconds=0.2))
    env.reset(seed=0)
    for _ in range(10):
        _, _, term, trunc, _ = env.step(np.zeros(12))
    assert trunc and not term


def test_domain_randomization_changes_physics() -> None:
    env = Go1WalkEnv()
    env.reset(seed=1)
    m1 = env.model.body_mass[env._trunk_id]
    env.reset(seed=2)
    assert env.model.body_mass[env._trunk_id] != m1
    nodr = Go1WalkEnv(EnvConfig(domain_randomization=False))
    nodr.reset(seed=1)
    assert nodr.model.body_mass[nodr._trunk_id] == pytest.approx(nodr._nominal_trunk_mass)


def test_ablation_config() -> None:
    cfg = make_config(["feet_air_time", "feet_slip"])
    assert cfg.rewards.feet_air_time == 0.0 and cfg.rewards.feet_slip == 0.0
    assert cfg.rewards.tracking_lin_vel > 0
    with pytest.raises(ValueError):
        make_config(["not_a_term"])


def test_evaluate_baselines_smoke() -> None:
    cfg = EnvConfig(episode_seconds=0.5)
    for pol in (random_policy(0), zero_policy):
        m = evaluate(pol, episodes=2, cfg=cfg)
        assert m["episodes"] == 2 and 0.0 <= m["fall_rate"] <= 1.0


def test_ppo_smoke() -> None:
    from stable_baselines3 import PPO

    model = PPO("MlpPolicy", Go1WalkEnv(EnvConfig(episode_seconds=1.0)), n_steps=64,
                batch_size=32, n_epochs=1, device="cpu")
    model.learn(64)


def test_render_rgb() -> None:
    env = Go1WalkEnv(render_mode="rgb_array", render_size=(64, 80))
    env.reset(seed=0)
    try:
        img = env.render()
    except Exception as exc:  # no OpenGL context available on this machine
        pytest.skip(f"rendering unavailable: {exc}")
    assert img is not None and img.shape == (64, 80, 3) and img.max() > 0
    env.close()


def test_wall_clock_limit_stops_training() -> None:
    from stable_baselines3 import PPO

    from quadruped_rl.train import WallClockLimit

    model = PPO("MlpPolicy", Go1WalkEnv(EnvConfig(episode_seconds=1.0)), n_steps=32,
                batch_size=32, n_epochs=1, device="cpu")
    model.learn(10_000, callback=WallClockLimit(max_minutes=0.0))
    assert model.num_timesteps < 10_000


def test_released_policy_walks_forward() -> None:
    """Regression test: the committed checkpoint should move the robot forward without falling."""
    from pathlib import Path

    from quadruped_rl.evaluate import load_policy, run_episode

    run = Path(__file__).resolve().parents[1] / "models" / "go1_ppo"
    if not (run / "policy.zip").exists():
        pytest.skip("released model not present")
    env = Go1WalkEnv(EnvConfig(episode_seconds=3.0, domain_randomization=False))
    stats = run_episode(env, load_policy(run), seed=0, command_vx=0.6)
    assert not stats.fell
    assert stats.distance_m > 0.8  # > ~0.27 m/s over 3 s
