"""Fast tests for the perceptive (height-scan) env and the blind -> perceptive expansion."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from quadruped_rl.eval_rough import is_perceptive, speed_sweep, terrain_suite
from quadruped_rl.evaluate import zero_policy
from quadruped_rl.perceptive import (
    BLIND_OBS_DIM,
    Go1PerceptiveEnv,
    PerceptiveEnvConfig,
    ScanConfig,
    expand_blind_policy,
)
from quadruped_rl.rough import Go1RoughEnv, terrain_params

ROOT = Path(__file__).resolve().parents[1]
BLIND_RUN = ROOT / "models" / "go1_rough_s1"


@pytest.fixture
def env() -> Go1PerceptiveEnv:
    e = Go1PerceptiveEnv()
    yield e
    e.close()


def test_gymnasium_api(env: Go1PerceptiveEnv) -> None:
    check_env(env, skip_render_check=True)


def test_observation_is_blind_obs_plus_scan(env: Go1PerceptiveEnv) -> None:
    obs, _ = env.reset(seed=0, options={"terrain": "flat"})
    n = ScanConfig().n_points
    assert obs.shape == (BLIND_OBS_DIM + n,) and env.observation_space.shape == obs.shape
    # The first 48 entries are exactly the blind rough-env observation.
    blind = Go1RoughEnv()
    ob, _ = blind.reset(seed=0, options={"terrain": "flat"})
    np.testing.assert_allclose(obs[:BLIND_OBS_DIM], ob, atol=1e-6)
    blind.close()


def _place(env: Go1PerceptiveEnv, x: float, yaw: float = 0.0) -> None:
    env.data.qpos[0] = x
    env.data.qpos[1] = 0.0
    env.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    mujoco.mj_forward(env.model, env.data)


def test_scan_sees_stairs_ahead(env: Go1PerceptiveEnv) -> None:
    env.reset(seed=0, options={"terrain": "stairs", "difficulty": 0.5})
    step = terrain_params("stairs", 0.5, env.cfg.terrain)["step_height_m"]
    _place(env, 0.75)  # 25 cm before the first step
    scan = env.height_scan(noisy=False).reshape(len(env.cfg.scan.xs), len(env.cfg.scan.ys))
    base = float(env.data.qpos[2]) - env.cfg.scan.offset
    xs = np.asarray(env.cfg.scan.xs)
    # points over the start zone see the ground at 0, the ones 0.4 m ahead see the second step
    assert scan[xs == 0.0, 3] == pytest.approx(base - 0.005, abs=1e-6)
    assert scan[np.isclose(xs, 0.4), 3] == pytest.approx(base - 0.005 - step, abs=1e-6)
    # every scan value agrees with the scalar terrain lookup
    pts = env.scan_points()
    ref = [base - env.terrain_height(px, py) for px, py in pts]
    np.testing.assert_allclose(scan.ravel(), ref, atol=1e-9)


def test_scan_rotates_with_heading(env: Go1PerceptiveEnv) -> None:
    env.reset(seed=0, options={"terrain": "flat"})
    _place(env, 2.0, yaw=np.pi / 2)
    pts = env.scan_points()
    forward = np.argmax(np.asarray(env.cfg.scan.xs)) * len(env.cfg.scan.ys) + 3  # x = 0.8, y = 0
    np.testing.assert_allclose(pts[forward], [2.0, 0.8], atol=1e-9)  # facing +y


def test_scan_noise_is_bounded(env: Go1PerceptiveEnv) -> None:
    env.reset(seed=0, options={"terrain": "flat"})
    clean = env.height_scan(noisy=False)
    noisy = env.height_scan(noisy=True)
    sc = env.cfg.scan
    assert not np.allclose(clean, noisy)
    assert np.max(np.abs(noisy - clean)) <= sc.noise + sc.bias + 1e-9


def test_forward_progress_reward(env: Go1PerceptiveEnv) -> None:
    env.reset(seed=0, options={"terrain": "flat", "command_vx": 0.5})
    env.data.qvel[0] = 0.25
    assert env._reward_terms(np.zeros(12))["forward_progress"] == pytest.approx(0.5)
    env.data.qvel[0] = 2.0
    assert env._reward_terms(np.zeros(12))["forward_progress"] == pytest.approx(1.0)


def test_curriculum_demotes_when_stopping(env: Go1PerceptiveEnv) -> None:
    env.reset(seed=0)
    env._kind = "stairs"
    env._command[0] = 0.5  # goal: 10 m in 20 s
    env.levels["stairs"] = 3
    env._update_curriculum(distance=6.0, fell=False)
    assert env.levels["stairs"] == 4
    env._update_curriculum(distance=4.0, fell=False)  # between 25 % and 50 %: stay
    assert env.levels["stairs"] == 4
    env._update_curriculum(distance=1.0, fell=False)  # stopped in front of the stairs: down
    assert env.levels["stairs"] == 3


def test_expanded_policy_reproduces_blind_policy() -> None:
    """Zero scan weights + rescaled output layer: same joint targets as the blind policy."""
    import pickle

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    cfg = PerceptiveEnvConfig()
    venv = VecNormalize(DummyVecEnv([lambda: Go1PerceptiveEnv(cfg)]), clip_obs=10.0)
    model = PPO("MlpPolicy", venv, device="cpu", policy_kwargs=dict(
        net_arch=dict(pi=[256, 128], vf=[256, 128]), activation_fn=torch.nn.ELU))
    expand_blind_policy(model, BLIND_RUN, venv, new_action_scale=cfg.action_scale)
    old = PPO.load(BLIND_RUN / "policy.zip", device="cpu")
    with open(BLIND_RUN / "vecnormalize.pkl", "rb") as f:
        old_rms = pickle.load(f).obs_rms
    rms = venv.obs_rms

    def mean_action(m: PPO, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            d = m.policy.get_distribution(torch.as_tensor(x[None], dtype=torch.float32))
            return d.distribution.mean.numpy()[0]

    env = Go1PerceptiveEnv(cfg)
    obs, _ = env.reset(seed=0, options={"terrain": "stairs", "difficulty": 0.5})
    k = 0.3 / cfg.action_scale
    for _ in range(5):
        new = mean_action(model, np.clip((obs - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10))
        blind = obs[:BLIND_OBS_DIM].astype(np.float64)
        blind[30:42] /= k  # previous action in the blind policy's units
        ref = mean_action(old, np.clip((blind - old_rms.mean) / np.sqrt(old_rms.var + 1e-8),
                                       -10, 10))
        np.testing.assert_allclose(new * cfg.action_scale, ref * 0.3, atol=1e-4)
        obs, *_ = env.step(np.clip(new, -1, 1))
    env.close()


def test_eval_helpers_perceptive() -> None:
    assert not is_perceptive(BLIND_RUN)
    res = terrain_suite(zero_policy, seeds=1, suite=(("flat", "flat", 0.0),), perceptive=True)
    assert res["flat"]["fall_rate"] == 0.0
    sp = speed_sweep(zero_policy, seeds=1, commands=(0.5,), seconds=3.0, perceptive=True)
    assert abs(sp["0.5"]["mean_vx"]) < 0.1 and sp["0.5"]["abs_tracking_error"] > 0.4


def test_weaker_pushes_on_stairs(env: Go1PerceptiveEnv) -> None:
    env.push_level = env.cfg.n_levels - 1
    env.reset(seed=0, options={"terrain": "flat"})
    full = env._push_max
    env.reset(seed=0, options={"terrain": "stairs"})
    assert env._push_max == pytest.approx(full * env.cfg.stairs_push_scale)
    env.reset(seed=0, options={"terrain": "stairs", "push_scale": 80.0})  # explicit: untouched
    assert env._push_max == pytest.approx(80.0)


def test_feet_clearance_reward(env: Go1PerceptiveEnv) -> None:
    env.reset(seed=0, options={"terrain": "flat"})
    env._last_contact[:] = True  # all feet on the ground: no clearance reward
    assert env.feet_clearance() == 0.0
    env._last_contact[:] = False
    env.data.qpos[2] += 0.5  # lift the whole robot: every foot well above the ground
    mujoco.mj_forward(env.model, env.data)
    assert env.feet_clearance() == pytest.approx(4.0)
    assert "feet_clearance" in env._reward_terms(np.zeros(12))


def test_merge_partial_results(tmp_path: Path) -> None:
    import json

    from quadruped_rl.eval_rough import merge_results

    a = {"seeds": 50, "policies": {"p": {"run": "x", "terrains": {"flat": {"s": 1}}}}}
    b = {"seeds": 50, "policies": {"p": {"run": "x", "terrains": {"stairs": {"s": 0}},
                                         "pushes": {"25": {"r": 1}}}}}
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    m = merge_results([tmp_path / "a.json", tmp_path / "b.json"])
    assert list(m["policies"]["p"]["terrains"]) == ["flat", "stairs"]
    assert m["policies"]["p"]["pushes"] == {"25": {"r": 1}} and m["seeds"] == 50


def test_leg_collision_penalty(env: Go1PerceptiveEnv) -> None:
    env.reset(seed=0, options={"terrain": "flat"})
    assert env.leg_collisions() == 0  # standing on the feet only
    assert env._reward_terms(np.zeros(12))["collision"] == 0.0
    # Drop the trunk until the knees (thigh / calf capsules) rest on the ground.
    env.data.qpos[2] = 0.06
    mujoco.mj_forward(env.model, env.data)
    assert env.leg_collisions() > 0
    assert env.cfg.rewards.collision < 0  # type: ignore[attr-defined]


def test_stairs_eval_fixed_heights() -> None:
    from quadruped_rl.eval_rough import stairs_difficulty, stairs_eval

    assert stairs_difficulty(0.075) == pytest.approx(0.5)
    assert terrain_params("stairs", stairs_difficulty(0.125),
                          PerceptiveEnvConfig().terrain)["step_height_m"] == pytest.approx(0.125)
    res = stairs_eval(zero_policy, seeds=1, heights=(0.05,), perceptive=True)
    r = res["5cm"]
    assert r["climbed_rate"] == 0.0 and r["success_rate"] == 0.0  # standing still
    assert r["step_height_m"] == 0.05 and r["fall_rate"] == 0.0


def test_start_level() -> None:
    cfg = PerceptiveEnvConfig(start_level=3)
    e = Go1PerceptiveEnv(cfg)
    assert all(v == 3 for v in e.levels.values())
    e.close()


def test_view_script_imports() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("view", ROOT / "scripts" / "view.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.DEFAULT_DIFFICULTY) == {"flat", "slope", "stairs", "rough"}


def test_hard_stairs_episodes_skip_the_curriculum() -> None:
    e = Go1PerceptiveEnv(PerceptiveEnvConfig(hard_stairs_prob=1.0,
                                             terrain_probs=(0.0, 0.0, 1.0, 0.0)))
    _, info = e.reset(seed=0)
    lo, hi = e.cfg.hard_stairs_range
    assert info["terrain"] == "stairs" and lo <= info["difficulty"] <= hi
    e._update_curriculum(distance=0.0, fell=True)
    assert e.levels["stairs"] == 0  # unchanged (was 0) and no error
    e.levels["stairs"] = 2
    e._update_curriculum(distance=0.0, fell=True)
    assert e.levels["stairs"] == 2
    e.close()
