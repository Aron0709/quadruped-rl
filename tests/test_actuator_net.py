"""Fast tests for the non-ideal motor model and the learned actuator network (tiny data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from quadruped_rl.actuator_net import (
    HISTORY,
    ActuatorNet,
    History,
    NonIdealActuator,
    NonIdealConfig,
    collect,
    fit,
)
from quadruped_rl.rough import ActuatorConfig, Go1RoughEnv, PushConfig, RoughEnvConfig


def test_nonideal_motor_latency_friction_saturation() -> None:
    cfg = NonIdealConfig(latency_steps=3, lag_tau_s=0.0, coulomb_nm=0.4, viscous_nms=0.0)
    m = NonIdealActuator(kp=35.0, kd=0.0, tau_max=np.full(12, 20.0), dt=0.004, cfg=cfg)
    q, qd = np.zeros(12), np.zeros(12)
    target = np.full(12, 0.1)
    out = [m(target, q, qd)[0] for _ in range(5)]
    assert out[:3] == [0.0, 0.0, 0.0]  # the command arrives after 3 physics steps
    assert out[3] == pytest.approx(20.0 * np.tanh(3.5 / 20.0))  # soft saturation of 35 * 0.1
    big = m(np.full(12, 10.0), q, qd)[0]
    assert big < 20.0  # never above tau_max
    moving = m(target, q, np.full(12, 1.0))[0]
    assert moving < out[3]  # friction opposes the motion


def test_history_features() -> None:
    h = History()
    f = h.push(np.full(12, 0.1), np.full(12, 2.0))
    assert f.shape == (12, 2 * HISTORY)
    np.testing.assert_allclose(f[:, :HISTORY], 0.5)  # first sample fills the history
    f = h.push(np.zeros(12), np.zeros(12))
    assert f[0, 0] == 0.0 and f[0, 1] == pytest.approx(0.5)


def test_fit_and_net_in_simulation(tmp_path: Path) -> None:
    x, y = collect(None, 60, action_noise=0.5)
    assert x.shape == (60 * 5 * 12, 2 * HISTORY) and y.shape == (len(x),)
    params, metrics = fit(x, y, epochs=2)
    assert np.isfinite(metrics["rmse_nm"])
    path = tmp_path / "net.npz"
    np.savez(path, **params)  # type: ignore[arg-type]
    net = ActuatorNet.load(path)
    assert net(x[:12]).shape == (12,)
    cfg = RoughEnvConfig(actuator=ActuatorConfig(mode="net", net_path=str(path)),
                         push=PushConfig(enabled=False))
    env = Go1RoughEnv(cfg)
    env.reset(seed=0, options={"terrain": "flat"})
    for _ in range(10):
        obs, *_ = env.step(np.zeros(12))
    assert np.all(np.isfinite(obs))
    assert np.all(np.abs(env.data.ctrl) <= env._tau_max * 1.15 + 1e-9)
    env.close()


def test_nonideal_mode_runs_and_stands() -> None:
    env = Go1RoughEnv(RoughEnvConfig(actuator=ActuatorConfig(mode="nonideal"),
                                     push=PushConfig(enabled=False)))
    env.reset(seed=0, options={"terrain": "flat"})
    for _ in range(100):
        _, _, term, _, _ = env.step(np.zeros(12))
        assert not term
    assert env.data.qpos[2] > 0.2
    env.close()
