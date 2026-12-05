"""A small learned actuator network (Hwangbo et al. 2019 style), fit on simulated motor data.

There is no real Go1 motor log here, so the "ground truth" is a *harsher* analytic motor model
(:class:`NonIdealActuator`): the first-order actuator model used in training
(:mod:`quadruped_rl.rough`) plus a fixed 12 ms command latency, Coulomb + viscous joint friction
and a soft torque saturation. An MLP maps a short history of position errors and joint velocities
to the torque, exactly as one would fit it to motor logs:

    tau_t = MLP(e_t, ..., e_{t-5}, qdot_t, ..., qdot_{t-5}),   e = q_target - q   (250 Hz)

The fitted net then replaces the PD law inside the simulator (``ActuatorConfig.mode = "net"``)
so walking policies can be evaluated on it. Weights are stored as a small ``.npz`` and evaluated
in NumPy (no torch needed at simulation time).

Example:
    python -m quadruped_rl.actuator_net --policy models/go1_rough_s1 --out models/actuator_net.npz
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
HISTORY = 6  # samples of position error and joint velocity (24 ms at 250 Hz)


@dataclass
class NonIdealConfig:
    latency_steps: int = 3  # 12 ms at 250 Hz
    lag_tau_s: float = 0.005
    coulomb_nm: float = 0.4
    viscous_nms: float = 0.03
    knee_speed: float = 15.0
    max_speed: float = 30.0


class NonIdealActuator:
    """Stateful 'true' motor model for 12 joints, stepped at the physics rate."""

    def __init__(self, kp: float, kd: float, tau_max: FloatArray, dt: float,
                 cfg: NonIdealConfig | None = None) -> None:
        self.cfg = cfg or NonIdealConfig()
        self.kp, self.kd, self.dt = kp, kd, dt
        self.tau_max = np.asarray(tau_max, dtype=np.float64)
        self.reset(np.zeros(12))

    def reset(self, target: FloatArray) -> None:
        self._queue = [np.asarray(target, dtype=np.float64).copy()
                       for _ in range(self.cfg.latency_steps)]
        self._tau = np.zeros(12)

    def __call__(self, target: FloatArray, q: FloatArray, qd: FloatArray) -> FloatArray:
        c = self.cfg
        self._queue.append(np.asarray(target, dtype=np.float64).copy())
        tgt = self._queue.pop(0)
        tau_cmd = self.kp * (tgt - q) - self.kd * qd
        alpha = self.dt / (c.lag_tau_s + self.dt)
        self._tau += alpha * (tau_cmd - self._tau)
        # soft saturation of the motor current, then torque-speed curve
        tau = self.tau_max * np.tanh(self._tau / self.tau_max)
        frac = np.clip((c.max_speed - np.abs(qd)) / (c.max_speed - c.knee_speed), 0.0, 1.0)
        lim = np.where(tau * qd > 0, self.tau_max * frac, self.tau_max)
        tau = np.clip(tau, -lim, lim)
        # joint friction (gearbox): Coulomb (smoothed) + viscous
        tau = tau - c.coulomb_nm * np.tanh(qd / 0.1) - c.viscous_nms * qd
        return np.asarray(tau, dtype=np.float64)


class History:
    """Rolling history of position errors and joint velocities -> network features."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.err = np.zeros((HISTORY, 12))
        self.qd = np.zeros((HISTORY, 12))
        self._filled = False

    def push(self, err: FloatArray, qd: FloatArray) -> FloatArray:
        if not self._filled:  # first sample: assume steady state in the past
            self.err[:] = err
            self.qd[:] = qd
            self._filled = True
        else:
            self.err = np.roll(self.err, 1, axis=0)
            self.qd = np.roll(self.qd, 1, axis=0)
            self.err[0], self.qd[0] = err, qd
        return features(self.err, self.qd)


def features(err_hist: FloatArray, qd_hist: FloatArray) -> FloatArray:
    """(HISTORY, 12) histories -> (12, 2 * HISTORY) per-joint feature rows (scaled)."""
    return np.concatenate([err_hist.T * 5.0, qd_hist.T * 0.1], axis=1)


class ActuatorNet:
    """NumPy forward pass of the fitted MLP (softsign hidden units, as in Hwangbo et al.)."""

    def __init__(self, params: dict[str, FloatArray]) -> None:
        self.p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}

    @classmethod
    def load(cls, path: str | Path) -> ActuatorNet:
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def __call__(self, x: FloatArray) -> FloatArray:
        p = self.p
        h = x @ p["w0"] + p["b0"]
        h = h / (1.0 + np.abs(h))
        h = h @ p["w1"] + p["b1"]
        h = h / (1.0 + np.abs(h))
        return np.asarray((h @ p["w2"] + p["b2"])[:, 0] * p["out_scale"], dtype=np.float64)


# ------------------------------------------------------------------ data + fitting
def collect(policy_run: Path | None, n_steps: int, seed: int = 0,
            action_noise: float = 0.3) -> tuple[FloatArray, FloatArray]:
    """Drive the Go1 with the true motor model (policy + noise, random terrains and pushes) and
    record (features, torque) for every joint at every physics step."""
    from quadruped_rl.evaluate import load_policy, zero_policy
    from quadruped_rl.rough import ActuatorConfig, Go1RoughEnv, RoughEnvConfig

    cfg = RoughEnvConfig(actuator=ActuatorConfig(mode="nonideal"), curriculum=False)
    env = Go1RoughEnv(cfg)
    pol = load_policy(policy_run) if policy_run is not None else zero_policy
    rng = np.random.default_rng(seed)
    xs: list[FloatArray] = []
    ys: list[FloatArray] = []
    env.record_actuator = (xs, ys)
    obs, _ = env.reset(seed=seed, options={"difficulty": float(rng.uniform(0, 0.6))})
    for _ in range(n_steps):
        a = pol(obs) + rng.normal(0.0, action_noise, 12)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(1 << 30)),
                               options={"difficulty": float(rng.uniform(0, 0.6))})
    env.close()
    return np.concatenate(xs), np.concatenate(ys)


def fit(x: FloatArray, y: FloatArray, hidden: int = 32, epochs: int = 30, seed: int = 0,
        ) -> tuple[dict[str, FloatArray], dict[str, float]]:
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n_val = len(x) // 10
    va, tr = idx[:n_val], idx[n_val:]
    scale = float(np.std(y))
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y / scale, dtype=torch.float32)[:, None]

    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.Softsign(),
                              torch.nn.Linear(hidden, hidden), torch.nn.Softsign(),
                              torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        perm = torch.as_tensor(rng.permutation(tr))
        for b in perm.split(4096):
            loss = torch.nn.functional.mse_loss(net(xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        pred = net(xt[va]).numpy()[:, 0] * scale
    err = pred - y[va]
    # Baseline: what the training-time analytic model (ideal PD from e_t, qd_t) would predict.
    pd = 35.0 * x[va, 0] / 5.0 - 0.5 * x[va, HISTORY] / 0.1
    metrics = {
        "samples": float(len(x)), "val_samples": float(n_val),
        "rmse_nm": float(np.sqrt(np.mean(err**2))),
        "r2": float(1.0 - np.mean(err**2) / np.var(y[va])),
        "torque_std_nm": float(np.std(y[va])),
        "ideal_pd_rmse_nm": float(np.sqrt(np.mean((pd - y[va]) ** 2))),
    }
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    params = {f"w{i}": m.weight.detach().numpy().T.astype(np.float64) for i, m in enumerate(lin)}
    params.update({f"b{i}": m.bias.detach().numpy().astype(np.float64)
                   for i, m in enumerate(lin)})
    params["out_scale"] = np.array(scale)
    return params, metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, default=Path("models/go1_rough_s1"))
    p.add_argument("--steps", type=int, default=20_000, help="control steps of data (x5 x12)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("models/actuator_net.npz"))
    p.add_argument("--metrics", type=Path, default=Path("results/actuator_net_fit.json"))
    args = p.parse_args(argv)
    import torch

    torch.set_num_threads(2)
    x, y = collect(args.policy, args.steps)
    params, metrics = fit(x, y, epochs=args.epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **params)  # type: ignore[arg-type]
    metrics["control_steps"] = float(args.steps)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
