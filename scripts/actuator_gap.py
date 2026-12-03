"""Sim-to-sim gap from the actuator model: flat ground, ideal PD servo vs. actuator model.

Usage: python scripts/actuator_gap.py flat=models/go1_ppo curriculum=models/go1_rough_s0 \
           --out results/actuator_gap.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quadruped_rl.eval_rough import run
from quadruped_rl.evaluate import load_policy
from quadruped_rl.rough import ActuatorConfig, Go1RoughEnv, PushConfig, RoughEnvConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("policies", nargs="+", help="label=run_dir")
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--out", type=Path, default=Path("results/actuator_gap.json"))
    args = p.parse_args()
    variants = {
        "ideal_pd": ActuatorConfig(enabled=False),
        "actuator_model": ActuatorConfig(),
        "actuator_model_40ms_latency": ActuatorConfig(latency_s=(0.04, 0.04)),
    }
    res: dict[str, dict[str, dict[str, float]]] = {}
    for pair in args.policies:
        label, path = pair.split("=", 1)
        pol = load_policy(Path(path))
        res[label] = {}
        for name, ac in variants.items():
            env = Go1RoughEnv(RoughEnvConfig(actuator=ac, curriculum=False,
                                             push=PushConfig(enabled=False)))
            eps = [run(env, pol, 40_000 + i, {"terrain": "flat", "command_vx": 0.6})
                   for i in range(args.seeds)]
            env.close()
            res[label][name] = {
                "episodes": args.seeds,
                "fall_rate": float(np.mean([e["fell"] for e in eps])),
                "mean_distance_m": float(np.mean([e["distance_m"] for e in eps])),
                "mean_speed_mps": float(np.mean([e["distance_m"] / e["seconds"] for e in eps])),
            }
        print(label, json.dumps(res[label], indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"command_vx": 0.6, "results": res}, indent=2))


if __name__ == "__main__":
    main()
