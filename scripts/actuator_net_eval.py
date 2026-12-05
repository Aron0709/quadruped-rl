"""Policy robustness under three motor models: the training-time actuator model, the harsher
"non-ideal" motor, and the learned actuator network fitted to the non-ideal motor.

Example:
    python scripts/actuator_net_eval.py blind_s1=models/go1_rough_s1 \\
        perceptive=models/go1_perceptive --seeds 30 --out results/actuator_net_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quadruped_rl.eval_rough import is_perceptive, terrain_suite
from quadruped_rl.evaluate import load_policy

SUITE = (
    ("flat", "flat", 0.0),
    ("slope_mid", "slope", 0.5),
    ("stairs_low", "stairs", 0.25),
    ("stairs_mid", "stairs", 0.5),
    ("rough_mid", "rough", 0.5),
)
MODES = ("model", "nonideal", "net")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policies", nargs="+", help="label=run_dir")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("results/actuator_net_eval.json"))
    args = p.parse_args()
    out: dict[str, object] = {"seeds": args.seeds, "command_vx": 0.6, "policies": {}}
    for pair in args.policies:
        label, path = pair.split("=", 1)
        pol, perc = load_policy(Path(path)), is_perceptive(Path(path))
        res = {m: terrain_suite(pol, args.seeds, suite=SUITE, perceptive=perc, actuator_mode=m)
               for m in MODES}
        out["policies"][label] = res  # type: ignore[index]
        for m in MODES:
            print(label, m, {k: (v["success_rate"], round(v["mean_distance_m"], 2))
                             for k, v in res[m].items()}, flush=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
