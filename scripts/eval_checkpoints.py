"""Evaluate every saved checkpoint of a run to show how walking emerges during training.

Usage: python scripts/eval_checkpoints.py runs/main 10 results/checkpoints.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from quadruped_rl.evaluate import evaluate, load_policy


def main() -> None:
    run, episodes, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    steps = sorted(
        int(m.group(1))
        for p in (run / "checkpoints").glob("policy_*_steps.zip")
        if (m := re.search(r"policy_(\d+)_steps", p.name))
    )
    rows = []
    for s in steps:
        m = evaluate(load_policy(run, str(s)), episodes)
        rows.append({"steps": s, **m})
        v, err = m["mean_forward_speed_mps"], m["mean_abs_tracking_error_mps"]
        print(f"{s:>9d}  v={v:.3f}  err={err:.3f}  fall={m['fall_rate']:.2f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
