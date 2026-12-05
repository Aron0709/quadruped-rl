"""Print the README tables (Markdown) for the blind-vs-perceptive comparison from results JSON.

Example:
    python scripts/perceptive_tables.py results/perceptive_eval.json
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def cell(r: dict[str, Any]) -> str:
    return (f"{100 * r['success_rate']:.0f} % · {r['falls_per_minute']:.1f} · "
            f"{r['mean_distance_m']:.1f} m")


def main() -> None:
    from quadruped_rl.eval_rough import merge_results

    pols: dict[str, dict[str, Any]] = merge_results([Path(f) for f in sys.argv[1:]])["policies"]
    labels = list(pols)
    names: list[str] = []
    for p in pols.values():
        names += [n for n in p["terrains"] if n not in names]
    print("| terrain | " + " | ".join(labels) + " |")
    print("|---" * (len(labels) + 1) + "|")
    for n in names:
        row = [cell(pols[lab]["terrains"][n]) if n in pols[lab]["terrains"] else "–"
               for lab in labels]
        print(f"| {n} | " + " | ".join(row) + " |")
    print()
    print("| command | " + " | ".join(labels) + " |")
    print("|---" * (len(labels) + 1) + "|")
    cmds = next(iter(pols.values())).get("flat_speed", {})
    for c in cmds:
        row = [f"{pols[lab]['flat_speed'][c]['mean_vx']:.2f} m/s" if "flat_speed" in pols[lab]
               else "–" for lab in labels]
        print(f"| {c} m/s | " + " | ".join(row) + " |")
    if all("pushes" in p for p in pols.values()):
        print()
        print("| push | " + " | ".join(labels) + " |")
        print("|---" * (len(labels) + 1) + "|")
        for f in next(iter(pols.values()))["pushes"]:
            row = [f"{100 * pols[lab]['pushes'][f]['recovery_rate']:.0f} %" for lab in labels]
            print(f"| {f} N | " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
