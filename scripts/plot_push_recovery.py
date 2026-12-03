"""Plot push recovery rate vs push force from the rough-terrain evaluation JSON files.

Usage: python scripts/plot_push_recovery.py results/rough_eval_*.json --out media/push_recovery.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("media/push_recovery.png"))
    args = p.parse_args()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for f in args.files:
        data = json.loads(f.read_text())
        for label, res in data["policies"].items():
            pushes = sorted(res["pushes"].values(), key=lambda r: r["force_n"])
            ax.plot([r["force_n"] for r in pushes], [100 * r["recovery_rate"] for r in pushes],
                    marker="o", label=f"{label} (n={pushes[0]['episodes']}/point)")
    ax.set(xlabel="lateral push force for 0.2 s [N]", ylabel="no fall within 5 s [%]",
           title="Push recovery while walking at 0.6 m/s")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)


if __name__ == "__main__":
    main()
