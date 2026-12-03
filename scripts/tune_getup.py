"""Random search over the get-up roll postures on fall states produced by strong pushes.

Usage: python scripts/tune_getup.py --trials 150 --out results/getup_tuning.json
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from quadruped_rl.recovery import GetUpParams, recover
from quadruped_rl.rough import Go1RoughEnv, PushConfig, RoughEnvConfig


def fall_states(n: int, seed0: int) -> list[tuple[Go1RoughEnv, int]]:
    """Seeds whose (zero-action stance + strong push) episode ends in a fall."""
    out = []
    env = Go1RoughEnv(RoughEnvConfig(push=PushConfig(enabled=False), curriculum=False))
    s = seed0
    while len(out) < n:
        if knock_over(env, s):
            out.append((env, s))
        s += 1
    return out


def knock_over(env: Go1RoughEnv, seed: int) -> bool:
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi)
    f = rng.uniform(300.0, 500.0)
    env.reset(seed=seed, options={"terrain": "flat",
                                  "pushes": [(0.2, f * np.cos(ang), f * np.sin(ang))]})
    fell = False
    for _ in range(100):
        *_, term, _, _ = env.step(np.zeros(12))
        fell = fell or term
    return fell


def score(params: GetUpParams, seeds: list[int], env: Go1RoughEnv) -> float:
    ok = 0
    for s in seeds:
        knock_over(env, s)
        ok += recover(env, params=params)[0]
    return ok / len(seeds)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=150)
    p.add_argument("--falls", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("results/getup_tuning.json"))
    args = p.parse_args()
    env, _ = fall_states(1, 0)[0]
    seeds = [s for _, s in fall_states(args.falls, 0)]
    rng = np.random.default_rng(0)
    best = GetUpParams()
    best_score = score(best, seeds, env)
    history = [best_score]
    print("default", best_score, flush=True)
    lo = np.array([-0.86, -0.6, -2.8])
    hi = np.array([0.86, 4.0, -0.9])
    for t in range(args.trials):
        cand = copy.deepcopy(best)
        for name in ("roll1_down", "roll1_up", "roll2_down", "roll2_up"):
            if t < args.trials // 3:  # global samples first, then local perturbations
                v = rng.uniform(lo, hi)
            else:
                v = np.clip(np.array(getattr(best, name)) + rng.normal(0, 0.3, 3), lo, hi)
            setattr(cand, name, tuple(float(x) for x in v))
        sc = score(cand, seeds, env)
        if sc > best_score:
            best, best_score = cand, sc
            print(t, best_score, asdict(best), flush=True)
        history.append(best_score)
        if best_score >= 1.0:  # every training fall recovered: stop early
            break
    # Held-out fall states for an honest estimate.
    test = [s for _, s in fall_states(args.falls * 3, 10_000)]
    result = {"train_falls": len(seeds), "train_success": best_score,
              "test_falls": len(test), "test_success": score(best, test, env),
              "default_test_success": score(GetUpParams(), test, env),
              "params": asdict(best), "trials_run": len(history) - 1}
    print(json.dumps(result, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
