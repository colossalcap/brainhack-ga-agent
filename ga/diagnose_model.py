"""Show what a trained network actually does: spinning, camping, wasting bombs.

    python ga/diagnose_model.py --model model.pt --episodes 5
    python ga/diagnose_model.py --model logs/ga_ae/best_policy.npz --compare model_v2.pt

It plays against random moves. Networks from both trainers work, as exported models
or as checkpoints. The numbers are also saved as JSON.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation import LEFT, OPPONENTS, RIGHT, STAY, longest_run, play
from network import load_player

ACTION_NAMES = ["forward", "backward", "left", "right", "stay", "bomb"]
TILES = {5.0: "mission", 2.0: "resource", 1.0: "recon"}  # reward for picking each one up


def diagnose(path, episodes):
    player = load_player(path)
    games = [play(player, [None] * OPPONENTS, seed=i * 137 + 42) for i in range(episodes)]
    scores = [sum(g.rewards) for g in games]
    actions = Counter(a for g in games for a in g.actions)
    cells = Counter(c for g in games for c in g.cells)
    return {
        "episodes": episodes,
        "average score": float(np.mean(scores)),
        "lowest score": min(scores),
        "highest score": max(scores),
        "cells visited per game": float(np.mean([len(set(g.cells)) for g in games])),
        "bombs per game": actions[5] / episodes,
        "longest spin": max(longest_run(g.actions, (LEFT, RIGHT)) for g in games),
        "longest stay": max(longest_run(g.actions, (STAY,)) for g in games),
        "actions, %": {name: 100 * actions[i] / actions.total() for i, name in enumerate(ACTION_NAMES)},
        "tiles collected": dict(Counter(TILES[r] for g in games for r in g.rewards if r in TILES)),
        "most visited cells": cells.most_common(3),
    }


def advice(stats):
    """Training options that would push against the bad habits in the report."""
    share = stats["actions, %"]
    if share["bomb"] > 25:
        yield f"{share['bomb']:.0f}% of its moves are bombs: try --bomb-penalty {max(2, share['bomb'] / 10):.1f}"
    if share["stay"] > 20:
        yield f"{share['stay']:.0f}% of its moves are standing still: try --stay-penalty {max(0.5, share['stay'] / 20):.1f}"
    if stats["longest spin"] > 10:
        yield f"it turned {stats['longest spin']} times in a row: try --spin-penalty {max(1, stats['longest spin'] / 10):.1f}"
    if stats["cells visited per game"] < 40:
        yield f"it saw only {stats['cells visited per game']:.0f} of 256 cells: try a higher --explore-bonus"


def report(title, stats):
    print(f"\n{title}")
    for key, value in stats.items():
        if isinstance(value, dict):
            value = ", ".join(f"{k} {v:.0f}" for k, v in value.items()) or "none"
        print(f"  {key:24s} {value:.1f}" if isinstance(value, float) else f"  {key:24s} {value}")
    for line in advice(stats):
        print(f"  - {line}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", "--checkpoint", default="model.pt", help="exported .pt model or .npz checkpoint")
    ap.add_argument("--compare", help="a second network to report on")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--out", default="diagnostic_report.json")
    args = ap.parse_args()
    results = {path: diagnose(path, args.episodes) for path in filter(None, (args.model, args.compare))}
    for path, stats in results.items():
        report(path, stats)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
