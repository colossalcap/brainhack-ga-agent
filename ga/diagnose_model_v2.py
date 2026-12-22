"""
diagnose_model_v2.py — Inspect what a V2 trained model actually DOES.

Same diagnostics as diagnose_model.py but uses the V2 observation
pipeline (direction one-hot, 1764-dim input).

Usage:
    python ga/diagnose_model_v2.py --model model_v2.pt --episodes 5
    python ga/diagnose_model_v2.py --checkpoint logs/ga_ae_v2/best_policy.npz --episodes 10
"""

from __future__ import annotations

import argparse, json, sys, os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config

ACTION_NAMES = ["FORWARD", "BACKWARD", "LEFT", "RIGHT", "STAY", "PLACE_BOMB"]


def load_model_from_pt_v2(path: str):
    """Load V2 TorchScript model."""
    import torch
    from train_ga_v2 import flatten_observation_v2

    model = torch.jit.load(path, map_location="cpu")
    model.eval()

    zframe = np.zeros((7, 5, 25), dtype=np.float32)
    prev_vcs = [zframe.copy()]

    def act(obs):
        nonlocal prev_vcs
        if obs.get("step", 0) == 0:
            prev_vcs = [zframe.copy()]
        vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
        flat = flatten_observation_v2(obs, compact=True, prev_vcs=prev_vcs)
        flat = np.asarray(flat, dtype=np.float32)
        prev_vcs.append(np.asarray(vc, dtype=np.float32))
        if len(prev_vcs) > 1:
            prev_vcs.pop(0)
        t = torch.from_numpy(flat).unsqueeze(0).float()
        with torch.no_grad():
            q = model(t).squeeze(0).numpy()
        am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
        return int(np.argmax(np.where(am > 0.5, q, -np.inf)))
    return act


def load_model_from_npz_v2(path: str):
    """Load from V2 best_policy.npz."""
    from train_ga_v2 import MLPPolicy, flatten_observation_v2

    ckpt = np.load(path, allow_pickle=True)
    policy = MLPPolicy(int(ckpt["input_dim"]), hidden_sizes=list(ckpt["hidden_sizes"]))
    policy.theta = ckpt["theta"]
    fitness = float(ckpt.get("fitness", ckpt.get("best_fitness", 0)))

    zframe = np.zeros((7, 5, 25), dtype=np.float32)
    prev_vcs = [zframe.copy()]

    def act(obs):
        nonlocal prev_vcs
        if obs.get("step", 0) == 0:
            prev_vcs = [zframe.copy()]
        vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
        flat = flatten_observation_v2(obs, compact=True, prev_vcs=prev_vcs)
        flat = np.asarray(flat, dtype=np.float32)
        prev_vcs.append(np.asarray(vc, dtype=np.float32))
        if len(prev_vcs) > 1:
            prev_vcs.pop(0)
        am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
        return policy.act(flat, am)

    return act, fitness


def run_diagnosis(act_fn, num_episodes: int = 5, novice: bool = True) -> dict:
    cfg = default_config()
    cfg.env.novice = novice
    cfg.env.render_mode = None

    action_counts = Counter()
    stay_count = 0
    bombs_placed = 0
    all_rewards = []
    all_cells = set()
    total_damage = 0.0
    visited_counter = Counter()

    for ep in range(num_episodes):
        env = Bomberman(cfg)
        env.reset(seed=ep * 137 + 42)
        ep_reward = 0.0

        for agent in env.agent_iter():
            obs, reward, term, trunc, info = env.last()

            if agent == "agent_0":
                ep_reward += float(reward) if reward else 0.0
                if term or trunc:
                    env.step(None)
                else:
                    act = act_fn(obs)
                    action_counts[act] += 1
                    if act == 4: stay_count += 1
                    if act == 5: bombs_placed += 1
                    loc = obs.get("location", [0, 0])
                    cell = (int(loc[0]), int(loc[1]))
                    all_cells.add(cell)
                    visited_counter[cell] += 1
                    env.step(act)
            else:
                if term or trunc:
                    env.step(None)
                else:
                    env.step(env.action_space(agent).sample())
        env.close()
        all_rewards.append(ep_reward)

    total_actions = sum(action_counts.values()) or 1
    return {
        "episodes": num_episodes,
        "avg_reward": float(np.mean(all_rewards)),
        "min_reward": float(min(all_rewards)),
        "max_reward": float(max(all_rewards)),
        "total_actions": total_actions,
        "action_counts": dict(action_counts),
        "action_pct": {ACTION_NAMES[k]: action_counts.get(k, 0) / total_actions * 100 for k in range(6)},
        "unique_cells": len(all_cells),
        "stay_count": stay_count,
        "bombs_placed": bombs_placed,
        "most_visited": visited_counter.most_common(3),
    }


def print_report(stats: dict, label: str = "PRIMARY MODEL"):
    print(f"\n{'='*60}")
    print(f"  DIAGNOSTIC REPORT: {label}")
    print(f"{'='*60}")
    print(f"  Episodes:          {stats['episodes']}")
    print(f"  Avg reward:       {stats['avg_reward']:8.1f}  (min={stats['min_reward']:.0f}, max={stats['max_reward']:.0f})")
    print(f"  Avg steps/ep:        {stats['total_actions'] // stats['episodes']}")
    print(f"  Avg unique cells:    {stats['unique_cells']} / 256")
    print(f"\n  ── ACTION DISTRIBUTION ──")
    for k, v in stats["action_pct"].items():
        bar = "█" * int(v / 2)
        print(f"    {k:12s} : {v:5.1f}% {bar}")
    print(f"\n  ── BOMB STATS ──")
    print(f"    Bombs placed:     {stats['bombs_placed']} ({stats['bombs_placed']/stats['episodes']:.1f}/ep)")
    print(f"\n  ── MOVEMENT STATS ──")
    print(f"    Unique cells:     {stats['unique_cells']} / 256")
    print(f"    Total moves:      {stats['total_actions']}")
    print(f"    Most visited:     {stats['most_visited']}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Diagnose V2 GA-trained model")
    parser.add_argument("--model", type=str, default=None, help="Path to model_v2.pt")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best_policy.npz")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    if args.model:
        print(f"[*] Loading V2 model from: {args.model}")
        act_fn = load_model_from_pt_v2(args.model)
    elif args.checkpoint:
        print(f"[*] Loading V2 checkpoint from: {args.checkpoint}")
        act_fn, fitness = load_model_from_npz_v2(args.checkpoint)
        print(f"  Training fitness: {fitness:.1f}")
    else:
        print("[!] Specify --model or --checkpoint")
        return

    print(f"[*] Running {args.episodes} diagnostic episodes...")
    stats = run_diagnosis(act_fn, args.episodes)
    print_report(stats)


if __name__ == "__main__":
    main()
