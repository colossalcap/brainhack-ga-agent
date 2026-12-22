"""
diagnose_model.py — Inspect what a trained model actually DOES.

Runs the model through episodes and generates a diagnostic report:
  - Action distribution (is it spamming bombs? spinning? camping?)
  - Movement patterns (unique cells visited, backtracking)
  - Bomb efficiency (damage per bomb, wasted bombs)
  - Collection stats (tiles gathered)
  - Suggested penalty adjustments

Usage:
    # Diagnose the latest model.pt
    python diagnose_model.py --model model.pt --episodes 5

    # Diagnose a checkpoint
    python diagnose_model.py --checkpoint logs/ga_ae/best_policy.npz --episodes 10

    # Compare two models
    python diagnose_model.py --model model.pt --compare other_model.pt --episodes 5
"""

from __future__ import annotations

import argparse, json, sys, os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config
from til_environment.actions import Action

ACTION_NAMES = ["FORWARD", "BACKWARD", "LEFT", "RIGHT", "STAY", "PLACE_BOMB"]


def load_model_from_pt(path: str):
    """Load TorchScript model."""
    import torch
    model = torch.jit.load(path, map_location="cpu")
    model.eval()

    import numpy as np
    zframe = np.zeros((7, 5, 25), dtype=np.float32)
    prev_vcs = [zframe.copy() for _ in range(1)]  # frame_stack-1 = 1

    def act(obs):
        from train_ga import flatten_observation
        nonlocal prev_vcs
        # Reset on new round
        if obs.get("step", 0) == 0:
            prev_vcs = [zframe.copy() for _ in range(1)]
        vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
        flat = flatten_observation(obs, compact=True, prev_vcs=prev_vcs)
        # Update frame buffer
        prev_vcs.append(np.asarray(vc, dtype=np.float32))
        if len(prev_vcs) > 1:  # frame_stack-1 = 1
            prev_vcs.pop(0)
        t = torch.from_numpy(flat).unsqueeze(0).float()
        with torch.no_grad():
            q = model(t).squeeze(0).numpy()
        am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
        return int(np.argmax(np.where(am > 0.5, q, -np.inf)))
    return act


def load_model_from_npz(path: str):
    """Load from best_policy.npz."""
    from train_ga import MLPPolicy, flatten_observation
    ckpt = np.load(path, allow_pickle=True)
    policy = MLPPolicy(int(ckpt["input_dim"]), hidden_sizes=list(ckpt["hidden_sizes"]))
    policy.theta = ckpt["theta"]
    fitness = float(ckpt["fitness"])

    import numpy as np
    zframe = np.zeros((7, 5, 25), dtype=np.float32)
    prev_vcs = [zframe.copy() for _ in range(1)]  # frame_stack-1 = 1

    def act(obs):
        nonlocal prev_vcs
        if obs.get("step", 0) == 0:
            prev_vcs = [zframe.copy() for _ in range(1)]
        vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
        flat = flatten_observation(obs, compact=True, prev_vcs=prev_vcs)
        prev_vcs.append(np.asarray(vc, dtype=np.float32))
        if len(prev_vcs) > 1:
            prev_vcs.pop(0)
        am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
        return policy.act(flat, am)

    return act, fitness


def run_diagnosis(act_fn, num_episodes: int = 5, novice: bool = True) -> dict:
    """Run episodes and collect detailed diagnostics."""

    cfg = default_config()
    cfg.env.novice = novice
    cfg.env.render_mode = None

    # Aggregators
    action_counts = Counter()
    bombs_placed = 0
    bombs_hit_enemy = 0
    bombs_hit_base = 0
    bombs_hit_wall = 0
    bombs_hit_nothing = 0
    stay_count = 0
    spin_streaks = []  # consecutive turns without movement
    visited_cells = Counter()
    tiles_collected = defaultdict(int)
    episodes_rewards = []
    episodes_damage_dealt = []
    step_counts = []
    unique_cells_per_ep = []
    consecutive_stay = 0
    max_consecutive_stay = 0
    consecutive_turns = 0
    max_consecutive_turns = 0

    for ep in range(num_episodes):
        env = Bomberman(cfg)
        env.reset(seed=ep * 137 + 42)

        ep_reward = 0.0
        ep_damage = 0.0
        ep_actions = Counter()
        ep_bombs = 0
        ep_damage_events = 0
        ep_cells = set()
        prev_health = 60.0
        prev_enemy_health = {}
        bomb_positions = set()
        step_count = 0
        consecutive_turns_ep = 0
        max_consecutive_turns_ep = 0

        for agent in env.agent_iter():
            obs, reward, term, trunc, info = env.last()

            if agent == "agent_0":
                ep_reward += float(reward) if reward else 0.0
                step_count += 1

                # Track damage dealt (health changes of visible enemies)
                vc = np.asarray(obs.get("agent_viewcone", np.zeros((7, 5, 25))), dtype=np.float32)
                for vy in range(7):
                    for vx in range(5):
                        if vc[vy, vx, 10] > 0.5 and vc[vy, vx, 22] > 0:
                            enemy_hp = float(vc[vy, vx, 22])
                            key = (vy, vx)
                            if key in prev_enemy_health:
                                hp_drop = prev_enemy_health[key] - enemy_hp
                                if hp_drop > 0:
                                    ep_damage_events += 1
                                    ep_damage += hp_drop
                            prev_enemy_health[key] = enemy_hp

                # Track actions
                if term or trunc:
                    env.step(None)
                    act = None
                else:
                    act = act_fn(obs)
                    env.step(act)
                    action_counts[act] += 1
                    ep_actions[act] += 1

                    # Classify action patterns
                    if act == 4:  # STAY
                        stay_count += 1
                        consecutive_stay += 1
                        max_consecutive_stay = max(max_consecutive_stay, consecutive_stay)
                        consecutive_turns_ep = 0
                    elif act in (2, 3):  # LEFT/RIGHT
                        consecutive_turns += 1
                        max_consecutive_turns = max(max_consecutive_turns, consecutive_turns)
                        consecutive_turns_ep += 1
                        max_consecutive_turns_ep = max(max_consecutive_turns_ep, consecutive_turns_ep)
                        consecutive_stay = 0
                    else:  # FORWARD/BACKWARD/BOMB
                        consecutive_turns = 0
                        consecutive_stay = 0
                        consecutive_turns_ep = 0

                    # Track bombs
                    if act == 5:  # PLACE_BOMB
                        bombs_placed += 1
                        ep_bombs += 1
                        loc = obs.get("location", [0, 0])
                        bomb_positions.add((int(loc[0]), int(loc[1])))

                    # Track visited cells
                    loc = obs.get("location", [0, 0])
                    key = (int(loc[0]), int(loc[1]))
                    visited_cells[key] += 1
                    ep_cells.add(key)
            else:
                if term or trunc:
                    env.step(None)
                else:
                    env.step(env.action_space(agent).sample())

            # Track tile collections via reward spikes
            if agent == "agent_0" and reward and reward > 0:
                if reward == 5.0:
                    tiles_collected["mission"] += 1
                elif reward == 2.0:
                    tiles_collected["resource"] += 1
                elif reward == 1.0:
                    tiles_collected["recon"] += 1

        env.close()

        episodes_rewards.append(ep_reward)
        episodes_damage_dealt.append(ep_damage)
        step_counts.append(step_count)
        unique_cells_per_ep.append(len(ep_cells))
        spin_streaks.append(max_consecutive_turns_ep)

    return {
        "num_episodes": num_episodes,
        "avg_reward": np.mean(episodes_rewards),
        "min_reward": np.min(episodes_rewards),
        "max_reward": np.max(episodes_rewards),
        "avg_steps": np.mean(step_counts),
        "avg_unique_cells": np.mean(unique_cells_per_ep),
        "action_distribution": {ACTION_NAMES[i]: action_counts.get(i, 0) for i in range(6)},
        "action_percentages": {
            ACTION_NAMES[i]: action_counts.get(i, 0) / max(sum(action_counts.values()), 1) * 100
            for i in range(6)
        },
        "bombs_placed": bombs_placed,
        "bombs_per_episode": bombs_placed / num_episodes,
        "stay_count": stay_count,
        "stays_per_episode": stay_count / num_episodes,
        "max_consecutive_stay": max_consecutive_stay,
        "max_consecutive_turns": max_consecutive_turns,
        "spin_streaks_avg": np.mean(spin_streaks) if spin_streaks else 0,
        "spin_streaks_max": max(spin_streaks) if spin_streaks else 0,
        "unique_cells_visited": len(visited_cells),
        "total_cells_visited": sum(visited_cells.values()),
        "most_visited": visited_cells.most_common(5),
        "tiles_collected": dict(tiles_collected),
        "episode_rewards": episodes_rewards,
        "episode_damage": episodes_damage_dealt,
    }


def print_report(stats: dict, title: str = "Model"):
    """Print a formatted diagnostic report."""
    print(f"\n{'='*60}")
    print(f"  DIAGNOSTIC REPORT: {title}")
    print(f"{'='*60}")
    print(f"  Episodes:          {stats['num_episodes']}")
    print(f"  Avg reward:        {stats['avg_reward']:8.1f}  (min={stats['min_reward']:.0f}, max={stats['max_reward']:.0f})")
    print(f"  Avg steps/ep:      {stats['avg_steps']:8.0f}")
    print(f"  Avg unique cells:  {stats['avg_unique_cells']:8.0f} / 256")
    print()

    # Action distribution
    print(f"  ── ACTION DISTRIBUTION ──")
    total = sum(stats["action_distribution"].values())
    for name in ACTION_NAMES:
        count = stats["action_distribution"].get(name, 0)
        pct = count / max(total, 1) * 100
        bar = "█" * int(pct / 2)
        print(f"    {name:<13s}: {count:5d} ({pct:5.1f}%) {bar}")
    print()

    # Behavioral flags
    print(f"  ── BEHAVIORAL ANALYSIS ──")
    flags = []

    action_pct = stats["action_percentages"]
    if action_pct.get("PLACE_BOMB", 0) > 25:
        flags.append(("BOMB SPAMMER", f"{action_pct['PLACE_BOMB']:.0f}% bombs — increase --bomb-penalty"))
    if action_pct.get("STAY", 0) > 20:
        flags.append(("CAMPER", f"{action_pct['STAY']:.0f}% stays — increase --stay-penalty"))
    if stats["max_consecutive_turns"] > 10:
        flags.append(("SPINNER", f"Max {stats['max_consecutive_turns']} consecutive turns — increase --spin-penalty"))
    if stats["avg_unique_cells"] < 30:
        flags.append(("WALL-HUGGER", f"Only {stats['avg_unique_cells']:.0f} unique cells — add --explore-bonus"))
    if stats["bombs_per_episode"] > 15 and action_pct.get("PLACE_BOMB", 0) < 25:
        flags.append(("BOMB-HAPPY", f"{stats['bombs_per_episode']:.0f} bombs/ep but moderate % — check efficiency"))
    if stats["avg_reward"] < 100:
        flags.append(("LOW SCORER", "Very low reward — model may be broken"))

    if not flags:
        print("    ✅ No degenerate behaviors detected")
    else:
        for flag_name, detail in flags:
            print(f"    ⚠️  {flag_name}: {detail}")
    print()

    # Bomb stats
    print(f"  ── BOMB STATS ──")
    print(f"    Bombs placed:     {stats['bombs_placed']} ({stats['bombs_per_episode']:.1f}/ep)")
    print()

    # Movement stats
    print(f"  ── MOVEMENT STATS ──")
    print(f"    Unique cells:     {stats['unique_cells_visited']} / 256")
    print(f"    Total moves:      {stats['total_cells_visited']}")
    print(f"    Max stay streak:  {stats['max_consecutive_stay']}")
    print(f"    Max turn streak:  {stats['max_consecutive_turns']}")
    print(f"    Avg spin streak:  {stats['spin_streaks_avg']:.1f}")
    if stats["most_visited"]:
        print(f"    Most visited:     {stats['most_visited'][:3]}")
    print()

    # Collection stats
    print(f"  ── COLLECTION STATS ──")
    tile_str = ", ".join(f"{k}={v}" for k, v in stats["tiles_collected"].items())
    print(f"    Tiles:            {tile_str if tile_str else 'none'}")
    print(f"    Avg damage/ep:    {np.mean(stats['episode_damage']):.1f}")

    # Recommendations
    print(f"\n  ── SUGGESTED TRAINING ADJUSTMENTS ──")
    recs = []
    if action_pct.get("PLACE_BOMB", 0) > 25:
        recs.append(f"--bomb-penalty {max(2.0, action_pct['PLACE_BOMB'] / 10):.1f}")
    if action_pct.get("STAY", 0) > 20:
        recs.append(f"--stay-penalty {max(0.5, action_pct['STAY'] / 20):.1f}")
    if stats["max_consecutive_turns"] > 10:
        recs.append(f"--spin-penalty {max(1.0, stats['max_consecutive_turns'] / 10):.1f}")
    if stats["avg_unique_cells"] < 40:
        recs.append(f"--explore-bonus {max(0.1, 5.0 / max(stats['avg_unique_cells'], 1)):.2f}")
    if stats["bombs_per_episode"] < 1 and stats["avg_reward"] > 200:
        recs.append("Consider: model plays safe, maybe add --kill-bonus to encourage aggression")
    if not recs:
        print("    No adjustments needed — model looks healthy!")
    else:
        for r in recs:
            print(f"    {r}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Diagnose trained AE model behavior")
    parser.add_argument("--model", type=str, default="model.pt",
                        help="Path to model.pt (TorchScript)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to best_policy.npz (NumPy checkpoint)")
    parser.add_argument("--compare", type=str, default=None,
                        help="Path to second model.pt for comparison")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to run (default: 5)")
    parser.add_argument("--novice", action="store_true", default=True,
                        help="Use novice map")
    args = parser.parse_args()

    # Load primary model
    if args.checkpoint:
        print(f"[*] Loading from checkpoint: {args.checkpoint}")
        act_fn, fitness = load_model_from_npz(args.checkpoint)
        print(f"    Training fitness: {fitness:.1f}")
    elif os.path.exists(args.model):
        print(f"[*] Loading from: {args.model}")
        act_fn = load_model_from_pt(args.model)
    else:
        print(f"[!] No model found at {args.model} and no --checkpoint specified")
        sys.exit(1)

    # Diagnose
    print(f"[*] Running {args.episodes} diagnostic episodes...")
    stats = run_diagnosis(act_fn, args.episodes, args.novice)
    print_report(stats, title="PRIMARY MODEL")

    # Compare with another model
    if args.compare and os.path.exists(args.compare):
        print(f"[*] Comparing with: {args.compare}")
        act_fn2 = load_model_from_pt(args.compare)
        stats2 = run_diagnosis(act_fn2, args.episodes, args.novice)
        print_report(stats2, title="COMPARISON MODEL")

        # Side-by-side
        print(f"\n  ── SIDE-BY-SIDE ──")
        print(f"  {'Metric':<25s} {'Primary':>10s} {'Compare':>10s}")
        print(f"  {'-'*45}")
        for key in ["avg_reward", "avg_unique_cells", "bombs_per_episode",
                     "stays_per_episode", "max_consecutive_turns"]:
            v1 = stats.get(key, 0)
            v2 = stats2.get(key, 0)
            better = "←" if v1 > v2 else ("→" if v2 > v1 else " ")
            print(f"  {key:<25s} {v1:10.1f} {v2:10.1f} {better}")

    # Save report
    with open("diagnostic_report.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)
    print("[✓] Report saved to diagnostic_report.json")


if __name__ == "__main__":
    main()
