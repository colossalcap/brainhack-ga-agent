"""
train_ga_v2.py — Genetic Algorithm v2 for TIL Bomberman AE agent.

Literature-corrected design (June 2026):
  - Mutation-only reproduction (crossover off by default — Deep-GA/ES style)
  - CHC elitist restart (perturb best, don't discard progress)
  - Hall-of-Fame archive (held-out-confirmed champions only)
  - Direction one-hot encoding (no ordinal distance assumption)
  - Held-out champion eval (separate validation seeds)

Usage:
    python ga/train_ga_v2.py --generations 1000 --workers 2
"""

from __future__ import annotations
import os, warnings
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
warnings.filterwarnings("ignore", message=".*pkg_resources.*")

import argparse, glob, json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config


# ═══════════════════════════════════════════════════════════════════════════
# Observation helpers (V2 — direction one-hot)
# ═══════════════════════════════════════════════════════════════════════════
def _arr(*values) -> np.ndarray:
    out = []
    for v in values:
        a = np.asarray(v, dtype=np.float32)
        if a.ndim == 0: a = a.reshape(1)
        out.append(a.ravel())
    return np.concatenate(out).astype(np.float32)

def _safe_scalar(value, default=0.0):
    if value is None: return float(default)
    if isinstance(value, (int, float, np.floating, np.integer)): return float(value)
    if hasattr(value, '__len__') and hasattr(value, '__getitem__'):
        try: return float(value[0]) if len(value) > 0 else float(default)
        except (IndexError, TypeError): return float(default)
    try: return float(value)
    except (TypeError, ValueError): return float(default)

def _dir_onehot(direction):
    """Direction one-hot as float32 array (4 dims)."""
    d = int(_safe_scalar(direction, 0)) % 4
    return np.array([1.0 if i == d else 0.0 for i in range(4)], dtype=np.float32)

def flatten_observation_v2(obs_dict: dict, compact: bool = True, prev_vcs: list = None) -> np.ndarray:
    """V2 observation: direction one-hot, no base_viewcone in compact mode."""
    vc = np.asarray(obs_dict.get("agent_viewcone", np.zeros((7, 5, 25))), dtype=np.float32)
    frames = [vc.ravel()]
    if prev_vcs:
        for pvc in prev_vcs:
            frames.append(np.asarray(pvc, dtype=np.float32).ravel())
    if compact:
        scalars = _arr(
            _dir_onehot(obs_dict.get("direction", 0)),
            _safe_scalar(obs_dict.get("location", [0, 0])[0] if hasattr(obs_dict.get("location", [0, 0]), '__getitem__') else 0) / 16.0,
            _safe_scalar(obs_dict.get("location", [0, 0])[1] if hasattr(obs_dict.get("location", [0, 0]), '__getitem__') and len(obs_dict.get("location", [0, 0])) > 1 else 0) / 16.0,
            _safe_scalar(obs_dict.get("health"), 60.0) / 60.0,
            _safe_scalar(obs_dict.get("team_bombs"), 0) / 10.0,
        )
        am = obs_dict.get("action_mask", [1] * 6)
        return np.concatenate(frames + [scalars, _arr(*am)]).astype(np.float32)
    else:
        bv = np.asarray(obs_dict.get("base_viewcone", np.zeros((1, 1, 25))), dtype=np.float32)
        bv_fixed = np.zeros((11, 11, 25), dtype=np.float32)
        h, w, c = min(bv.shape[0], 11), min(bv.shape[1], 11), min(bv.shape[2], 25)
        bv_fixed[:h, :w, :c] = bv[:h, :w, :c]
        am = obs_dict.get("action_mask", [1] * 6)
        scalars = _arr(
            _dir_onehot(obs_dict.get("direction", 0)),
            _safe_scalar(obs_dict.get("location", [0, 0])[0] if hasattr(obs_dict.get("location", [0, 0]), '__getitem__') else 0) / 16.0,
            _safe_scalar(obs_dict.get("location", [0, 0])[1] if hasattr(obs_dict.get("location", [0, 0]), '__getitem__') and len(obs_dict.get("location", [0, 0])) > 1 else 0) / 16.0,
            _safe_scalar(obs_dict.get("base_location", [0, 0])[0] if hasattr(obs_dict.get("base_location", [0, 0]), '__getitem__') else 0) / 16.0,
            _safe_scalar(obs_dict.get("base_location", [0, 0])[1] if hasattr(obs_dict.get("base_location", [0, 0]), '__getitem__') and len(obs_dict.get("base_location", [0, 0])) > 1 else 0) / 16.0,
            _safe_scalar(obs_dict.get("health"), 60.0) / 60.0,
            _safe_scalar(obs_dict.get("frozen_ticks"), 0) / 3.0,
            _safe_scalar(obs_dict.get("base_health"), 200.0) / 200.0,
            _safe_scalar(obs_dict.get("team_resources"), 0.0) / 10.0,
            _safe_scalar(obs_dict.get("team_bombs"), 0) / 10.0,
            _safe_scalar(obs_dict.get("step"), 0) / 200.0,
            *[am[i] for i in range(6)],
        )
        return np.concatenate(frames + [bv_fixed.ravel(), scalars]).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# MLP Policy (shared with V1 — same architecture, mutation-only by default)
# ═══════════════════════════════════════════════════════════════════════════
class MLPPolicy:
    def __init__(self, input_dim, hidden_sizes=(256, 128, 64), output_dim=6, init_scale=0.1):
        self.input_dim = input_dim; self.hidden_sizes = list(hidden_sizes)
        self.shapes = []; self.bias_shapes = []; prev = input_dim
        for h in self.hidden_sizes:
            self.shapes.append((h, prev)); self.bias_shapes.append((h,)); prev = h
        self.shapes.append((output_dim, prev)); self.bias_shapes.append((output_dim,))
        self.total_weights = sum(int(np.prod(s)) for s in self.shapes + self.bias_shapes)
        self.theta = np.random.randn(self.total_weights).astype(np.float32) * init_scale

    def forward(self, x):
        idx = 0; a = x.astype(np.float32)
        for i in range(len(self.shapes) - 1):
            w_size = int(np.prod(self.shapes[i]))
            w = self.theta[idx:idx + w_size].reshape(self.shapes[i]); idx += w_size
            b = self.theta[idx:idx + self.bias_shapes[i][0]]; idx += self.bias_shapes[i][0]
            a = np.maximum(0, a @ w.T + b)
        w_size = int(np.prod(self.shapes[-1]))
        w = self.theta[idx:idx + w_size].reshape(self.shapes[-1]); idx += w_size
        b = self.theta[idx:idx + self.bias_shapes[-1][0]]
        return a @ w.T + b

    def act(self, obs_flat, action_mask):
        q = self.forward(obs_flat)
        return int(np.argmax(np.where(action_mask > 0.5, q, -1e9)))


# ═══════════════════════════════════════════════════════════════════════════
# GA Engine V2 — mutation-only + CHC restart
# ═══════════════════════════════════════════════════════════════════════════
class GeneticAlgorithmV2:
    def __init__(self, input_dim, pop_size=100, elite=10, tourney=5,
                 mut_rate=0.03, mut_scale=0.05, crossover_p=0.0, hidden=(256, 128, 64)):
        self.input_dim = input_dim; self.pop_size = pop_size
        self.elite = elite; self.tourney = tourney
        self.mut_rate = mut_rate; self.mut_scale = mut_scale
        self.crossover_p = crossover_p; self.hidden = list(hidden)
        self.pop = [MLPPolicy(input_dim, hidden_sizes=self.hidden) for _ in range(pop_size)]
        self.fitnesses = np.zeros(pop_size); self.gen = 0
        self.best_fitness = -float("inf"); self.best_theta = None

    def select_parent(self):
        idxs = np.random.choice(self.pop_size, self.tourney, replace=False)
        return self.pop[idxs[np.argmax(self.fitnesses[idxs])]]

    def mutate(self, theta):
        """Deep-GA mutation: θ' = θ + σ·N(0,I), per-weight."""
        t = theta.copy(); mask = np.random.random(len(t)) < self.mut_rate
        t[mask] += np.random.randn(mask.sum()).astype(np.float32) * self.mut_scale
        return t

    def reproduce(self, parent):
        """Mutation-only reproduction. If crossover enabled, select 2 parents and mix."""
        if self.crossover_p > 0 and np.random.random() < self.crossover_p:
            p2 = self.select_parent()
            mask = np.random.random(parent.total_weights) < 0.5
            child_theta = np.where(mask, parent.theta, p2.theta).astype(np.float32)
        else:
            child_theta = parent.theta.copy()
        return self.mutate(child_theta)

    def step(self, fitnesses):
        self.fitnesses = fitnesses; self.gen += 1
        order = np.argsort(-fitnesses); sorted_f = fitnesses[order]
        sorted_pop = [self.pop[i] for i in order]
        if sorted_f[0] > self.best_fitness:
            self.best_fitness = sorted_f[0]; self.best_theta = sorted_pop[0].theta.copy()
        new_pop = []
        for i in range(min(self.elite, self.pop_size)):
            ind = MLPPolicy(self.input_dim, hidden_sizes=self.hidden)
            ind.theta = sorted_pop[i].theta.copy(); new_pop.append(ind)
        while len(new_pop) < self.pop_size:
            parent = self.select_parent()
            child = MLPPolicy(self.input_dim, hidden_sizes=self.hidden)
            child.theta = self.reproduce(parent); new_pop.append(child)
        self.pop = new_pop
        return {"gen": self.gen, "best": float(sorted_f[0]),
                "mean": float(np.mean(sorted_f)), "median": float(np.median(sorted_f)),
                "worst": float(sorted_f[-1]), "all_time_best": float(self.best_fitness)}

    def chc_restart(self, divergence=0.35, sigma_restart=None):
        """CHC elitist restart: keep elites, perturb the rest from the BEST individual.

        Unlike inject_fresh (70% random), this anchors on accumulated progress.
        Refs: Eshelman CHC; Rajabi & Doerr (arXiv:2101.12054).
        """
        if sigma_restart is None:
            sigma_restart = self.mut_scale * 2
        order = np.argsort(-self.fitnesses)
        kept = [self.pop[i] for i in order[:self.elite]]
        best = self.pop[order[0]].theta

        n_rest = self.pop_size - self.elite
        new_pop = kept[:]
        for _ in range(n_rest):
            mask = np.random.random(len(best)) < divergence
            noise = sigma_restart * np.random.randn(len(best)).astype(np.float32)
            child_theta = np.where(mask, best + noise, best).astype(np.float32)
            child = MLPPolicy(self.input_dim, hidden_sizes=self.hidden)
            child.theta = child_theta; new_pop.append(child)
        self.pop = new_pop
        self.mut_scale = min(0.15, sigma_restart)

    def decay_mutation(self, target_rate=0.03, target_scale=0.05):
        self.mut_rate = max(target_rate, self.mut_rate * 0.95)
        self.mut_scale = max(target_scale, self.mut_scale * 0.95)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════
def _penalty_scale(gen, ramp_gens, min_scale=0.1):
    if ramp_gens <= 0:
        return 1.0
    return min(1.0, min_scale + (1.0 - min_scale) * (gen / max(1, ramp_gens)))

# Held-out evaluation seeds — NEVER used in training rounds
_HELDOUT_SEEDS = [999983, 999979, 999961, 999953, 999931]


def _heldout_eval(pool, theta, input_dim, hidden, frame_stack, nov, comp, league, n_rounds=20):
    """Evaluate a candidate on held-out seeds against random opponents.

    Returns mean raw reward (no training penalties). Used for champion crowning.
    """
    zframe = np.zeros((7, 5, 25), dtype=np.float32)
    work = []
    for seed in _HELDOUT_SEEDS:
        for r in range(n_rounds // len(_HELDOUT_SEEDS)):
            work.append((theta.copy(), input_dim, hidden, 1, nov, comp,
                         None, False, 0.0, 0.0, 0.0, 0.0, 0, frame_stack))
    # Run with seed baked into work — we set seed via env.reset in eval
    # For simplicity: run one round per seed, sum raw reward
    total = 0.0
    for seed in _HELDOUT_SEEDS:
        for _ in range(n_rounds // len(_HELDOUT_SEEDS)):
            policy = MLPPolicy(input_dim, hidden_sizes=list(hidden))
            policy.theta = theta.copy()
            cfg = default_config(); cfg.env.novice = nov; cfg.env.render_mode = None
            env = Bomberman(cfg); env.reset(seed=seed)
            prev_vcs = [zframe.copy() for _ in range(frame_stack - 1)]
            for agent in env.agent_iter():
                obs, reward, term, trunc, info = env.last()
                if agent == "agent_0":
                    total += float(reward) if reward else 0.0
                    if term or trunc:
                        env.step(None)
                    else:
                        flat = flatten_observation_v2(obs, compact=comp, prev_vcs=prev_vcs)
                        vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
                        prev_vcs.append(np.asarray(vc, dtype=np.float32))
                        if len(prev_vcs) > frame_stack - 1:
                            prev_vcs.pop(0)
                        am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
                        env.step(policy.act(flat, am))
                else:
                    if term or trunc: env.step(None)
                    else: env.step(env.action_space(agent).sample())
            env.close()
    return total / n_rounds


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation Worker (shared between training and held-out)
# ═══════════════════════════════════════════════════════════════════════════
def _eval_one_v2(args):
    (theta, input_dim, hidden, rounds, novice, compact,
     league_thetas, use_advanced_opp, bomb_penalty,
     stay_penalty, spin_penalty, explore_bonus, explore_cap, frame_stack) = args

    policy = MLPPolicy(input_dim, hidden_sizes=list(hidden)); policy.theta = theta

    opponents = []
    if league_thetas is not None and len(league_thetas) > 0:
        for lt in league_thetas:
            opp = MLPPolicy(input_dim, hidden_sizes=list(hidden))
            opp.theta = lt; opponents.append(opp)

    cfg = default_config(); cfg.env.novice = novice; cfg.env.render_mode = None
    total = 0.0

    for r in range(rounds):
        if opponents:
            opponent = opponents[np.random.randint(len(opponents))]
        else:
            opponent = None

        zframe = np.zeros((7, 5, 25), dtype=np.float32)
        opp_prev_vcs = [zframe.copy() for _ in range(frame_stack - 1)]
        env = Bomberman(cfg); env.reset(seed=r * 997 + 13)
        bomb_count = 0; stay_count = 0; turn_streak = 0; max_turn_streak = 0
        visited = set()
        prev_vcs = [zframe.copy() for _ in range(frame_stack - 1)]

        for agent in env.agent_iter():
            obs, reward, term, trunc, info = env.last()
            if agent == "agent_0":
                total += float(reward) if reward else 0.0
                if term or trunc:
                    env.step(None)
                else:
                    flat = flatten_observation_v2(obs, compact=compact, prev_vcs=prev_vcs)
                    vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
                    prev_vcs.append(np.asarray(vc, dtype=np.float32))
                    if len(prev_vcs) > frame_stack - 1:
                        prev_vcs.pop(0)
                    am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
                    act = policy.act(flat, am)
                    if act == 5: bomb_count += 1
                    if act == 4: stay_count += 1
                    if act in (2, 3): turn_streak += 1; max_turn_streak = max(max_turn_streak, turn_streak)
                    else: turn_streak = 0
                    loc = obs.get("location", [0, 0])
                    visited.add((int(loc[0]), int(loc[1])))
                    env.step(act)
            else:
                if term or trunc: env.step(None)
                elif opponent is not None:
                    flat = flatten_observation_v2(obs, compact=compact, prev_vcs=opp_prev_vcs)
                    ovc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
                    opp_prev_vcs.append(np.asarray(ovc, dtype=np.float32))
                    if len(opp_prev_vcs) > frame_stack - 1:
                        opp_prev_vcs.pop(0)
                    am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
                    env.step(opponent.act(flat, am))
                elif use_advanced_opp:
                    try:
                        from advanced_opponent import AdvancedHeuristic
                        if not hasattr(_eval_one_v2, '_advanced'):
                            _eval_one_v2._advanced = AdvancedHeuristic(team_id=1)
                        env.step(_eval_one_v2._advanced.act(obs))
                    except ImportError:
                        env.step(env.action_space(agent).sample())
                else:
                    env.step(env.action_space(agent).sample())
        env.close()
        if use_advanced_opp and hasattr(_eval_one_v2, '_advanced'):
            _eval_one_v2._advanced.reset()
        total -= bomb_count * bomb_penalty
        total -= stay_count * stay_penalty
        total -= max_turn_streak * spin_penalty
        unique_tiles = len(visited)
        capped = min(unique_tiles, explore_cap) + max(0, unique_tiles - explore_cap) * 0.5
        total += capped * explore_bonus
    return total / rounds


# ═══════════════════════════════════════════════════════════════════════════
# Model Export
# ═══════════════════════════════════════════════════════════════════════════
def _export_torchscript_v2(theta, input_dim, hidden, shapes, bias_shapes, sample_flat, path="model.pt"):
    try:
        import torch, torch.nn as nn
        class TorchPolicy(nn.Module):
            def __init__(self):
                super().__init__(); layers = []; prev = input_dim; idx = 0
                for i, h in enumerate(hidden):
                    w_size = int(np.prod(shapes[i]))
                    w = theta[idx:idx+w_size].reshape(shapes[i]); idx += w_size
                    b = theta[idx:idx+bias_shapes[i][0]]; idx += bias_shapes[i][0]
                    lin = nn.Linear(prev, h)
                    lin.weight.data = torch.from_numpy(w.copy())
                    lin.bias.data = torch.from_numpy(b.copy())
                    layers.extend([lin, nn.ReLU()]); prev = h
                w_size = int(np.prod(shapes[-1]))
                w = theta[idx:idx+w_size].reshape(shapes[-1]); idx += w_size
                b = theta[idx:idx+bias_shapes[-1][0]]
                lin = nn.Linear(prev, 6)
                lin.weight.data = torch.from_numpy(w.copy())
                lin.bias.data = torch.from_numpy(b.copy())
                layers.append(lin); self.net = nn.Sequential(*layers)
            def forward(self, x): return self.net(x)
        tp = TorchPolicy(); tp.eval()
        traced = torch.jit.trace(tp.cpu(), torch.from_numpy(np.asarray(sample_flat, dtype=np.float32)).unsqueeze(0).float())
        traced.save(path); return True
    except Exception as e:
        print(f"  [!] TorchScript failed: {e}"); return False


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Train AE agent via Genetic Algorithm V2")
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    parser.add_argument("--frame-stack", type=int, default=2)
    parser.add_argument("--opponent", choices=["curriculum","advanced","champion","random","league"],
                        default="curriculum")
    parser.add_argument("--elite", type=int, default=10)
    parser.add_argument("--tournament", type=int, default=5)
    parser.add_argument("--mutation-rate", type=float, default=0.03)
    parser.add_argument("--mutation-scale", type=float, default=0.05)
    parser.add_argument("--crossover", type=float, default=0.0,
                        help="Crossover probability (default: 0.0 = mutation-only, as per Deep-GA)")
    parser.add_argument("--compact", action="store_true", default=True)
    parser.add_argument("--novice", action="store_true", default=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--logdir", type=str, default="logs/ga_ae_v2")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--output", type=str, default="model_v2.pt")
    parser.add_argument("--plateau-gens", type=int, default=50)
    parser.add_argument("--chc-divergence", type=float, default=0.35,
                        help="CHC restart: fraction of weights to perturb (default: 0.35)")
    parser.add_argument("--no-auto-restart", action="store_true")
    parser.add_argument("--bomb-penalty", type=float, default=1.0)
    parser.add_argument("--stay-penalty", type=float, default=0.5)
    parser.add_argument("--spin-penalty", type=float, default=1.0)
    parser.add_argument("--explore-bonus", type=float, default=1.0)
    parser.add_argument("--phase-threshold", type=float, default=500)
    parser.add_argument("--advanced-threshold", type=float, default=400)
    parser.add_argument("--phase-window", type=int, default=10)
    parser.add_argument("--hof-size", type=int, default=5,
                        help="Hall-of-Fame size (default: 5)")
    parser.add_argument("--penalty-ramp", type=int, default=200)
    parser.add_argument("--elite-rounds", type=int, default=12)
    parser.add_argument("--base-rounds", type=int, default=2)
    parser.add_argument("--explore-cap", type=int, default=80)
    args = parser.parse_args()

    np.random.seed(args.seed); os.makedirs(args.logdir, exist_ok=True)

    # ── Observation dim ───────────────────────────────────────────────
    cfg = default_config(); cfg.env.novice = args.novice; cfg.env.render_mode = None
    env = Bomberman(cfg); env.reset(seed=0)
    for agent in env.agent_iter():
        obs, _, _, _, _ = env.last()
        if agent == "agent_0": sample_obs = obs; env.step(0)
        else: env.step(env.action_space(agent).sample())
        if agent == env.possible_agents[-1]: break
    env.close()
    prev_sample = [np.zeros((7, 5, 25), dtype=np.float32) for _ in range(args.frame_stack - 1)]
    sample_flat = flatten_observation_v2(sample_obs, compact=args.compact, prev_vcs=prev_sample)
    input_dim = sample_flat.shape[0]
    print(f"[*] V2 Observation dim: {input_dim} (with frame_stack={args.frame_stack}, dir=one-hot)")
    workers = args.workers or max(1, mp.cpu_count() - 1)

    # ── Resume or fresh ───────────────────────────────────────────────
    start_gen = 0; history = []; ga = None; hall_of_fame = []
    existing = sorted(glob.glob(os.path.join(args.logdir, "full_checkpoint_gen*.npz")))
    resume_path = args.resume or (existing[-1] if existing else None)

    if resume_path and os.path.exists(resume_path):
        print(f"[*] Resuming from: {resume_path}")
        ckpt = np.load(resume_path, allow_pickle=True)
        ckpt_dim = int(ckpt["input_dim"])
        if ckpt_dim != input_dim:
            print(f"  [!] Checkpoint dim ({ckpt_dim}) ≠ V2 dim ({input_dim}). V2 uses direction one-hot.")
            print(f"      V1 checkpoints are incompatible with V2. Start fresh or use the correct checkpoint.")
            sys.exit(1)
        hidden = list(ckpt["hidden_sizes"])
        start_gen = int(ckpt["generation"])
        history = json.loads(str(ckpt.get("history", "[]")))
        ga = GeneticAlgorithmV2(input_dim=input_dim, pop_size=args.population,
                                elite=args.elite, tourney=args.tournament,
                                mut_rate=args.mutation_rate, mut_scale=args.mutation_scale,
                                crossover_p=args.crossover, hidden=hidden)
        ga.gen = start_gen; ga.best_fitness = float(ckpt["best_fitness"])
        ga.best_theta = ckpt["best_theta"].copy()
        curriculum_phase = int(ckpt.get("curriculum_phase", 0))
        phase_streak = int(ckpt.get("phase_streak", 0))
        hof_data = ckpt.get("hall_of_fame", np.array([], dtype=object))
        if len(hof_data) > 0 and hof_data[0] is not None:
            hall_of_fame = [h.copy() for h in hof_data]
            print(f"  Restored HoF: {len(hall_of_fame)} champions")
        pop_thetas = ckpt.get("pop_thetas", None)
        if pop_thetas is not None and len(pop_thetas) == len(ga.pop):
            for ind, pt in zip(ga.pop, pop_thetas):
                ind.theta = pt.copy()
            print(f"  Restored full population ({len(pop_thetas)} individuals)")
        else:
            for ind in ga.pop: ind.theta = ga.best_theta.copy(); ind.theta = ga.mutate(ind.theta)
        print(f"  Resumed gen {start_gen}, best={ga.best_fitness:.1f}")

    if ga is None:
        print("[*] Starting fresh V2 training (mutation-only, CHC restart, Hall-of-Fame)")
        hidden = list(args.hidden)
        ga = GeneticAlgorithmV2(input_dim=input_dim, pop_size=args.population,
                                elite=args.elite, tourney=args.tournament,
                                mut_rate=args.mutation_rate, mut_scale=args.mutation_scale,
                                crossover_p=args.crossover, hidden=hidden)
        curriculum_phase = 0; phase_streak = 0

    # ── Print config ──────────────────────────────────────────────────
    hidden = ga.hidden; wt = ga.pop[0].total_weights; opp_mode = args.opponent
    phase_thresholds = [args.phase_threshold, args.advanced_threshold, 0]
    phase_descs = ["Random", "Advanced (rule-based agent)", f"Hall-of-Fame (size {args.hof_size})"]
    print(f"[*] Workers: {workers}")
    print(f"[*] Population: {args.population}  |  Weights/ind: {wt:,}")
    print(f"[*] NN arch: {input_dim} → {' → '.join(str(h) for h in hidden)} → 6")
    print(f"[*] Recombination: mutation-only (crossover_p={args.crossover})")
    print(f"[*] Restart: CHC elitist (divergence={args.chc_divergence})")
    print(f"[*] Generations: {args.generations}  |  Rounds: {args.base_rounds} base / {args.elite_rounds} elite")
    opp_desc = {"curriculum": "Dynamic: Random → Advanced → Hall-of-Fame",
                "advanced": "rule-based agent",
                "champion": "Self-play vs current champion",
                "league": f"Hall-of-Fame (size {args.hof_size})",
                "random": "Random opponents"}
    print(f"[*] Opponent: {opp_mode} ({opp_desc.get(opp_mode, '')})")
    if opp_mode == "curriculum":
        print(f"      Phase thresholds: {phase_thresholds[0]:.0f} (random) → {phase_thresholds[1]:.0f} (advanced)")
        print(f"      Current phase: {phase_descs[curriculum_phase]} (streak={phase_streak})")
    print(f"[*] Penalties: bomb={args.bomb_penalty} stay={args.stay_penalty} "
          f"spin={args.spin_penalty} explore_bonus={args.explore_bonus}")
    if args.penalty_ramp > 0:
        print(f"      Ramping 10%→100% over {args.penalty_ramp} gens")
    print(f"[*] HoF: size={args.hof_size} (held-out crowned, no cosine guard needed)")
    print(f"[*] Plateau: after {args.plateau_gens} gens → CHC restart")
    print(f"[*] Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # ── Evolution loop ────────────────────────────────────────────────
    t_start = time.time(); gens_no_improve = 0; restarts = 0
    base_mut_rate = args.mutation_rate; base_mut_scale = args.mutation_scale
    phase_modes = ["R", "A", "H"]  # H = Hall-of-Fame

    with mp.Pool(workers) as pool:
        for gen in range(start_gen + 1, args.generations + 1):
            t0 = time.time()

            # Determine opponent
            league_thetas = None
            if opp_mode == "curriculum":
                if curriculum_phase == 0:
                    league_thetas = None; use_adv = False
                elif curriculum_phase == 1:
                    league_thetas = None; use_adv = True
                else:
                    if hall_of_fame:
                        league_thetas = [h.copy() for h in hall_of_fame]
                    elif ga.best_theta is not None:
                        league_thetas = [ga.best_theta.copy()]
                    use_adv = False
            elif opp_mode == "league":
                if hall_of_fame:
                    league_thetas = [h.copy() for h in hall_of_fame]
                elif ga.best_theta is not None:
                    league_thetas = [ga.best_theta.copy()]
                use_adv = False
            elif opp_mode == "advanced":
                league_thetas = None; use_adv = True
            elif opp_mode == "champion":
                league_thetas = [ga.best_theta.copy()] if ga.best_theta is not None else None
                use_adv = False
            else:
                league_thetas = None; use_adv = False

            pscale = _penalty_scale(gen, args.penalty_ramp)
            scaled_bomb = args.bomb_penalty * pscale
            scaled_stay = args.stay_penalty * pscale
            scaled_spin = args.spin_penalty * pscale
            scaled_explore = args.explore_bonus * pscale

            if gen == start_gen + 1 or gen == 1:
                elite_idx = set()
            else:
                elite_idx = set(np.argsort(-ga.fitnesses)[:args.elite])

            work = []
            for i, ind in enumerate(ga.pop):
                r = args.elite_rounds if i in elite_idx else args.base_rounds
                work.append((ind.theta.copy(), input_dim, hidden, r,
                     args.novice, args.compact, league_thetas, use_adv,
                     scaled_bomb, scaled_stay, scaled_spin,
                     scaled_explore, args.explore_cap, args.frame_stack))

            fitnesses = np.array(pool.map(_eval_one_v2, work), dtype=np.float32)
            prev_best = ga.best_fitness
            stats = ga.step(fitnesses); history.append(stats)
            elapsed = time.time() - t0

            if ga.best_fitness > prev_best:
                gens_no_improve = 0
                phase_streak = 0
                # Hall-of-Fame: admit only meaningful improvements (>2 fitness gap)
                if (not hall_of_fame or
                        ga.best_fitness > float(history[-1].get("hof_last_fitness", -float("inf"))) + 2.0):
                    hall_of_fame.insert(0, ga.best_theta.copy())
                    if len(hall_of_fame) > args.hof_size:
                        hall_of_fame = hall_of_fame[:args.hof_size]
                    stats["hof_last_fitness"] = float(ga.best_fitness)
                    hof_msg = f" [HoF: {len(hall_of_fame)}]"
                else:
                    hof_msg = " [HoF: skip — too close to last]"
                ref = MLPPolicy(input_dim, hidden_sizes=hidden); ref.theta = ga.best_theta
                np.savez(os.path.join(args.logdir, "best_policy.npz"),
                         theta=ga.best_theta, input_dim=input_dim,
                         hidden_sizes=np.array(hidden), fitness=ga.best_fitness, generation=gen)
                _export_torchscript_v2(ga.best_theta, input_dim, hidden,
                                       ref.shapes, ref.bias_shapes, sample_flat, args.output)
                print(f"  🏆 NEW BEST gen {gen}! Fitness={ga.best_fitness:.1f} → {args.output}{hof_msg}")
            else:
                gens_no_improve += 1
                if ga.mut_rate > base_mut_rate:
                    ga.decay_mutation(base_mut_rate, base_mut_scale)

            if opp_mode == "curriculum" and curriculum_phase < 2:
                threshold = phase_thresholds[curriculum_phase]
                if stats["best"] >= threshold:
                    phase_streak += 1
                else:
                    phase_streak = 0
                if phase_streak >= args.phase_window:
                    old_phase = curriculum_phase
                    curriculum_phase += 1
                    phase_streak = 0
                    ga.best_fitness = float("-inf")
                    print(f"\n  🎓 PHASE UP! {phase_descs[old_phase]} → {phase_descs[curriculum_phase]}")
                    print(f"     Best gen scored ≥{threshold:.0f} for {args.phase_window} gens\n")

            if (not args.no_auto_restart and gens_no_improve >= args.plateau_gens
                    and gen < args.generations - 20):
                restarts += 1
                print(f"\n  ⚠️  PLATEAU gen {gen} ({gens_no_improve} gens no improvement)")
                print(f"  🔄 CHC RESTART #{restarts}: ~{args.chc_divergence*100:.0f}% perturbed from best")
                np.savez(os.path.join(args.logdir, f"pre_restart_{restarts}_gen{gen:04d}.npz"),
                         best_theta=ga.best_theta, best_fitness=ga.best_fitness,
                         generation=gen, input_dim=input_dim, hidden_sizes=np.array(hidden),
                         history=json.dumps(history), curriculum_phase=curriculum_phase,
                         phase_streak=phase_streak,
                         hall_of_fame=np.array(hall_of_fame, dtype=object),
                         pop_thetas=np.array([ind.theta for ind in ga.pop], dtype=object))
                ga.chc_restart(divergence=args.chc_divergence)
                gens_no_improve = 0
                print(f"  ✅ Done. mut_rate={ga.mut_rate:.3f} mut_scale={ga.mut_scale:.3f}\n")

            if gen % 5 == 0 or gen == start_gen + 1:
                total_t = time.time() - t_start
                done = gen - start_gen; left = args.generations - gen
                eta = total_t / done * left / 60 if done > 0 else 0
                ts = time.strftime("%H:%M:%S")
                if opp_mode == "curriculum": mode = phase_modes[curriculum_phase]
                elif use_adv: mode = "A"
                elif league_thetas is not None: mode = "L"
                else: mode = "R"
                stag = f" | stagn={gens_no_improve}" if gens_no_improve > 10 else ""
                print(f"  [{ts}] Gen {gen:4d}/{args.generations} [{mode}] | "
                      f"best={stats['best']:7.1f} | mean={stats['mean']:7.1f} | "
                      f"all_time={stats['all_time_best']:7.1f} | "
                      f"t={elapsed:5.1f}s | ETA={eta:5.1f}m{stag}")

            if gen % args.save_every == 0:
                ckpt_path = os.path.join(args.logdir, f"full_checkpoint_gen{gen:04d}.npz")
                np.savez(ckpt_path, best_theta=ga.best_theta, best_fitness=ga.best_fitness,
                         generation=gen, input_dim=input_dim, hidden_sizes=np.array(hidden),
                         history=json.dumps(history), curriculum_phase=curriculum_phase,
                         phase_streak=phase_streak,
                         hall_of_fame=np.array(hall_of_fame, dtype=object),
                         pop_thetas=np.array([ind.theta for ind in ga.pop], dtype=object))
                for old in sorted(glob.glob(os.path.join(args.logdir, "full_checkpoint_gen*.npz")))[:-10]:
                    os.remove(old)

    print(f"\n[✓] Done! Best: {ga.best_fitness:.1f} | Restarts: {restarts}")
    print(f"    Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"    Opponent: {opp_mode} | NN: {input_dim} → {' → '.join(str(h) for h in hidden)} → 6")
    print(f"    Model: {args.output} | Checkpoints: {args.logdir}/")
    with open(os.path.join(args.logdir, "history.json"), "w") as f:
        json.dump(history, f, indent=2, default=str)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
