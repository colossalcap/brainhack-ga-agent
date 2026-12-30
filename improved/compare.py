"""Score trained agents in the organisers' original game.

    python improved/compare.py --improved champion.npz --hackathon baseline.npz

Neither agent ever trains against the rule-based A* bot, so those games show
how well each one copes with an opponent it has not met.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "ga")]


class Player:
    """Runs either network on the original game's observations."""

    def __init__(self, name, genes, team):
        import jax
        import baseline
        import policy
        import ppo
        import search
        self.jax, self.name, self.team, self.genes = jax, name, team, genes
        if name == "improved":
            # The number of genes says which kind of agent it is.
            how = {search.GENES: search.act, ppo.GENES: ppo.act}.get(len(genes), policy.act)
            self.memory, self.fn = policy.new_memory(), _jit(how, how.__module__)
        elif name == "hackathon":
            self.memory, self.fn = np.zeros(875, np.float32), _jit(baseline.act, "hackathon")

    def act(self, obs):
        o = {
            "view": np.asarray(obs["agent_viewcone"], np.float32).reshape(35, 25),
            "pos": np.int32(int(obs["location"][0]) * 16 + int(obs["location"][1])),
            "facing": np.int32(obs["direction"]), "hp": np.float32(obs["health"][0]),
            "frozen": np.int32(obs["frozen_ticks"]), "bombs": np.int32(obs["team_bombs"]),
            "mask": np.asarray(obs["action_mask"]) > 0, "step": np.int32(obs["step"]),
        }
        if self.name == "improved":
            a, self.memory = self.fn(self.genes, self.team, o, self.memory)
        else:
            a, self.memory = self.fn(self.genes, o, self.memory)
        return int(a)


_cache = {}


def _jit(fn, key):
    import jax
    return _cache.setdefault(key, jax.jit(fn))


class Random:
    def __init__(self, rng):
        self.rng = rng

    def act(self, obs):
        return int(self.rng.choice(np.flatnonzero(obs["action_mask"])))


class Rules:
    """The A* bot. Each one gets its own memory here."""

    def __init__(self, team):
        from heuristic_agent import HeuristicAgent
        self.bot = HeuristicAgent(team_id=team, grid_size=16)

    def act(self, obs):
        a = int(self.bot.act(obs))
        return a if obs["action_mask"][a] else 4


def game(job):
    names, genes, seed = job
    import os
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    from til_environment.bomberman_env import Bomberman
    from til_environment.config import default_config
    rng = np.random.default_rng(seed)
    players = [
        Random(rng) if n == "random" else Rules(i) if n == "rules" else Player(n, genes[n], i)
        for i, n in enumerate(names)
    ]
    cfg = default_config()
    cfg.env.novice, cfg.env.render_mode = True, None
    env = Bomberman(cfg)
    env.reset(seed=seed)
    total = np.zeros(6)
    for _ in range(200):
        acts = [p.act(env.observations[f"agent_{i}"]) for i, p in enumerate(players)]
        for a in acts:
            env.step(a)
        total += [env.rewards[f"agent_{i}"] for i in range(6)]
    env.close()
    return names, total.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--improved")
    ap.add_argument("--hackathon")
    ap.add_argument("--games", type=int, default=30, help="games per line-up, a multiple of 6")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="improved/runs/compare.json")
    args = ap.parse_args()
    genes = {n: np.load(p)["genes"].astype(np.float32) for n, p in (("improved", args.improved), ("hackathon", args.hackathon)) if p}
    jobs = []
    for foe in ("random", "rules"):
        for me in [*genes, "rules"]:
            for g in range(args.games):
                line = [foe] * 6
                line[g % 6] = me
                jobs.append((f"{me} vs five {foe}", me, g % 6, (line, genes, g)))
    if len(genes) == 2:
        for g in range(args.games):  # three of each, swapping seats
            line = ["improved" if (i + g) % 2 else "hackathon" for i in range(6)]
            jobs.append(("mixed", None, None, (line, genes, g)))
    rows = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for (title, me, seat, _), (names, total) in zip(jobs, pool.map(game, [j[3] for j in jobs])):
            if title == "mixed":
                for n, v in zip(names, total):
                    rows.setdefault(f"{n} in mixed games", []).append((None, v))
            else:
                rows.setdefault(title, []).append((seat, total[seat]))
    summary = {}
    for title, vals in rows.items():
        v = np.array([x for _, x in vals])
        first = [x for s, x in vals if s == 0]
        summary[title] = dict(mean=v.mean(), error=v.std(ddof=1) / np.sqrt(len(v)), games=len(v),
                              first_seat=float(np.mean(first)) if first else None)
        print(f"{title:34s} {v.mean():7.1f} +/- {summary[title]['error']:.1f}  first seat {summary[title]['first_seat']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
