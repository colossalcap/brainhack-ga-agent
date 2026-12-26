"""Matches between several teams' published bots, all in the same game.

    python improved/arena.py qualify --teams <folder with the clones> --out qualify.json
    python improved/arena.py final --agent improved/agents/ppo_final.npz --teams <folder> \\
        --rivals overflow benbotv3 nobrainnohack --out final.json

"qualify" gives six bots one seat each and never includes ours. The three with the
highest average score go through. "final" puts our agent and those three in the same
match. A match has six seats, so two of the four bots get a second one, and every
pair gets it equally often. A bot's score in a match is the average of its seats.

The seatings are fixed by the seeds below, and every bot sits in every seat equally
often. No code from other teams is copied here. Clone these into one folder:

    https://github.com/Manutd1234/BrainHack-TIL-AI
    https://github.com/Overflow-Brainhack/til-26-overflow   (git lfs pull --include ae/models/ppo.pt)
    https://github.com/Rz108/tilai-26-benbotv3
    https://github.com/shiverin/til-ai-26
    https://github.com/ethankok/til-ai-2026-melanie-minions
    https://github.com/edwardlaiyc/Turingers-TIL-AI-26

Pandamonium, melanie-minions and Turingers did not publish their trained networks, so
they play with the rules that their own code falls back to. Pandamonium's rules also
have a bug that makes the bot walk forward all match, so its result says nothing about
the bot that won the Novice category.
"""

import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

# name: (end of the clone's folder name, where the bot is, how it is made)
TEAMS = {
    "pandamonium": ("BrainHack-TIL-AI", "ae/src", "act"),
    "overflow": ("til-26-overflow", "ae/src", "overflow"),
    "benbotv3": ("tilai-26-benbotv3", "ae_final/advshp_ffh3x", "ae"),
    "nobrainnohack": ("til-ai-26", "ae/src", "ae"),
    "melanie-minions": ("til-ai-2026-melanie-minions", "ae/src", "ae"),
    "turingers": ("Turingers-TIL-AI-26", "ae/src", "ae"),
}


def plain(v):
    """Their servers hand the bots plain lists."""
    if hasattr(v, "tolist"):
        return v.tolist()
    return [plain(x) for x in v] if isinstance(v, (list, tuple)) else v


class Rival:
    """One seat for another team's bot.

    Several teams use the same file names, so each seat keeps its own copy of the
    modules, and they are only visible while that bot is loading or moving."""

    def __init__(self, folder, name):
        end, where, self.how = TEAMS[name]
        repo = next(p for p in sorted(Path(folder).iterdir()) if p.name == end or p.name.endswith("__" + end))
        self.src = repo / where
        self.names = {p.stem for p in self.src.iterdir() if p.suffix == ".py" or p.is_dir()}
        docker = self.src.parent / "Dockerfile" if where == "ae/src" else self.src / "Dockerfile"
        self.env = dict(re.findall(r"^(?:ENV|ARG) (AE_\w+)=([^\s$]+)", docker.read_text(encoding="utf-8"), re.M))
        self.modules = {}
        with self.inside():
            if self.how == "overflow":
                from overflow import Overflow
                self.bot = Overflow(repo)
            else:
                self.bot = __import__("ae_manager").AEManager()

    @contextmanager
    def inside(self):
        mine = lambda: {k: m for k, m in sys.modules.items() if k.split(".")[0] in self.names}
        others, path, env = mine(), sys.path[:], dict(os.environ)
        for k in others:
            del sys.modules[k]
        sys.modules.update(self.modules)
        sys.path.insert(0, str(self.src))
        os.environ.update(self.env)
        try:
            yield
        finally:
            self.modules = mine()
            for k in self.modules:
                del sys.modules[k]
            sys.modules.update(others)
            sys.path[:] = path
            os.environ.clear()
            os.environ.update(env)

    def act(self, obs):
        with self.inside():
            if self.how == "overflow":
                return self.bot.act(obs)
            obs = {k: plain(v) for k, v in obs.items()}
            if self.how == "act":
                # The published version fails on every move (it unpacks DIR_DELTA
                # wrongly), and their server then answers 0, which is forward.
                try:
                    return int(self.bot.act(obs))
                except TypeError:
                    return 0
            return int(self.bot.ae(obs))


def match(job, window=None, watch=None):
    """Plays one match. Returns every seat's score and what happened at each step.

    window is the picture size for recording, and watch(env, total, steps) is called
    after every step."""
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent), str(here.parent / "ga")]
    import logging
    import numpy as np
    from compare import Player
    from til_environment.bomberman_env import Bomberman
    from til_environment.config import default_config

    number, seats, genes, folder = job
    logging.disable(logging.CRITICAL)
    random.seed(number)  # Turingers make some moves at random
    np.random.seed(number)
    cfg = default_config()
    cfg.env.novice, cfg.env.render_mode = True, "rgb_array" if window else None
    if window:
        cfg.renderer.window_size = window
    env = Bomberman(cfg)
    env.reset(seed=0)
    # Count who made each knockout, and the points that came from tiles.
    award, credit = env.dynamics.rewards.award, {}

    def counted(who, event, multiplier=1.0):
        value = award(who, event, multiplier)
        kind = "ko" if event == "attack_kill" else "tiles" if event.startswith("collect_") else None
        if kind:
            credit[kind][int(who[-1])] += multiplier if kind == "ko" else value
        return value

    env.dynamics.rewards.award = counted
    players = [Player("improved", genes, i) if name == "ours" else Rival(folder, name) for i, name in enumerate(seats)]
    total, steps = np.zeros(6), []
    for step in range(1, 201):
        credit.update(ko=[0.0] * 6, tiles=[0.0] * 6)
        for a in [p.act(env.observations[f"agent_{i}"]) for i, p in enumerate(players)]:
            env.step(a)
        total += [env.rewards[f"agent_{i}"] for i in range(6)]
        info = [env.infos[f"agent_{i}"] for i in range(6)]
        steps.append(dict(credit, total=total.round(2).tolist(), frozen=[int(x["frozen_ticks"]) for x in info],
                          base=[float(x["base_health"]) for x in info],
                          at=[[int(v) for v in env.observations[f"agent_{i}"]["location"]] for i in range(6)]))
        if watch:
            watch(env, total, steps)
    env.close()
    return total.tolist(), steps


def turns(line_up, rng):
    """A random order and its six rotations, so everyone sits everywhere once."""
    order = rng.sample(line_up, 6)
    return [order[i:] + order[:i] for i in range(6)]


def qualify_plan(names, orders=20):
    rng = random.Random(2026)
    return [s for _ in range(orders) for s in turns(list(names), rng)]


def final_plan(names, orders=4):
    rng = random.Random(26)
    return [s for _ in range(orders) for pair in combinations(names, 2) for s in turns(list(names) + list(pair), rng)]


def table(plan, scores):
    names = sorted(set(plan[0]))
    each = [{n: sum(x for x, s in zip(sc, seats) if s == n) / seats.count(n) for n in names}
            for seats, sc in zip(plan, scores)]
    rows = [dict(bot=n, score=sum(m[n] for m in each) / len(each),
                 won=sum(m[n] == max(m.values()) for m in each),
                 place=sum(1 + sum(v > m[n] for v in m.values()) for m in each) / len(each)) for n in names]
    return sorted(rows, key=lambda r: -r["score"])


def main():
    import numpy as np
    ap = argparse.ArgumentParser(description="Play several teams' bots in the same match.")
    ap.add_argument("stage", choices=["qualify", "final"])
    ap.add_argument("--teams", required=True, help="folder that holds the clones")
    ap.add_argument("--agent", help="our agent, for the final")
    ap.add_argument("--rivals", nargs=3, choices=TEAMS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--first", type=int, help="only play this many matches, to try it out")
    ap.add_argument("--out")
    ap.add_argument("--log", help="also save every step, for highlight.py")
    args = ap.parse_args()
    if args.stage == "final" and not (args.agent and args.rivals):
        ap.error("the final needs --agent and --rivals")
    genes = np.load(args.agent)["genes"].astype(np.float32) if args.stage == "final" else None
    plan = final_plan(["ours", *args.rivals]) if args.stage == "final" else qualify_plan(TEAMS)
    plan = plan[:args.first]
    os.environ["PYTHONHASHSEED"] = "1"  # so that a match plays out the same every time
    jobs = [(i, seats, genes, args.teams) for i, seats in enumerate(plan)]
    scores, logs = [], []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for s, steps in pool.map(match, jobs):
            scores.append(s)
            logs.append(steps)
            if len(scores) % 12 == 0:
                print(f"{len(scores)} of {len(plan)} played", flush=True)
    for r in table(plan, scores):
        print(f"{r['bot']:16s} average score {r['score']:6.1f}   won {r['won']:3d} of {len(plan)}   average place {r['place']:.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps([dict(seats=s, scores=x) for s, x in zip(plan, scores)], indent=1))
    if args.log:
        Path(args.log).write_text(json.dumps(logs))


if __name__ == "__main__":
    main()
