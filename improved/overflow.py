"""Matches against Overflow, the Novice 1st runner-up of TIL-AI 2026.

Their code is not copied here. Clone it, and get the trained network with Git LFS:

    git clone https://github.com/Overflow-Brainhack/til-26-overflow
    cd til-26-overflow && git lfs pull --include ae/models/ppo.pt

Nothing here is used in training.
"""

import sys
from pathlib import Path


class Overflow:
    """Their bot as published, with its own memory for each seat.

    rules=True plays their rule-based bot instead of the trained network."""

    def __init__(self, repo, rules=False):
        src = Path(repo) / "ae" / "src"
        if str(src) not in sys.path:
            sys.path.append(str(src))
        from ae_manager import DEFAULT_POLICY_KWARGS, AEManager
        from map_memory import MapMemory
        from policies.edited_policy_v2 import EditedHeuristicPolicyV2
        from policies.rl_policy import RLPolicy

        memory = MapMemory()
        memory.merge_static_from(MapMemory.load(src / "novice_map.json"))
        if rules:
            policy = EditedHeuristicPolicyV2(**DEFAULT_POLICY_KWARGS)
        else:
            import torch
            torch.set_num_threads(1)
            policy = RLPolicy(Path(repo) / "ae" / "models" / "ppo.pt")
        self.bot = AEManager(policy=policy, memory=memory)
        # Their manager hides errors by standing still, which would hand us free
        # wins, so stop the match instead.
        choose = policy.choose

        def checked(obs, memory):
            try:
                return choose(obs, memory)
            except Exception as e:
                self.error = e
                raise

        self.error, policy.choose = None, checked

    def act(self, obs):
        action = int(self.bot.ae(obs))
        if self.error:
            raise RuntimeError("their bot failed") from self.error
        return action


# The match plan, fixed before any match was played: every possible line-up.
#   main result   the 20 ways to give each side three of the six seats
#   also shown    one of ours among five of theirs, and the reverse (6 each)
# A side wins a match when its seats average the higher score.
# The game deals with bombs that go off in the same round in Python's set order,
# which changes every time it starts, so a line-up does not always give the same
# match. --repeat plays the whole plan again with other orders.
def line_ups():
    from itertools import combinations
    return [(n, seats) for n in (3, 1, 5) for seats in combinations(range(6), n)]


def match(job):
    """Plays one line-up. Returns every seat's score."""
    import os
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent), str(here.parent / "ga")]
    import numpy as np
    from compare import Player
    from til_environment.bomberman_env import Bomberman
    from til_environment.config import default_config

    ours, genes, repo, rules = job
    cfg = default_config()
    cfg.env.novice, cfg.env.render_mode = True, None
    env = Bomberman(cfg)
    env.reset(seed=0)
    players = [Player("improved", genes, i) if i in ours else Overflow(repo, rules) for i in range(6)]
    total = np.zeros(6)
    for _ in range(200):
        for a in [p.act(env.observations[f"agent_{i}"]) for i, p in enumerate(players)]:
            env.step(a)
        total += [env.rewards[f"agent_{i}"] for i in range(6)]
    env.close()
    return total.tolist()


def main():
    import argparse
    import json
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    import numpy as np

    ap = argparse.ArgumentParser(description="Play every line-up against Overflow.")
    ap.add_argument("agent")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--rules", action="store_true", help="their rule-based bot, not the trained network")
    ap.add_argument("--repeat", type=int, default=5, help="times to play every line-up")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()
    genes = np.load(args.agent)["genes"]
    plan, scores = line_ups() * args.repeat, []
    for i in range(args.repeat):
        os.environ["PYTHONHASHSEED"] = str(i + 1)  # read by the new worker processes
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            scores += pool.map(match, [(seats, genes, args.repo, args.rules) for _, seats in line_ups()])
    rows = []
    for (n, seats), total in zip(plan, scores):
        us = np.isin(range(6), seats)
        rows.append(dict(ours=seats, scores=total, us=float(np.mean(np.array(total)[us])),
                         them=float(np.mean(np.array(total)[~us]))))
    for n, title in ((3, "three each"), (1, "one of ours, five of theirs"), (5, "five of ours, one of theirs")):
        r = [x for x in rows if len(x["ours"]) == n]
        wins = sum(x["us"] > x["them"] for x in r)
        print(f"{title:28s} us {np.mean([x['us'] for x in r]):7.1f}   them {np.mean([x['them'] for x in r]):7.1f}"
              f"   won {wins} of {len(r)}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
