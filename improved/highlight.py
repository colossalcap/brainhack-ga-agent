"""Find the most exciting matches of the arena final, and record them.

    python improved/highlight.py rank --final final.json --log final_log.json
    python improved/highlight.py record --final final.json --match 17 --agent ppo.npz \\
        --teams <folder with the clones> --out clip.mp4

Only matches that our agent won are ranked. Each one is placed among them on these
things, and the weighted average of those places decides:
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = {
    "our_knockouts": 4.0,  # knockouts made by our agent
    "knockouts": 3.0,      # by anyone, not counting hits on a bot's own copy
    "farming": -2.0,       # points that came from picking up tiles
    "comeback": 1.0,       # the most we were behind in the second half
    "lead_changes": 1.0,   # times the lead passed to another bot after step 20
    "margin": -1.0,        # how far ahead of second place we finished
    "idle": -0.5,          # share of the time an agent had not moved for five steps
}
__doc__ += "".join(f"\n    {k:13s} {v:+.1f}" for k, v in WEIGHTS.items())
NAMES = {"ours": "My agent", "overflow": "Overflow", "benbotv3": "BenBotV3", "nobrainnohack": "NoBrainNoHack"}
COLOURS = {"ours": [(0, 100, 230), (90, 170, 255)], "overflow": [(205, 35, 35), (245, 115, 95)],
           "benbotv3": [(20, 140, 60), (95, 200, 120)], "nobrainnohack": [(225, 130, 0), (250, 185, 80)]}


def bots(seats):
    return ["ours"] + [n for n in dict.fromkeys(seats) if n != "ours"]


def race(seats, log):
    """Every bot's score after each step, averaged over its seats."""
    total = np.array([s["total"] for s in log])
    return np.stack([total[:, [i for i, n in enumerate(seats) if n == b]].mean(1) for b in bots(seats)], 1)


def knockouts(seats, log):
    """Knockouts made by each seat at each step, without those of a bot's own copy."""
    ko = np.array([s["ko"] for s in log])
    frozen = np.array([s["frozen"] for s in log]) > 0
    out = frozen & ~np.vstack([np.zeros((1, 6), bool), frozen[:-1]])
    for t in np.flatnonzero(out.any(1)):
        victims = {seats[i] for i in np.flatnonzero(out[t])}
        if len(victims) == 1:
            ko[t, [n in victims for n in seats]] = 0
    return ko


def facts(seats, log):
    r = race(seats, log)
    behind = r[:, 1:].max(1) - r[:, 0]
    leader = r[20:].argmax(1)
    frozen = np.array([s["frozen"] for s in log])
    ko = knockouts(seats, log)
    at = np.array([s["at"] for s in log])
    still = (at[5:] == at[:-5]).all(2) & (at[3:-2] == at[:-5]).all(2) & (frozen[5:] == 0)
    return dict(won=bool(behind[-1] < 0), comeback=float(max(behind[100:].max(), 0)), margin=float(-behind[-1]),
                lead_changes=int((leader[1:] != leader[:-1]).sum()),
                our_knockouts=float(ko[:, [n == "ours" for n in seats]].sum()), knockouts=float(ko.sum()),
                farming=float(np.sum([s["tiles"] for s in log])), idle=float(still.mean()))


def rank(plan, logs):
    rows = [dict(match=i, **facts(p["seats"], log)) for i, (p, log) in enumerate(zip(plan, logs))]
    rows = [r for r in rows if r["won"]]
    for r in rows:
        r["fun"] = 0.0
    for k, w in WEIGHTS.items():
        v = np.array([r[k] for r in rows], float)
        for r in rows:
            place = ((v < r[k]).mean() + (v <= r[k]).mean()) / 2
            r["fun"] += w * place if w > 0 else -w * (1 - place)
    for r in rows:
        r["fun"] /= sum(abs(w) for w in WEIGHTS.values())
    return sorted(rows, key=lambda r: -r["fun"])


def record(args, seats):
    import imageio
    from PIL import Image, ImageDraw
    from arena import match
    from record import SIDE, font
    from til_environment import renderer

    count, colours = {}, []
    for n in seats:
        colours.append(COLOURS[n][count.setdefault(n, 0)])
        count[n] += 1
    renderer._team_color = lambda team: colours[team] if team is not None else (200, 200, 200)
    writer = imageio.get_writer(args.out, fps=args.fps, quality=8, macro_block_size=16)
    history, last, news = [], [None], []

    def watch(env, total, steps):
        step, now = len(steps), steps[-1]
        before = steps[-2]["frozen"] if step > 1 else [0] * 6
        out = [i for i in range(6) if now["frozen"][i] and not before[i]]
        by = [i for i in range(6) if now["ko"][i]]
        for i in out:
            # Which of several bombers hit whom is not recorded, so name them only if it is clear.
            who = {seats[j] for j in by if j != i}
            news.append((step, who.pop() if len(who) == 1 else None, seats[i]))
        made = knockouts(seats, steps).sum(0)
        kos = {b: sum(made[i] for i in range(6) if seats[i] == b) for b in bots(seats)}
        score = {b: np.mean([total[i] for i, n in enumerate(seats) if n == b]) for b in bots(seats)}
        history.append(list(score.values()))
        im = Image.new("RGB", (512, SIDE), "white")
        d = ImageDraw.Draw(im)
        d.text((28, 24), f"Step {step} of 200", font=font(26, True), fill="black")
        for k, b in enumerate(sorted(score, key=score.get, reverse=True)):
            y = 84 + 74 * k
            d.text((28, y), f"{k + 1}", font=font(28, True), fill=(130, 130, 130))
            d.text((66, y), NAMES[b], font=font(28, True), fill=COLOURS[b][0])
            d.text((484, y), f"{score[b]:.0f}", font=font(28, True), fill=COLOURS[b][0], anchor="ra")
            x = 66
            for i in [i for i, n in enumerate(seats) if n == b]:
                d.ellipse((x, y + 37, x + 24, y + 61), fill=colours[i])
                d.text((x + 12, y + 49), str(i), font=font(13, True), fill="white", anchor="mm")
                x += 32
            d.text((484, y + 40), f"{kos[b]:.0f} knockout{'' if round(kos[b]) == 1 else 's'}", font=font(15), fill=(90, 90, 90), anchor="ra")
        # The race so far, one line for each bot.
        left, right, top, bottom = 28, 484, 435, 615
        h = np.array(history)
        low, high = min(h.min(), 0), max(h.max(), 50)
        up = lambda v: bottom - (v - low) / (high - low) * (bottom - top)
        d.line((left, up(0), right, up(0)), fill=(205, 205, 205))
        for j, b in enumerate(score):
            points = [(left + (right - left) * t / 199, up(v)) for t, v in enumerate(h[:, j])]
            if len(points) > 1:
                d.line(points, fill=COLOURS[b][0], width=4)
        for when, who, whom in news[-1:]:
            if step - when < 12:
                text = f"{NAMES[who]} hit its own copy!" if who == whom else f"{NAMES[who]} knocked out {NAMES[whom]}!" if who else f"{NAMES[whom]} got knocked out!"
                d.rectangle((0, 380, 512, 420), fill=COLOURS[who][0] if who else (90, 90, 90))
                d.text((256, 400), text, font=font(18, True), fill="white", anchor="mm")
        for k, line in enumerate(["Circles are agents, squares marked B are bases.", "Points come from tiles, damaging enemies and",
                                  "destroying bases. A team with two agents", "gets the average of the two."]):
            d.text((28, SIDE - 130 + 26 * k), line, font=font(16), fill=(90, 90, 90))
        last[0] = np.concatenate([env.render(), np.asarray(im)], 1)
        writer.append_data(last[0])

    genes = np.load(args.agent)["genes"].astype(np.float32)
    scores, _ = match((args.match, seats, genes, args.teams), SIDE, watch)
    for _ in range(args.fps * 2):
        writer.append_data(last[0])
    writer.close()
    Image.fromarray(last[0]).save(Path(args.out).with_suffix(".png"))
    return scores


def main():
    ap = argparse.ArgumentParser(description="Rank or record matches of the arena final.")
    ap.add_argument("what", choices=["rank", "record"])
    ap.add_argument("--final", required=True, help="what arena.py final saved with --out")
    ap.add_argument("--log", help="what it saved with --log")
    ap.add_argument("--match", type=int)
    ap.add_argument("--agent")
    ap.add_argument("--teams")
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default="clip.mp4")
    args = ap.parse_args()
    if args.what == "rank" and not args.log:
        ap.error("rank needs --log")
    if args.what == "record" and (args.match is None or not args.agent or not args.teams):
        ap.error("record needs --match, --agent and --teams")
    plan = json.loads(Path(args.final).read_text())
    if args.what == "rank":
        for r in rank(plan, json.loads(Path(args.log).read_text()))[:args.top]:
            print("  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items() if k != "won"))
        return
    if os.environ.get("PYTHONHASHSEED") != "1":  # the final was played with this
        sys.exit(subprocess.call([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "1"}))
    sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "ga")]
    saved = plan[args.match]
    scores = record(args, saved["seats"])
    assert np.allclose(scores, saved["scores"]), "the recording is not the match that was played"
    print("recorded match", args.match, "score for score")


if __name__ == "__main__":
    main()
