"""Record a match in the organisers' game: improved agents in blue, hackathon in red.

    python improved/record.py --improved champion.npz --hackathon baseline.npz --out match.mp4
"""

import argparse
import sys
from pathlib import Path

import imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "ga")]
from compare import Player
from til_environment import renderer
from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config

BLUES = [(0, 90, 220), (0, 140, 255), (90, 175, 255)]
REDS = [(200, 30, 30), (240, 80, 60), (250, 130, 110)]
SIDE = 768
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
font = lambda size, bold=False: ImageFont.truetype(str(FONTS / f"DejaVuSans{'-Bold' if bold else ''}.ttf"), size)


def panel(names, colours, total, step, seed):
    im = Image.new("RGB", (512, SIDE), "white")
    d = ImageDraw.Draw(im)
    d.text((28, 24), f"Step {step} of 200", font=font(26, True), fill="black")
    d.text((28, 60), f"Match {seed + 1}, original game", font=font(17), fill=(90, 90, 90))
    y = 110
    for title, name, colour in (("Improved", "improved", BLUES[0]), ("Hackathon", "hackathon", REDS[0])):
        mine = [i for i, n in enumerate(names) if n == name]
        d.text((28, y), title, font=font(28, True), fill=colour)
        d.text((484, y), f"{sum(total[i] for i in mine):.0f}", font=font(28, True), fill=colour, anchor="ra")
        y += 50
        for i in mine:
            d.ellipse((30, y, 62, y + 32), fill=colours[i])
            d.text((46, y + 16), str(i), font=font(16, True), fill="white", anchor="mm")
            d.text((80, y + 4), f"Agent {i}", font=font(20), fill="black")
            d.text((484, y + 4), f"{total[i]:.0f}", font=font(20), fill="black", anchor="ra")
            y += 44
        y += 34
    notes = ["Circles are agents, squares marked B are bases.", "Every agent plays for itself.",
             "Points come from collecting tiles, damaging", "enemies and destroying their bases."]
    for k, line in enumerate(notes):
        d.text((28, SIDE - 130 + 26 * k), line, font=font(16), fill=(90, 90, 90))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--improved", required=True)
    ap.add_argument("--hackathon", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--out", default="improved/runs/match.mp4")
    args = ap.parse_args()
    genes = {n: np.load(getattr(args, n))["genes"] for n in ("improved", "hackathon")}
    writer = imageio.get_writer(args.out, fps=args.fps, quality=8, macro_block_size=16)
    for seed in args.seeds:
        names = ["improved" if (i + seed) % 2 else "hackathon" for i in range(6)]
        blues, reds = iter(BLUES), iter(REDS)
        colours = [next(blues) if n == "improved" else next(reds) for n in names]
        renderer._team_color = lambda team: colours[team] if team is not None else (200, 200, 200)
        cfg = default_config()
        cfg.env.novice, cfg.env.render_mode = True, "rgb_array"
        cfg.renderer.window_size = SIDE
        env = Bomberman(cfg)
        env.reset(seed=seed)
        players = [Player(n, genes[n], i) for i, n in enumerate(names)]
        total = np.zeros(6)
        for step in range(1, 201):
            for a in [p.act(env.observations[f"agent_{i}"]) for i, p in enumerate(players)]:
                env.step(a)
            total += [env.rewards[f"agent_{i}"] for i in range(6)]
            frame = np.concatenate([env.render(), panel(names, colours, total, step, seed)], 1)
            writer.append_data(frame)
            if step == 100:
                Image.fromarray(frame).save(Path(args.out).with_suffix(".png"))
        for _ in range(args.fps * 2):
            writer.append_data(frame)
        env.close()
        print(f"match {seed + 1}:", dict(zip([f"{i} {n}" for i, n in enumerate(names)], total.round().tolist())))
    writer.close()


if __name__ == "__main__":
    main()
