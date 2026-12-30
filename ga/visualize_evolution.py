"""Record videos of trained networks, to watch a run improve.

    python ga/visualize_evolution.py --checkpoint-dir logs/ga_ae --step 100
    python ga/visualize_evolution.py --checkpoint-dir logs/ga_ae --gens 50 100 200
    python ga/visualize_evolution.py --model model.pt
    python ga/visualize_evolution.py --compare early.npz late.npz    # side by side

Training keeps only the ten latest checkpoints, so raise --save-every there to
cover a longer run.
"""

import argparse
import re
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation import OPPONENTS, HeuristicAgent, play
from network import load_player


def record(path, args):
    """Play one game. Returns its pictures and the score."""
    rules = args.opponent == "advanced"
    opponents = [HeuristicAgent(seat + 1) if rules else None for seat in range(OPPONENTS)]
    frames = []
    game = play(load_player(path), opponents, args.seed, frames)
    return frames[:args.max_steps], sum(game.rewards)


def describe(path):
    if path.suffix != ".npz":
        return path.stem
    with np.load(path) as saved:
        best = saved["best_fitness"] if "best_fitness" in saved else saved["fitness"]
        return f"Generation {int(saved['generation'])}, fitness {float(best):.0f}"


def label(frame, text):
    picture = Image.fromarray(frame)
    draw, font = ImageDraw.Draw(picture), ImageFont.load_default(24)
    draw.text((12, 12), text, fill="black", font=font)
    draw.text((10, 10), text, fill="white", font=font)
    return np.asarray(picture)


def save(paths, out, args):
    """One video with a network from each path, side by side."""
    videos = []
    for path in paths:
        frames, score = record(path, args)
        print(f"{path}: {describe(path)}, score {score:.0f}")
        videos.append([label(f, describe(path)) for f in frames])
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=args.fps) as writer:
        for row in zip(*videos):
            writer.append_data(np.hstack(row))
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("logs/ga_ae"))
    ap.add_argument("--step", type=int, default=100, help="record every checkpoint of this many generations")
    ap.add_argument("--gens", type=int, nargs="+", help="record these generations instead")
    ap.add_argument("--model", type=Path, help="record a single network")
    ap.add_argument("--compare", type=Path, nargs="+", help="record several networks side by side")
    ap.add_argument("--output-dir", type=Path, default=Path("videos"))
    ap.add_argument("--opponent", choices=["random", "advanced"], default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--max-steps", type=int, default=200)
    args = ap.parse_args()
    if args.compare:
        return save(args.compare, args.output_dir / "comparison.mp4", args)
    if args.model:
        return save([args.model], args.output_dir / f"{args.model.stem}.mp4", args)

    saved = {int(re.search(r"gen(\d+)", p.name)[1]): p for p in args.checkpoint_dir.glob("full_checkpoint_gen*.npz")}
    wanted = args.gens or [gen for gen in sorted(saved) if gen % args.step == 0]
    missing = [gen for gen in wanted if gen not in saved]
    if missing or not wanted:
        ap.error(f"{args.checkpoint_dir} has checkpoints for generations {sorted(saved)}, not for {missing or 'that step'}")
    for gen in wanted:
        save([saved[gen]], args.output_dir / f"gen_{gen:04d}.mp4", args)


if __name__ == "__main__":
    main()
