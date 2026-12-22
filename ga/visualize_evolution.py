"""
visualize_evolution.py — Render videos of GA evolution milestones.

Loads checkpoints at chosen generations, runs the best model through
an episode with rgb_array rendering, and saves MP4 videos.

Usage:
    # Visualize every 100 gens from checkpoints
    python ga/visualize_evolution.py --checkpoint-dir logs/ga_ae --step 100

    # Visualize specific generations
    python ga/visualize_evolution.py --checkpoint-dir logs/ga_ae --gens 50 100 200 500

    # Single model
    python ga/visualize_evolution.py --model model.pt

    # Side-by-side comparison mode (same seed, different models)
    python ga/visualize_evolution.py --compare logs/ga_ae/full_checkpoint_gen0100.npz logs/ga_ae/full_checkpoint_gen0500.npz
"""

from __future__ import annotations

import argparse, glob, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════
def _arr(*values) -> np.ndarray:
    out = []
    for v in values:
        a = np.asarray(v, dtype=np.float32)
        if a.ndim == 0:
            a = a.reshape(1)
        out.append(a.ravel())
    return np.concatenate(out).astype(np.float32)


def _safe_scalar(value, default=0.0):
    if value is None:
        return float(default)
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    if hasattr(value, "__len__") and hasattr(value, "__getitem__"):
        try:
            return float(value[0]) if len(value) > 0 else float(default)
        except (IndexError, TypeError):
            return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def flatten_observation(obs_dict: dict, compact: bool = True, prev_vcs: list = None) -> np.ndarray:
    """Must match train_ga.py exactly."""
    vc = np.asarray(obs_dict.get("agent_viewcone", np.zeros((7, 5, 25))), dtype=np.float32)
    frames = [vc.ravel()]
    if prev_vcs:
        for pvc in prev_vcs:
            frames.append(np.asarray(pvc, dtype=np.float32).ravel())
    if compact:
        scalars = _arr(
            _safe_scalar(obs_dict.get("direction"), 0) / 4.0,
            _safe_scalar(
                obs_dict.get("location", [0, 0])[0]
                if hasattr(obs_dict.get("location", [0, 0]), "__getitem__")
                else 0,
            )
            / 16.0,
            _safe_scalar(
                obs_dict.get("location", [0, 0])[1]
                if hasattr(obs_dict.get("location", [0, 0]), "__getitem__")
                and len(obs_dict.get("location", [0, 0])) > 1
                else 0,
            )
            / 16.0,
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
            _safe_scalar(obs_dict.get("direction"), 0) / 4.0,
            _safe_scalar(
                obs_dict.get("location", [0, 0])[0]
                if hasattr(obs_dict.get("location", [0, 0]), "__getitem__")
                else 0,
            )
            / 16.0,
            _safe_scalar(
                obs_dict.get("location", [0, 0])[1]
                if hasattr(obs_dict.get("location", [0, 0]), "__getitem__")
                and len(obs_dict.get("location", [0, 0])) > 1
                else 0,
            )
            / 16.0,
            _safe_scalar(obs_dict.get("base_location", [0, 0])[0]
                         if hasattr(obs_dict.get("base_location", [0, 0]), "__getitem__") else 0) / 16.0,
            _safe_scalar(obs_dict.get("base_location", [0, 0])[1]
                         if hasattr(obs_dict.get("base_location", [0, 0]), "__getitem__")
                         and len(obs_dict.get("base_location", [0, 0])) > 1 else 0) / 16.0,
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
# Model loading
# ═══════════════════════════════════════════════════════════════════════════
class MLPPolicy:
    def __init__(self, input_dim, hidden_sizes=(256, 128, 64), output_dim=6, init_scale=0.1):
        self.input_dim = input_dim
        self.hidden_sizes = list(hidden_sizes)
        self.shapes = []
        self.bias_shapes = []
        prev = input_dim
        for h in self.hidden_sizes:
            self.shapes.append((h, prev))
            self.bias_shapes.append((h,))
            prev = h
        self.shapes.append((output_dim, prev))
        self.bias_shapes.append((output_dim,))
        self.total_weights = sum(int(np.prod(s)) for s in self.shapes + self.bias_shapes)
        self.theta = np.random.randn(self.total_weights).astype(np.float32) * init_scale

    def forward(self, x):
        idx = 0
        a = x.astype(np.float32)
        for i in range(len(self.shapes) - 1):
            w_size = int(np.prod(self.shapes[i]))
            w = self.theta[idx : idx + w_size].reshape(self.shapes[i])
            idx += w_size
            b = self.theta[idx : idx + self.bias_shapes[i][0]]
            idx += self.bias_shapes[i][0]
            a = np.maximum(0, a @ w.T + b)
        w_size = int(np.prod(self.shapes[-1]))
        w = self.theta[idx : idx + w_size].reshape(self.shapes[-1])
        idx += w_size
        b = self.theta[idx : idx + self.bias_shapes[-1][0]]
        return a @ w.T + b

    def act(self, obs_flat, action_mask):
        q = self.forward(obs_flat)
        return int(np.argmax(np.where(action_mask > 0.5, q, -1e9)))


def load_model_from_checkpoint(path: str):
    """Load MLP policy from a full_checkpoint or best_policy .npz file."""
    ckpt = np.load(path, allow_pickle=True)
    input_dim = int(ckpt["input_dim"])
    hidden = list(ckpt.get("hidden_sizes", [256, 128, 64]))
    policy = MLPPolicy(input_dim, hidden_sizes=hidden)

    # Checkpoint may store best_theta or theta
    theta = ckpt.get("best_theta", ckpt.get("theta", None))
    if theta is None:
        raise ValueError(f"No theta found in {path}")
    policy.theta = theta.copy()
    fitness = float(ckpt.get("best_fitness", ckpt.get("fitness", 0)))
    gen = int(ckpt.get("generation", 0))
    return policy, fitness, gen, hidden


def load_model_from_pt(path: str):
    """Load TorchScript model and return a numpy-compatible act function."""
    import torch

    model = torch.jit.load(path, map_location="cpu")
    model.eval()

    zframe = np.zeros((7, 5, 25), dtype=np.float32)
    prev_vcs = [zframe.copy()]

    def act_fn(obs):
        nonlocal prev_vcs
        if obs.get("step", 0) == 0:
            prev_vcs = [zframe.copy()]
        vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
        flat = flatten_observation(obs, compact=True, prev_vcs=prev_vcs)
        prev_vcs.append(np.asarray(vc, dtype=np.float32))
        if len(prev_vcs) > 1:
            prev_vcs.pop(0)
        t = torch.from_numpy(flat).unsqueeze(0).float()
        with torch.no_grad():
            q = model(t).squeeze(0).numpy()
        am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
        return int(np.argmax(np.where(am > 0.5, q, -np.inf)))

    return act_fn, None, None, None


# ═══════════════════════════════════════════════════════════════════════════
# Episode runner with rendering
# ═══════════════════════════════════════════════════════════════════════════
ACTION_NAMES = ["↑FWD", "↓BWD", "←LFT", "→RGT", "○STY", "💣BMB"]


def run_episode_with_render(policy, hidden, seed: int = 42, fps: int = 15,
                             max_steps: int = 200, opponent_mode: str = "random",
                             opponent_policy=None):
    """Run one episode returning (frames_list, stats_dict).

    Parameters
    ----------
    policy : MLPPolicy
        Our agent's policy (controls agent_0).
    hidden : list[int]
        Hidden layer sizes for opponent construction.
    seed : int
        Random seed for reproducible episodes.
    fps : int
        Frames per second for output video.
    max_steps : int
        Maximum steps to capture (episode ends at 200).
    opponent_mode : str
        "random", "champion", or "advanced".
    opponent_policy : MLPPolicy or None
        Opponent policy for champion/advanced mode.

    Returns
    -------
    frames : list[np.ndarray]
        RGB arrays of shape (H, W, 3).
    stats : dict
        Episode statistics.
    """
    cfg = default_config()
    cfg.env.novice = True
    cfg.env.render_mode = "rgb_array"
    cfg.renderer.render_fps = fps
    cfg.renderer.window_size = 768

    env = Bomberman(cfg)
    env.reset(seed=seed)

    frames = []
    total_reward = 0.0
    action_counts = defaultdict(int)
    step_num = 0

    zframe = np.zeros((7, 5, 25), dtype=np.float32)
    prev_vcs = [zframe.copy()]
    opp_prev_vcs = [zframe.copy()]

    # Detect policy type: MLPPolicy has .act(); torch function is plain callable
    is_callable_fn = not hasattr(policy, 'act')
    # Reset torch function's internal state if applicable
    if is_callable_fn and hasattr(policy, '__self__'):
        pass  # function will reset itself on step==0

    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()

        if agent == "agent_0":
            total_reward += float(reward) if reward else 0.0
            if term or trunc:
                env.step(None)
            elif is_callable_fn:
                # TorchScript model function — manages its own frame stack
                act = policy(obs)
                action_counts[act] += 1
                env.step(act)
                step_num += 1
            else:
                # MLPPolicy object — we manage frame stack externally
                flat = flatten_observation(obs, compact=True, prev_vcs=prev_vcs)
                vc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
                prev_vcs.append(np.asarray(vc, dtype=np.float32))
                if len(prev_vcs) > 1:
                    prev_vcs.pop(0)
                am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
                act = policy.act(flat, am)
                action_counts[act] += 1
                env.step(act)
                step_num += 1
        else:
            if term or trunc:
                env.step(None)
            elif opponent_policy is not None:
                flat = flatten_observation(obs, compact=True, prev_vcs=opp_prev_vcs)
                ovc = obs.get("agent_viewcone", np.zeros((7, 5, 25)))
                opp_prev_vcs.append(np.asarray(ovc, dtype=np.float32))
                if len(opp_prev_vcs) > 1:
                    opp_prev_vcs.pop(0)
                am = np.asarray(obs.get("action_mask", [1] * 6), dtype=np.float32)
                env.step(opponent_policy.act(flat, am))
            elif opponent_mode == "advanced":
                try:
                    from advanced_opponent import AdvancedHeuristic
                    if not hasattr(run_episode_with_render, "_advanced"):
                        run_episode_with_render._advanced = AdvancedHeuristic(team_id=1)
                    env.step(run_episode_with_render._advanced.act(obs))
                except ImportError:
                    env.step(env.action_space(agent).sample())
            else:
                env.step(env.action_space(agent).sample())

        # Capture frame after our agent moves (once per full round)
        if agent == env.possible_agents[-1]:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

        if step_num >= max_steps:
            break

    env.close()

    stats = {
        "reward": total_reward,
        "steps": step_num,
        "actions": dict(action_counts),
        "action_pct": {
            ACTION_NAMES[k]: action_counts.get(k, 0) / max(step_num, 1) * 100
            for k in range(6)
        },
    }
    return frames, stats


# ═══════════════════════════════════════════════════════════════════════════
# Video writer
# ═══════════════════════════════════════════════════════════════════════════
def save_video(frames: list, path: str, fps: int = 15, add_label: str = None):
    """Save frames as MP4 video using imageio."""
    try:
        import imageio
    except ImportError:
        print("  [!] imageio not installed. Install with: pip install imageio imageio-ffmpeg")
        return False

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    if add_label:
        # Add a text overlay to the first few frames
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            Image = None

        if Image:
            labeled_frames = []
            for i, f in enumerate(frames):
                img = Image.fromarray(f)
                draw = ImageDraw.Draw(img)
                # White text with black shadow
                try:
                    font = ImageFont.truetype("arial.ttf", 24)
                except (OSError, IOError):
                    font = ImageFont.load_default()
                # Shadow
                draw.text((12, 12), add_label, fill=(0, 0, 0), font=font)
                draw.text((10, 10), add_label, fill=(255, 255, 255), font=font)
                # Show label for first 60 frames then fade
                if i < 60:
                    labeled_frames.append(np.array(img))
                else:
                    labeled_frames.append(f)
            frames = labeled_frames

    writer = imageio.get_writer(path, fps=fps, format="FFMPEG", codec="libx264")
    for f in frames:
        writer.append_data(f)
    writer.close()
    print(f"  ✅ Saved: {path} ({len(frames)} frames)")
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Side-by-side comparison
# ═══════════════════════════════════════════════════════════════════════════
def hstack_frames(frames_list, labels=None):
    """Horizontally stack frames from multiple episodes for comparison."""
    min_len = min(len(f) for f in frames_list)
    stacked = []
    for i in range(min_len):
        row = [frames_list[j][i] for j in range(len(frames_list))]
        stacked.append(np.hstack(row))
    return stacked


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Visualize GA evolution through videos")
    parser.add_argument("--checkpoint-dir", type=str, default="logs/ga_ae",
                        help="Directory containing full_checkpoint_gen*.npz files")
    parser.add_argument("--step", type=int, default=100,
                        help="Render every N generations (default: 100)")
    parser.add_argument("--gens", type=int, nargs="+", default=None,
                        help="Specific generations to render (overrides --step)")
    parser.add_argument("--model", type=str, default=None,
                        help="Single model.pt to render")
    parser.add_argument("--compare", type=str, nargs="+", default=None,
                        help="Compare multiple checkpoints side-by-side (same seed)")
    parser.add_argument("--output-dir", type=str, default="videos",
                        help="Output directory for videos")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for episodes")
    parser.add_argument("--fps", type=int, default=15,
                        help="Frames per second in output video")
    parser.add_argument("--opponent", choices=["random", "advanced", "champion"],
                        default="random", help="Opponent type during visualization")
    parser.add_argument("--max-steps", type=int, default=200,
                        help="Max steps to render")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Comparison mode ────────────────────────────────────────────────
    if args.compare:
        print(f"[*] Comparison mode: {len(args.compare)} checkpoints, seed={args.seed}")
        all_frames = []
        labels = []
        for cp_path in args.compare:
            policy, fitness, gen, hidden = load_model_from_checkpoint(cp_path)
            label = f"Gen {gen} (fitness={fitness:.0f})"
            print(f"  Loading: {os.path.basename(cp_path)} → {label}")
            frames, stats = run_episode_with_render(
                policy, hidden, seed=args.seed, fps=args.fps,
                max_steps=args.max_steps, opponent_mode=args.opponent
            )
            all_frames.append(frames)
            labels.append(label)
            print(f"    Reward={stats['reward']:.1f}, Steps={stats['steps']}")

        # Stack horizontally
        stacked = hstack_frames(all_frames)
        out_path = os.path.join(args.output_dir, "comparison.mp4")
        save_video(stacked, out_path, fps=args.fps)
        return

    # ── Single model mode ─────────────────────────────────────────────
    if args.model:
        print(f"[*] Rendering single model: {args.model}")
        policy, fitness, gen, hidden = load_model_from_pt(args.model)
        frames, stats = run_episode_with_render(
            policy, hidden, seed=args.seed, fps=args.fps,
            max_steps=args.max_steps, opponent_mode=args.opponent
        )
        label = f"{os.path.basename(args.model)}"
        out_path = os.path.join(args.output_dir, f"model_demo.mp4")
        save_video(frames, out_path, fps=args.fps, add_label=label)
        print(f"  Reward={stats['reward']:.1f}, Steps={stats['steps']}")
        for k, v in stats["action_pct"].items():
            print(f"    {k}: {v:.1f}%")
        return

    # ── Evolution milestones mode ─────────────────────────────────────
    # Find checkpoints
    pattern = os.path.join(args.checkpoint_dir, "full_checkpoint_gen*.npz")
    ckpts = sorted(glob.glob(pattern))

    if not ckpts:
        print(f"[!] No checkpoints found matching: {pattern}")
        print("    Run training first, or use --model to render a single model.pt")
        return

    print(f"[*] Found {len(ckpts)} checkpoints in {args.checkpoint_dir}")

    # Filter to milestone generations
    if args.gens:
        target_gens = set(args.gens)
    else:
        target_gens = set()
        for ckpt in ckpts:
            basename = os.path.basename(ckpt)
            # Extract gen number: full_checkpoint_genXXXX.npz
            try:
                gen_str = basename.split("gen")[1].replace(".npz", "")
                gen = int(gen_str)
                if gen % args.step == 0 or gen == 1:
                    target_gens.add(gen)
            except (IndexError, ValueError):
                continue
        target_gens = sorted(target_gens)

    if not target_gens:
        print("[!] No milestone generations found. Try --gens 50 100 200")
        return

    print(f"[*] Rendering {len(target_gens)} milestone generations: {target_gens}")

    for target_gen in target_gens:
        # Find checkpoint closest to target
        matching = [c for c in ckpts if f"gen{target_gen:04d}" in c]
        if not matching:
            print(f"  ⚠️  Gen {target_gen}: no checkpoint found, skipping")
            continue

        ckpt_path = matching[0]
        policy, fitness, gen, hidden = load_model_from_checkpoint(ckpt_path)

        # Use a fixed seed so we can compare across generations
        render_seed = args.seed
        print(f"\n  🎬 Gen {gen} (fitness={fitness:.1f}) [seed={render_seed}]")

        frames, stats = run_episode_with_render(
            policy, hidden, seed=render_seed, fps=args.fps,
            max_steps=args.max_steps, opponent_mode=args.opponent
        )

        label = f"Generation {gen} — Fitness {fitness:.0f}"
        out_path = os.path.join(args.output_dir, f"gen_{gen:04d}.mp4")
        save_video(frames, out_path, fps=args.fps, add_label=label)

        print(f"    Reward={stats['reward']:.1f} | Steps={stats['steps']}")
        print(f"    Actions: " + " | ".join(
            f"{k}:{v:.0f}%" for k, v in stats["action_pct"].items()
        ))

    print(f"\n[✓] Done! Videos saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
