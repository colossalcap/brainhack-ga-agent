"""Play the same moves in the original game and the fast one and compare them."""

import sys
from pathlib import Path

import jax
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import sim
from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config

GAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 5
# Bombs on one cell share a channel, so which timer shows depends on set order.
TIMERS = [19, 20]


def main():
    observe, step = jax.jit(sim.observe), jax.jit(sim.step)
    cfg = default_config()
    cfg.env.novice, cfg.env.render_mode = True, None
    checked, timer_diff, bad = 0, 0, 0
    for game in range(GAMES):
        rng = np.random.default_rng(game)
        env = Bomberman(cfg)
        env.reset(seed=game)
        s = sim.reset()
        weights = np.array([6, 3, 1, 1, 0.3, [0.3, 3][game % 2]])  # odd games bomb a lot
        for t in range(sim.STEPS):
            obs = jax.device_get(observe(s))
            actions = []
            for i in range(sim.TEAMS):
                o = env.observations[f"agent_{i}"]
                want = np.asarray(o["agent_viewcone"]).reshape(35, 25)
                diff = np.abs(want - obs["view"][i]) > 1e-5
                timer_diff += diff[:, TIMERS].any()
                diff[:, TIMERS] = False
                same = (
                    not diff.any()
                    and int(o["location"][0]) * 16 + int(o["location"][1]) == obs["pos"][i]
                    and o["direction"] == obs["facing"][i]
                    and float(o["health"][0]) == obs["hp"][i]
                    and o["frozen_ticks"] == obs["frozen"][i]
                    and o["team_bombs"] == obs["bombs"][i]
                    and np.array_equal(o["action_mask"], obs["mask"][i])
                )
                checked += 1
                if not same:
                    bad += 1
                    if bad <= 5:
                        print("different", game, t, i, np.argwhere(diff)[:4].tolist(),
                              o["team_bombs"], obs["bombs"][i], o["health"], obs["hp"][i])
                p = weights * obs["mask"][i]
                actions.append(int(rng.choice(6, p=p / p.sum())))
            for a in actions:
                env.step(a)
            s, r = step(s, np.array(actions))
            want = [env.rewards[f"agent_{i}"] for i in range(sim.TEAMS)]
            if not np.allclose(want, r, atol=1e-3):
                bad += 1
                if bad <= 8:
                    print("reward", game, t, want, np.asarray(r))
        env.close()
    print(f"{checked} observations compared, {bad} mismatches, {timer_diff} stacked-bomb timer differences")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main()))
