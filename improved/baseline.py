"""The hackathon trainer (ga/train_ga.py) moved onto the fast simulator.

The network, fitness, penalties, selection, crossover, mutation, restarts and
league rules are the hackathon ones with their default settings. Two things
differ: games run in JAX, and the middle training phase against a rule-based
bot is skipped, because that bot only runs in the original game.
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import sim

LAYERS = [1761, 256, 128, 64, 6]
GENES = sum(a * b + b for a, b in zip(LAYERS, LAYERS[1:]))
POP, ELITE, TOURNAMENT, LEAGUE = 100, 10, 5, 5


def forward(genes, x):
    i = 0
    for n, (a, b) in enumerate(zip(LAYERS, LAYERS[1:])):
        x = genes[i:i + a * b].reshape(b, a) @ x + genes[i + a * b:i + a * b + b]
        i += a * b + b
        x = jax.nn.relu(x) if n < len(LAYERS) - 2 else x
    return x


def act(genes, o, last):
    view = o["view"].reshape(-1)
    x = jnp.concatenate([
        view, last,
        jnp.stack([o["facing"] / 4, o["pos"] // 16 / 16, o["pos"] % 16 / 16, o["hp"] / 60, o["bombs"] / 10]),
        o["mask"],
    ])
    return jnp.argmax(jnp.where(o["mask"], forward(genes, x), -1e9)), view


def play(key, genes, foe, foe_random, seat, ramp):
    """Returns (hackathon fitness, plain score) for the agent in `seat`."""
    who = jnp.arange(6)

    def round_(c, key):
        s, last, total, seen, bombs, stays, streak, worst = c
        o = sim.observe(s)
        me = jax.tree.map(lambda v: v[seat], o)
        mine, view = act(genes, me, last[seat])
        rnd = jnp.argmax(jnp.where(o["mask"], jax.random.uniform(key, (6, 6)), -1), -1)
        def league(_):
            return jax.vmap(act, (None, 0, 0))(foe, o, last)[0]
        theirs = jax.lax.cond(foe_random, lambda _: rnd, league, None)
        action = jnp.where(who == seat, mine, theirs)
        seen = seen.at[s.pos[seat]].set(True)
        turning = (mine == 2) | (mine == 3)
        streak = jnp.where(turning, streak + 1, 0)
        s, r = sim.step(s, action)
        return (s, o["view"].reshape(6, -1), total + r[seat], seen, bombs + (mine == 5),
                stays + (mine == 4), streak, jnp.maximum(worst, streak)), None

    init = (sim.reset(), jnp.zeros((6, 875)), 0.0, jnp.zeros(256, bool), 0, 0, 0, 0)
    (_, _, total, seen, bombs, stays, _, worst), _ = jax.lax.scan(round_, init, jax.random.split(key, sim.STEPS))
    tiles = seen.sum()
    explore = jnp.minimum(tiles, 80) + 0.5 * jnp.maximum(tiles - 80, 0)
    fit = total - ramp * (2.0 * bombs + 0.5 * stays + 1.0 * worst) + 0.1 * explore
    return fit, total


@partial(jax.jit, static_argnames=("rounds", "foe_random"))
def evaluate(key, pop, league, n_league, rounds, foe_random, ramp):
    pick = jax.random.randint(key, (rounds,), 0, n_league)
    keys = jax.random.split(key, rounds)
    one = lambda g: jax.vmap(lambda k, f: play(k, g, league[f], foe_random, 0, ramp))(keys, pick)
    fit, total = jax.vmap(one)(pop)
    return fit.mean(1), total.mean(1)


@partial(jax.jit, static_argnames=())
def breed(key, pop, fit, rate, scale):
    order = jnp.argsort(-fit)
    ks = jax.random.split(key, 6)

    def parent(k):
        entry = jax.vmap(lambda k: jax.random.choice(k, POP, (TOURNAMENT,), replace=False))(jax.random.split(k, POP))
        return entry[jnp.arange(POP), jnp.argmax(fit[entry], 1)]

    a, b = pop[parent(ks[0])], pop[parent(ks[1])]
    cross = jax.random.uniform(ks[2], (POP, 1)) < 0.9
    child = jnp.where(cross & (jax.random.uniform(ks[3], pop.shape) >= 0.5), b, a)
    child += (jax.random.uniform(ks[4], pop.shape) < rate) * scale * jax.random.normal(ks[5], pop.shape)
    return child.at[:ELITE].set(pop[order[:ELITE]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--generations", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="improved/runs/baseline")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    key, k = jax.random.split(jax.random.key(args.seed))
    pop = 0.1 * jax.random.normal(k, (POP, GENES))
    league, n_league = jnp.zeros((LEAGUE, GENES)), 0
    best, champion, stale, streak, phase, played = -1e9, None, 0, 0, 0, 0
    rate, scale, log, start = 0.03, 0.05, [], time.time()
    print(f"{GENES} genes, {POP} individuals, {jax.devices()[0]}")
    for gen in range(1, args.generations + 1):
        key, k1, k2, k3 = jax.random.split(key, 4)
        ramp, rnd = min(1.0, 0.1 + 0.9 * gen / 200), phase == 0
        fit, _ = evaluate(k1, pop, league, max(n_league, 1), 2, rnd, ramp)
        top = jnp.argsort(-fit)[:ELITE]
        fit = fit.at[top].set(evaluate(k2, pop[top], league, max(n_league, 1), 12, rnd, ramp)[0])
        played += POP * 2 + ELITE * 12
        i = int(fit.argmax())
        if float(fit[i]) > best:
            best, champion, stale = float(fit[i]), pop[i], 0
            unit = lambda v: v / jnp.linalg.norm(v, axis=-1, keepdims=True)
            if n_league == 0 or float((unit(league[:n_league]) @ unit(champion)).max()) < 0.95:
                league = jnp.roll(league, 1, 0).at[0].set(champion)
                n_league = min(n_league + 1, LEAGUE)
        else:
            stale += 1
        streak = streak + 1 if float(fit[i]) >= 700 else 0
        pop = breed(k3, pop, fit, rate, scale)
        rate, scale = max(0.03, rate * 0.95), max(0.05, scale * 0.95)
        if phase == 0 and streak >= 10:
            phase, best, stale = 1, -1e9, 0
        if stale >= 50:  # restart 70% with fresh random networks
            key, k = jax.random.split(key)
            pop = pop.at[30:].set(0.1 * jax.random.normal(k, (70, GENES)))
            rate, scale, stale = min(0.15, rate * 2), min(0.3, scale * 2), 0
        minutes = (time.time() - start) / 60
        if gen % 25 == 0 or gen == 1:
            score = float(evaluate(jax.random.key(999), champion[None], league, 1, 48, True, 0.0)[1][0])
            log.append(dict(gen=gen, minutes=round(minutes, 2), games=played, best=best, phase=phase, vs_random=score))
            print(json.dumps(log[-1]), flush=True)
            np.savez(out / "champion.npz", genes=np.asarray(champion))
            (out / "log.json").write_text(json.dumps(log))
        if minutes >= args.minutes:
            break


if __name__ == "__main__":
    main()
