"""Evolve the copied network with an evolution strategy (OpenAI-ES).

    python improved/es.py --minutes 180 --start copied.npz --foes a.npz b.npz --out runs/es

The first GA kept the best few agents and threw the rest away. This one tries many
small random changes around one network and moves it a step in the direction that
worked on average, so every game played counts.

What else changed from the first GA:
- It starts from the network that copies our own planner, like the PPO run.
- Every change is played in the same games against the same opponents, and also
  played backwards (plus and minus), so luck mostly cancels out.
- The size of the random changes stays fixed instead of fading away.

Opponents and exam are the same as in ppo.py, so the two can be compared.
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import levels
import policy
import ppo
import sim
from sim import STEPS, TEAMS


def scales(genes):
    """How large the weights are in each layer, so changes suit every layer."""
    out, i = [], 0
    for shape in policy.BIG:
        size = int(np.prod(shape))
        out.append(jnp.full(size, jnp.maximum(jnp.sqrt((genes[i:i + size] ** 2).mean()), 0.05)))
        i += size
    return jnp.concatenate(out)


def play(key, genes, past, foes):
    """Mean score of the three seats this agent plays in one game."""
    who = jnp.arange(TEAMS)
    k1, k2 = jax.random.split(key)
    seats, ours, kind, rivals, style = ppo.line_up(k1, foes, False)
    # Every seat is a network or a scripted style, so one pass over the networks is enough.
    nets = jnp.where(ours[:, None], genes, jnp.where((kind == ppo.PAST)[:, None], past, rivals))
    scripted = ~ours & (kind == ppo.STYLE)
    memory = jax.tree.map(lambda x: jnp.stack([x] * TEAMS), policy.new_memory())

    def round_(carry, key):
        s, memory = carry
        o = sim.observe(s)
        a, m_a = jax.vmap(policy.act)(nets, who, o, memory)
        b, m_b = jax.vmap(levels.scripted, (0, 0, 0, 0, 0, None, None))(
            style, who, o, memory, jax.random.uniform(key, (TEAMS, 7)), 0, s.pos[0])
        choose = lambda x, y: jnp.where(scripted.reshape((-1,) + (1,) * (x.ndim - 1)), y, x)
        s, reward = sim.step(s, choose(a, b))
        return (s, jax.tree.map(choose, m_a, m_b)), reward

    total = jax.lax.scan(round_, (sim.reset(), memory), jax.random.split(k2, STEPS))[1].sum(0)
    return total[seats[:3]].mean()


@partial(jax.jit, static_argnames=("pairs", "games", "chunk"))
def direction(key, genes, scale, past, foes, sigma, pairs, games, chunk):
    """Try random changes both ways and work out which way to move."""
    k1, k2 = jax.random.split(key)
    noise = jax.random.normal(k1, (pairs, len(genes)))
    rounds = jax.random.split(k2, games)  # the same games for everybody

    def one(e):
        score = lambda g: jax.vmap(lambda k: play(k, g, past, foes))(rounds).mean()
        return score(genes + sigma * scale * e), score(genes - sigma * scale * e)

    up, down = jax.lax.map(one, noise, batch_size=chunk)
    both = jnp.concatenate([up, down])
    rank = jnp.argsort(jnp.argsort(both)) / (len(both) - 1) - 0.5  # ranks, so one lucky game cannot dominate
    step = ((rank[:pairs] - rank[pairs:])[:, None] * noise).mean(0) / sigma
    return step, both.mean(), both.std()


def main():
    from evolve import RIVALS, save
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--start", required=True)
    ap.add_argument("--foes", nargs="+", required=True)
    ap.add_argument("--pairs", type=int, default=256, help="random changes per generation, each played both ways")
    ap.add_argument("--games", type=int, default=16, help="games per change, the same for all of them")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.05, help="size of the changes, relative to each layer's weights")
    ap.add_argument("--rate", type=float, default=0.01)
    ap.add_argument("--exam-every", type=int, default=10)
    ap.add_argument("--exam-games", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/es")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    read = lambda p: policy.grow(jnp.atleast_2d(jnp.asarray(np.load(p)["genes"])))
    foes, genes = jnp.concatenate([read(p) for p in args.foes]), read(args.start)[0]
    rivals = policy.grow(jnp.asarray(np.load(RIVALS)["genes"]))
    scale, key = scales(genes), jax.random.key(args.seed)
    still = [(jnp.zeros((a, b)), jnp.zeros(b)) for a, b in ppo.SIZES]  # no corrections, for the shared exam
    test = lambda n: [float(x) for x in ppo.exam(
        jax.random.key(1000 + n), {"base": genes, "extra": still}, rivals, args.exam_games)]
    a, b, old = jnp.zeros_like(genes), jnp.zeros_like(genes), [genes]
    start, n, best = time.time(), 0, -1e9
    print("before", np.round(test(0), 3), jax.devices()[0], flush=True)
    while (used := (time.time() - start) / 60) < args.minutes:
        key, k1, k2 = jax.random.split(key, 3)
        past = old[int(jax.random.randint(k2, (), 0, len(old)))]
        g, mean, spread = direction(k1, genes, scale, past, foes, args.sigma, args.pairs, args.games, args.chunk)
        n += 1
        a, b = 0.9 * a + 0.1 * g, 0.99 * b + 0.01 * g * g  # Adam
        move = (a / (1 - 0.9 ** n)) / (jnp.sqrt(b / (1 - 0.99 ** n)) + 1e-8)
        genes = genes + args.rate * scale * move
        if n % args.exam_every == 0:
            old = (old + [genes])[-12:]
            us, them, won = test(n)
            if us - them > best:
                best = us - them
                save(out / "best.npz", genes=np.asarray(genes))
            save(out / "last.npz", genes=np.asarray(genes))
            print(json.dumps(dict(n=n, minutes=round((time.time() - start) / 60, 1), mean=round(float(mean)),
                                  spread=round(float(spread), 1), exam=[round(us), round(them), round(won, 3)],
                                  moved=round(float(jnp.linalg.norm((genes - old[0]) / scale) / len(genes) ** 0.5), 3))),
                  flush=True)
    save(out / "last.npz", genes=np.asarray(genes))
    print("after", np.round(test(1), 3), flush=True)


if __name__ == "__main__":
    main()
