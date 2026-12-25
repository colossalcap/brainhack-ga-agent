"""An agent that looks ahead, the way a chess engine does.

Each round it searches the next moves with the planner in teacher.py, using only
what it has seen itself. A small network scores the position each route ends in,
and a few more genes set how much it wants to bomb, chase and keep its distance.
Evolution shapes all of that. It never picks a move directly.

    python improved/search.py --minutes 60 --taste taste.json --foes a.npz b.npz --out runs/search
    python improved/search.py --versus champion.npz other.npz    # three seats each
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
import sim
import teacher
from sim import MAP, N, STEPS, TEAMS

HID, HEADS, MOODS = 8, 2, 4  # moods: base, prey, chase, threat
SHAPES = [(7,), (MOODS, 5), (policy.CELL_IN - 1, HID), (HID,), (HID, HEADS), (HEADS,)]
GENES = policy.count(SHAPES)
TASTE = jnp.asarray(teacher.Taste())


def unpack(genes):
    out, i = [], 0
    for shape in SHAPES:
        size = int(np.prod(shape))
        out.append(genes[i:i + size].reshape(shape))
        i += size
    return out


def birth(taste, key, n):
    """The tuned planner itself, and variations of it."""
    gap = lambda t: jnp.log(jnp.append(t[:-1], 1 - t[-1]))
    genes = 0.3 * jax.random.normal(key, (n, GENES))
    sizes = [int(np.prod(s)) for s in SHAPES]
    quiet = np.repeat([0.5, 0.3, 1.0, 1.0, 0.3, 1.0], sizes)
    genes = (genes * quiet).at[0, : -sizes[-1]].multiply(jnp.asarray(quiet[: -sizes[-1]]) * 0)
    # Random features for everyone, so changes to the output weights do something.
    a, b = sum(sizes[:2]), sum(sizes[:4])
    genes = genes.at[0, a:b].set(genes[1, a:b])
    return genes.at[:, :7].add(gap(jnp.asarray(taste)) - gap(TASTE))


def act(genes, me, o, m):
    """One move, and the memory to carry on."""
    scale, moods, w1, b1, w2, decay = unpack(genes)
    gaps = jnp.append(TASTE[:-1], 1 - TASTE[-1]) * jnp.exp(scale)
    taste = teacher.Taste(*gaps[:-1], 1 - jnp.clip(gaps[-1], 0.005, 0.5))

    def think(me, o, seen):
        stock, clock = jnp.minimum(o["bombs"], 10) / 5.0, 1.0 - o["step"] / STEPS
        near_target = teacher.settle(policy.REACH[:, MAP["base"]] * seen.left).max(1)
        kind, prey, ones = MAP["kind"], seen.prey, jnp.ones(N * N)
        prey = prey * (jnp.arange(N * N) != o["pos"])
        f = jnp.stack(
            [
                (kind == 1) * seen.ready, (kind == 2) * seen.ready, (kind == 3) * seen.ready,
                seen.gone < 0, seen.target, near_target, near_target * stock, prey, prey * stock,
                seen.heat, ones * stock, ones * clock,
            ],
            -1,
        ).astype(jnp.float32)
        worth = jnp.tanh(f @ w1 + b1) @ w2  # cells, heads
        rate = 0.05 + jax.nn.softplus(decay)
        beyond = sum(jnp.exp(-rate[h] * policy.DIST) @ worth[:, h] for h in range(HEADS))
        mood = moods @ jnp.stack([1.0, stock - 0.5, clock - 0.5, o["hp"] / 60.0 - 1, seen.left.mean() - 0.4])
        return teacher.Mind(
            beyond, jnp.exp(jnp.clip(mood[0], -3, 3)), jnp.exp(jnp.clip(mood[1], -3, 3)),
            10 * mood[2], 5 * mood[3])

    return teacher.act(taste, me, o, m, think)


def play(key, genes, foes, game, seat):
    """One game against networks and scripts. Returns our score and everyone's."""
    who, kind = jnp.arange(TEAMS), game.kind
    memory = jax.tree.map(lambda x: jnp.stack([x] * TEAMS), policy.new_memory())

    def round_(carry, key):
        s, memory, total = carry
        o = sim.observe(s)
        luck = jax.random.uniform(key, (TEAMS, 7))
        a_net, m_net = jax.vmap(policy.act)(foes, who, o, memory)
        a_rule, m_rule = jax.vmap(levels.scripted, (0, 0, 0, 0, 0, None, None))(
            jnp.maximum(kind - levels.SCRIPT, 0), who, o, memory, luck, seat, s.pos[seat])
        rule = kind >= levels.SCRIPT
        new = jax.tree.map(
            lambda a, b: jnp.where(rule.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), m_rule, m_net)
        one = lambda tree: jax.tree.map(lambda x: x[seat], tree)
        mine, m_mine = act(genes, seat, one(o), one(memory))
        action = jnp.where(rule, a_rule, a_net).at[seat].set(mine)
        new = jax.tree.map(lambda a, b: a.at[seat].set(b), new, m_mine)
        s, r = sim.step(s, action)
        return (s, new, total + r), None

    keys = jax.random.split(key, STEPS)
    (_, _, total), _ = jax.lax.scan(round_, (sim.reset(), memory, jnp.zeros(TEAMS)), keys)
    return total[seat], total


def _games(key, foes, games, styles):
    """Random games: five networks, or five scripts in a share of them."""
    k1, k2, k3 = jax.random.split(key, 3)
    seats = jnp.arange(games) % TEAMS
    level = jnp.where(jax.random.permutation(k1, games) < styles * games, 5, 4)
    game = jax.vmap(levels.setup)(jax.random.split(k2, games), level, seats)
    # Level 4 mixes in random movers, which teach nothing here.
    kind = jnp.where((level == 4)[:, None], levels.NETWORK, game.kind)
    pick = jax.random.randint(k3, (games, TEAMS), 0, len(foes))
    return seats, game._replace(kind=kind), pick


@partial(teacher.jit, static=(3, 5))
def evaluate(key, pop, foes, games, styles, chunk):
    """Mean score of each individual over the same games."""
    k1, k2 = jax.random.split(key)
    seats, game, pick = _games(k1, foes, games, styles)
    keys = jax.random.split(k2, games)
    one = lambda g: jax.vmap(lambda k, f, s, i: play(k, g, foes[f], s, i)[0])(keys, pick, game, seats).mean()
    return jax.lax.map(one, pop, batch_size=chunk)


@partial(teacher.jit, static=(3, 4))
def _exam(key, genes, rivals, games, style):
    k1, k2 = jax.random.split(key)
    pick = jax.random.randint(k1, (games, TEAMS), 0, len(rivals))
    kind = levels.NETWORK if style is None else levels.SCRIPT + levels.STYLES.index(style)
    ones = jnp.ones(TEAMS, bool)
    game = levels.Setup(ones, ones, jnp.ones(4, bool), jnp.full(TEAMS, kind))
    one = lambda k, f, s: play(k, genes, rivals[f], game, s)[0]
    return jax.vmap(one)(jax.random.split(k2, games), pick, jnp.arange(games) % TEAMS)


def exam(key, genes, rivals, games):
    """The same broad exam the networks sit: the rivals and the held-out scripts."""
    parts = [_exam(key, genes, rivals, games // 4, s) for s in [None] + levels.HELD_OUT]
    return [float(p.mean()) for p in parts]


@partial(teacher.jit, static=(2,))
def _versus(a, b, kinds, ours):
    """Games between two agents. `ours` says which seats the first one takes."""
    return jax.vmap(lambda o: _match(a, b, kinds, o))(ours)


def _match(a, b, kinds, ours):
    who = jnp.arange(TEAMS)
    moves = {"search": act, "network": policy.act}
    memory = jax.tree.map(lambda x: jnp.stack([x] * TEAMS), policy.new_memory())

    def round_(carry, _):
        s, memory, total = carry
        o = sim.observe(s)
        a1, m1 = jax.vmap(moves[kinds[0]], (None, 0, 0, 0))(a, who, o, memory)
        a2, m2 = jax.vmap(moves[kinds[1]], (None, 0, 0, 0))(b, who, o, memory)
        memory = jax.tree.map(
            lambda x, y: jnp.where(ours.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), m1, m2)
        s, r = sim.step(s, jnp.where(ours, a1, a2))
        return (s, memory, total + r), None

    return jax.lax.scan(round_, (sim.reset(), memory, jnp.zeros(TEAMS)), None, STEPS)[0][2]


def versus(a, b):
    """All 20 ways to give two agents three seats each. The fast game has no luck
    in it, so each line-up is one match."""
    from itertools import combinations
    kinds = tuple("search" if len(g) == GENES else "network" for g in (a, b))
    ours = jnp.asarray([np.isin(range(TEAMS), c) for c in combinations(range(TEAMS), 3)])
    total = np.asarray(_versus(a, b, kinds, ours))
    ours = np.asarray(ours)
    us = (total * ours).sum(1) / 3
    them = (total * ~ours).sum(1) / 3
    return us, them


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--population", type=int, default=96)
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--elite", type=int, default=6)
    ap.add_argument("--parents", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=32, help="agents played at once, lower if memory runs out")
    ap.add_argument("--styles", type=float, default=0.5)
    ap.add_argument("--min-step", type=float, default=0.02)
    ap.add_argument("--exam-games", type=int, default=960)
    ap.add_argument("--foes", nargs="+")
    ap.add_argument("--taste", help="file written by teacher.py --tune")
    ap.add_argument("--versus", nargs=2, help="only play these two agents against each other")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="improved/runs/search")
    args = ap.parse_args()
    read = lambda p: jnp.asarray(np.load(p)["genes"])
    if args.versus:
        us, them = versus(*map(read, args.versus))
        print(f"{args.versus[0]} {us.mean():.1f}   {args.versus[1]} {them.mean():.1f}   won {(us > them).sum()} of {len(us)}")
        return

    from evolve import RIVALS, breed, save
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    foes = jnp.concatenate([policy.grow(jnp.atleast_2d(read(p))) for p in args.foes])
    rivals = policy.grow(read(RIVALS))
    base = jax.random.key(args.seed)
    pop = birth(jnp.asarray(teacher.load(args.taste)), jax.random.fold_in(base, 0), args.population)
    sigma = jnp.full((args.population, 1), 0.15)
    best, start = -1e9, time.time()
    parts = exam(jax.random.key(5), pop[0], rivals, args.exam_games)
    print(f"{GENES} genes, {args.population} agents, {args.games} games each, {jax.devices()[0]}")
    print("planner before evolution", round(np.mean(parts), 1), np.round(parts), flush=True)
    for gen in range(1, 100000):
        k1, k2, k3, k4, k5 = jax.random.split(jax.random.fold_in(base, gen), 5)
        fit = evaluate(k1, pop, foes, args.games, args.styles, args.chunk)
        lead = jnp.argsort(-fit)[:args.elite]
        check = evaluate(k2, pop[lead], foes, args.games * 8, args.styles, 2)
        champion = pop[lead][int(check.argmax())]
        pop, sigma = breed(k3, pop, sigma, fit.at[lead].set(check), args.elite, args.parents, 0.5, args.min_step)
        used = (time.time() - start) / 60
        stop = used >= args.minutes
        if gen % 5 == 0 or stop:
            parts = exam(k4, champion, rivals, args.exam_games)
            if np.mean(parts) > best:  # beat the record twice, on different games
                again = np.mean(exam(k5, champion, rivals, args.exam_games * 2))
                if again > best:
                    best = again
                    save(out / "champion.npz", genes=np.asarray(champion))
            print(json.dumps(dict(gen=gen, minutes=round(used, 2), mean=round(float(fit.mean()), 1),
                                  champion=round(float(check.max()), 1), sigma=round(float(sigma.mean()), 4),
                                  exam=round(float(np.mean(parts)), 1), rivals=round(parts[0]),
                                  best=round(float(best), 1))), flush=True)
            save(out / "state.npz", pop=np.asarray(pop), sigma=np.asarray(sigma))
        if stop:
            break


if __name__ == "__main__":
    main()
