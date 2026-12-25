"""A hand-coded player that plans ahead, for the network to copy (imitate.py).

It keeps the same memory of the map as the network, then searches the next few
rounds for the route that earns the most: tiles that will be back by the time it
arrives, bombs that reach an enemy base or agent, and no cell where a bomb it can
see is about to go off. Past the end of the search it heads for the best target.

    python improved/teacher.py    # its score against the rivals and the trained styles
    python improved/teacher.py --tune 15 --rivals a.npz b.npz --out taste.json
"""

import argparse
import json
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import levels
import policy
import sim
from sim import BOMB, FUSE, MAP, N, STEPS, TEAMS

DEPTH, WIDTH = 12, 24  # rounds searched, routes kept each round


class Taste(NamedTuple):
    """What things are worth, in points."""
    recon: jax.Array | float = 1.0
    mission: jax.Array | float = 5.0
    resource: jax.Array | float = 7.0  # 2 points, and a third of a bomb
    base: jax.Array | float = 28.0  # one bomb on an enemy base
    prey: jax.Array | float = 6.0  # one bomb next to an enemy
    hurt: jax.Array | float = 22.0  # standing in a blast
    fade: jax.Array | float = 0.93  # how fast far targets lose value per round


class Mind(NamedTuple):
    """What search.py evolves on top. The teacher itself plays without it."""
    beyond: jax.Array  # extra worth of ending the search in each pose
    base: jax.Array  # multiplies the worth of a bomb on a base
    prey: jax.Array  # the same for a bomb near an enemy
    chase: jax.Array  # worth of a bomb where an enemy could walk to
    threat: jax.Array  # cost of a round spent where a seen enemy can bomb us


class Route(NamedTuple):
    pose: jax.Array  # cell * 4 + direction
    points: jax.Array
    taken: jax.Array  # tiles picked up on the way
    bombs: jax.Array
    left: jax.Array  # health left per enemy base
    aimed: jax.Array  # already bombed the enemy here
    first: jax.Array  # the move it started with


def _table():
    """Pose after each move from each pose. The walls are checked separately."""
    cell, face = np.divmod(np.arange(N * N * 4), 4)
    x, y = np.divmod(cell, N)
    out = []
    for way in (face, (face + 2) % 4):
        dx, dy = sim.MOVES[way].T
        u, v = np.clip(x + dx, 0, N - 1), np.clip(y + dy, 0, N - 1)
        out.append((u * N + v) * 4 + face)
    out += [cell * 4 + (face + 3) % 4, cell * 4 + (face + 1) % 4, cell * 4 + face, cell * 4 + face]
    return jnp.asarray(np.stack(out, 1))


NEXT = _table()
# Breakable walls count as closed here; policy.DIST knows the long way round.
_free = sim.open_moves(jnp.stack([MAP["right"], MAP["down"]]), jnp.arange(N * N))
_c, _f = jnp.divmod(jnp.arange(N * N * 4), 4)
# Averages over the cells an enemy could reach in the next three moves.
_close = policy.DIST.reshape(N * N, 4, N * N).min(1) <= 3
NEARBY = _close / _close.sum(1, keepdims=True)
OPEN = jnp.stack([_free[_c, _f], _free[_c, (_f + 2) % 4]] + [jnp.ones(N * N * 4, bool)] * 4, 1)


def jit(fn, static=()):
    """jax.jit, with the big map tables passed in as inputs.

    Left inside the program as constants they make it very slow to compile for a GPU."""
    import sys
    here = sys.modules[__name__]
    tables = [(policy, "DIST"), (policy, "REACH"), (here, "NEXT"), (here, "OPEN"), (here, "NEARBY")]

    @partial(jax.jit, static_argnums=tuple(i + 1 for i in static))
    def inner(values, *args):
        real = [getattr(m, n) for m, n in tables]
        for (m, n), v in zip(tables, values):
            setattr(m, n, v)
        try:
            return fn(*args)
        finally:
            for (m, n), v in zip(tables, real):
                setattr(m, n, v)

    return lambda *args: inner([getattr(m, n) for m, n in tables], *args)


# Keeps the GPU compiler from merging the steps on either side. Filling a big table
# and taking its maximum in one merged step takes it minutes to compile, and split in
# two it takes well under a second.
settle = jax.lax.optimization_barrier


def act(taste, me, o, m, think=None):
    """One move, and the memory to carry on."""
    seen = settle(policy.look(me, o, m))
    mind = think(me, o, seen) if think else Mind(0.0, 1.0, 1.0, 0.0, 0.0)
    t = o["step"]
    worth = jnp.stack([0.0, taste.recon, taste.mission, taste.resource])[MAP["kind"]]
    back = jnp.where(seen.gone < 0, 0, seen.gone + MAP["respawn"])  # when each tile returns
    view, face = o["view"], o["facing"]
    xy = jnp.stack([o["pos"] // N, o["pos"] % N]) + sim.CONE[face]
    cell = jnp.clip(xy[:, 0], 0, N - 1) * N + jnp.clip(xy[:, 1], 0, N - 1)
    # Only other agents' bombs hurt.
    fuse = jnp.where((view[:, 0] > 0) & (view[:, 18] > 0), jnp.round(view[:, 20]), -1)
    blast = policy.REACH[cell]
    at_base = policy.REACH[:, MAP["base"]]  # cells, bases
    near = policy.REACH @ (seen.prey * (jnp.arange(N * N) != o["pos"]))
    near = jnp.minimum(near, 1.5)
    near = settle(near)
    around = settle(NEARBY @ near) if think else near

    # What lies beyond the search: the best target, less the further away it is.
    d = policy.DIST  # poses, cells
    wait = jnp.maximum(back[None] - t - d, 0)
    fade = lambda rounds: jnp.exp(jnp.log(taste.fade) * rounds)
    pull = worth * fade(d + wait) * (d > 0)
    armed = jnp.where(o["bombs"] > 0, 1.0, 0.3)
    aim = settle(at_base * (seen.left > 0.01)).max(1) * taste.base * armed
    beyond = jnp.maximum(settle(pull).max(1), settle(aim * fade(d + 1)).max(1)) + mind.beyond
    blast, back, beyond = settle((blast, back, beyond))

    start = Route(
        jnp.full(WIDTH, o["pos"] * 4 + face), jnp.where(jnp.arange(WIDTH) == 0, 0.0, -jnp.inf),
        jnp.zeros((WIDTH, N * N), bool), jnp.full(WIDTH, o["bombs"]),
        jnp.tile(seen.left, (WIDTH, 1)), jnp.zeros(WIDTH, bool), jnp.full(WIDTH, -1))
    moves = jnp.arange(6)

    def deeper(r, k):
        pose = settle(NEXT[r.pose])  # routes, moves
        ok = jnp.where(k == 0, o["mask"][None], OPEN[r.pose])
        c = pose // 4
        got = (moves < 2) & ok & (t + k >= back[c]) & ~jnp.take_along_axis(r.taken, c, 1)
        here = r.pose // 4
        hit = at_base[here] & (r.left > 0.01)  # routes, bases
        foe = taste.prey * mind.prey * near[here] + mind.chase * around[here]
        gain = jnp.where(hit.any(1), taste.base * mind.base, 0) + foe * ~r.aimed * 0.9 ** k
        drop = (r.bombs > 0) & (t + k + FUSE + 1 < STEPS) & (gain > 0)
        ok = ok & ((moves != BOMB) | drop[:, None])
        hurt = settle(blast[:, c] & (fuse == k)[:, None, None]).sum(0)
        earned = got * worth[c] + (moves == BOMB) * gain[:, None]
        points = r.points[:, None] + 0.97 ** k * (earned - taste.hurt * hurt - mind.threat * near[c] * 0.8 ** k)
        points, got = settle((jnp.where(ok, points, -jnp.inf).reshape(-1), got))
        rank = points + 0.97 ** k * beyond[pose].reshape(-1)
        # Keep only the best route to each pose, or copies would fill the list.
        order = settle(jnp.argsort(-rank))
        p, u = settle((pose.reshape(-1)[order], points[order]))
        twin = jnp.tril((p[:, None] == p) & (jnp.abs(u[:, None] - u) < 1e-3), -1).any(1)
        pick = settle(order[jnp.argsort(settle(twin), stable=True)[:WIDTH]])
        i, a = pick // 6, pick % 6
        c, bomb = c.reshape(-1)[pick], a == BOMB
        new = Route(
            pose.reshape(-1)[pick], points[pick],
            r.taken[i].at[jnp.arange(WIDTH), c].max(got.reshape(-1)[pick]),
            r.bombs[i] - bomb, jnp.maximum(r.left[i] - 0.2 * bomb[:, None] * hit[i], 0),
            r.aimed[i] | bomb, jnp.where(k == 0, a, r.first[i]))
        return new, None

    r, _ = jax.lax.scan(deeper, start, jnp.arange(DEPTH))
    choice = r.first[jnp.argmax(r.points + 0.97 ** DEPTH * beyond[r.pose])]
    return choice, policy.remember(seen, o, m, choice)


def play(key, taste, foes, game, seat):
    """One game with the teacher in one seat. Returns its score and everyone's."""
    who = jnp.arange(TEAMS)
    kind = game.kind
    memory = jax.tree.map(lambda x: jnp.stack([x] * TEAMS), policy.new_memory())

    def round_(carry, key):
        s, memory, total = carry
        o = sim.observe(s)
        luck = jax.random.uniform(key, (TEAMS, 7))
        a_net, m_net = jax.vmap(policy.act)(foes, who, o, memory)
        a_rule, m_rule = jax.vmap(levels.scripted, (0, 0, 0, 0, 0, None, None))(
            jnp.maximum(kind - levels.SCRIPT, 0), who, o, memory, luck, seat, s.pos[seat])
        rule = kind >= levels.SCRIPT
        action = jnp.where(rule, a_rule, a_net)
        memory2 = jax.tree.map(
            lambda a, b: jnp.where(rule.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), m_rule, m_net)
        one = lambda tree: jax.tree.map(lambda x: x[seat], tree)
        mine, m_mine = act(taste, seat, one(o), one(memory))
        action = action.at[seat].set(mine)
        memory2 = jax.tree.map(lambda a, b: a.at[seat].set(b), memory2, m_mine)
        s, r = sim.step(s, action)
        return (s, memory2, total + r), None

    keys = jax.random.split(key, STEPS)
    (_, _, total), _ = jax.lax.scan(round_, (sim.reset(), memory, jnp.zeros(TEAMS)), keys)
    return total[seat], total


def score(key, taste, rivals, games, style=None):
    """Scores over many games against five rivals, or five of one style."""
    k1, k2 = jax.random.split(key)
    pick = jax.random.randint(k1, (games, TEAMS), 0, len(rivals))
    kind = levels.NETWORK if style is None else levels.SCRIPT + levels.STYLES.index(style)
    ones = jnp.ones(TEAMS, bool)
    game = levels.Setup(ones, ones, jnp.ones(4, bool), jnp.full(TEAMS, kind))
    one = lambda k, f, s: play(k, taste, rivals[f], game, s)
    return jit(jax.vmap(one))(jax.random.split(k2, games), pick, jnp.arange(games) % TEAMS)


def tune(minutes, foes, games, tries=24, seed=0):
    """Try small changes to what things are worth, and keep what scores more."""
    from time import time
    # Half the games against past agents, half against the four trained styles.
    styles = [i for i in range(levels.TRAINED) if i != levels.GANG]
    kind = np.full((games, TEAMS), levels.NETWORK)
    for g in range(games // 2):
        kind[g] = levels.SCRIPT + styles[g // TEAMS % len(styles)]
    ones = jnp.ones((games, TEAMS), bool)
    game = levels.Setup(ones, ones, jnp.ones((games, 4), bool), jnp.asarray(kind))
    seats = jnp.arange(games) % TEAMS

    @jit
    def trial(key, tastes):
        k1, k2 = jax.random.split(key)
        pick = jax.random.randint(k1, (games, TEAMS), 0, len(foes))
        keys = jax.random.split(k2, games)
        one = lambda w: jax.vmap(lambda k, f, g, s: play(k, Taste(*w), foes[f], g, s)[0])(keys, pick, game, seats)
        return jax.lax.map(one, tastes).mean(1)

    rng, best, spread, start, n = np.random.default_rng(seed), np.array(Taste(), np.float32), 0.35, time(), 0
    while time() - start < minutes * 60:
        far = np.concatenate([best[:-1], [1 - best[-1]]])  # the fade is changed by its gap to 1
        new = far * np.exp(spread * rng.normal(size=(tries, len(far))))
        new[0] = far
        new[:, -1] = 1 - np.clip(new[:, -1], 0.005, 0.5)
        v = np.asarray(trial(jax.random.key(1000 + n), jnp.asarray(new, jnp.float32)))
        top = np.argsort(-v)[: tries // 4]
        gaps = np.concatenate([new[top, :-1], 1 - new[top, -1:]], 1)
        mean = np.exp(np.log(gaps).mean(0))
        best = np.concatenate([mean[:-1], [1 - mean[-1]]]).astype(np.float32)
        spread, n = max(spread * 0.93, 0.05), n + 1
        print(f"{(time() - start) / 60:5.1f} min  centre {v[0]:6.1f}  top {v[top].mean():6.1f} ", np.round(best, 2), flush=True)
    return Taste(*map(float, best))


def load(path):
    return Taste(**json.loads(open(path).read())) if path else Taste()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=480)
    ap.add_argument("--rivals", nargs="*", help="agents to play instead of rivals.npz")
    ap.add_argument("--taste", help="file written by --tune")
    ap.add_argument("--tune", type=float, help="minutes to spend tuning, against --rivals")
    ap.add_argument("--out", default="taste.json")
    args = ap.parse_args()
    from evolve import RIVALS
    names = args.rivals or [RIVALS]
    rivals = jnp.concatenate([policy.grow(jnp.atleast_2d(np.load(p)["genes"])) for p in names])
    taste = load(args.taste)
    if args.tune:
        taste = tune(args.tune, rivals, args.games)
        with open(args.out, "w") as f:
            json.dump(taste._asdict(), f)
        rivals = policy.grow(jnp.asarray(np.load(RIVALS)["genes"]))
    for style in [None] + [s for s in levels.STYLES[:levels.TRAINED] if s != "gang"]:
        v, total = map(np.asarray, score(jax.random.key(1), taste, rivals, args.games, style))
        others = (total.sum(1) - v).mean() / (TEAMS - 1)
        print(f"{style or 'rivals':12s} {v.mean():7.1f} +/- {v.std() / len(v) ** 0.5:4.1f}   opponents {others:7.1f}", flush=True)
