"""Training levels, from bombing one base up to full games against varied enemies.

    0  base     one enemy base and nobody else
    1  guard    the same, with a camper defending it
    2  duel     one opponent
    3  pair     two opponents
    4  full     five past champions or random movers, as in evolve.py
    5  styles   five opponents that each play a set strategy, sometimes as a gang

Once a level is learned the earlier ones stay in the mix, so they are not
forgotten. The styles listed in HELD_OUT are never trained against.

    python improved/levels.py champion.npz    # score an agent on every level
"""

import argparse
import json
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import policy
import sim
from sim import BOMB, FUSE, MAP, N, STEPS, TEAMS

LEVELS = ["base", "guard", "duel", "pair", "full", "styles"]
FOES = jnp.array([0, 1, 1, 2, 5, 5])

# What each style wants. Values are divided by the distance to the cell.
#            recon mission resource base prey  leash dodge  bombs kept  gang  weakest
_STYLES = {
    "collector": (1.0, 5.0, 2.0, 0.0, 0.0, 99, 1, 99, 0, 0),
    "rusher": (0.0, 0.0, 2.0, 40.0, 0.0, 99, 1, 99, 0, 0),
    "hunter": (0.3, 1.5, 2.0, 0.0, 30.0, 99, 1, 0, 0, 0),
    "camper": (1.0, 5.0, 2.0, 0.0, 20.0, 5, 1, 0, 0, 0),
    "gang": (0.0, 0.5, 2.0, 40.0, 20.0, 99, 1, 0, 1, 0),
    # never trained against
    "allround": (1.0, 5.0, 3.0, 20.0, 5.0, 99, 1, 4, 0, 0),
    "reckless": (0.0, 0.0, 1.0, 40.0, 10.0, 99, 0, 0, 0, 0),
    "vulture": (1.0, 5.0, 2.0, 25.0, 0.0, 99, 1, 99, 0, 1),
}
STYLES = list(_STYLES)
HELD_OUT = ["allround", "reckless", "vulture"]
TRAINED = len(STYLES) - len(HELD_OUT)
GANG = STYLES.index("gang")
TABLE = jnp.array(list(_STYLES.values()), jnp.float32)
NETWORK, RANDOM, SCRIPT = 0, 1, 2  # seat kinds; a script plays style kind - 2

_x, _y = np.divmod(np.arange(N * N), N)
APART = jnp.asarray(np.maximum(abs(_x[:, None] - _x), abs(_y[:, None] - _y)))
WORTH = MAP["kind"]


def scripted(style, me, o, m, luck, seat, seat_pos):
    """One move of a rule-based opponent. A gang is told where the learner is."""
    w = TABLE[style]
    leash, dodge, keep, gang, weakest = w[5], w[6] > 0, w[7], w[8] > 0, w[9]
    seen = policy.look(me, o, m)
    pos, bombs, cells = o["pos"], o["bombs"], jnp.arange(N * N)
    left = jnp.where(gang, seen.left * (jnp.arange(TEAMS) == seat), seen.left)
    prey = jnp.where(gang, (cells == seat_pos) * 1.0, seen.prey)
    pull = left > 0
    pull = pull * (1 + weakest * 3 * (1 - seen.base_hp))
    in_reach = policy.REACH[pos]

    tiles = jnp.where(cells == pos, 0.0, jnp.append(0.0, w[:3])[WORTH] * (seen.ready >= 1))
    aim = (policy.REACH[:, MAP["base"]] * pull).max(1) * w[3] * (bombs > 0)
    value = tiles + aim + prey * w[4] * (bombs > 0)
    value = value * (APART[MAP["base"][me]] <= leash)
    d = policy.DIST[pos * 4 + o["facing"]]
    goal = jnp.where(value.max() > 0, jnp.argmax(value / (2 + d)), MAP["base"][me])
    # Leave any cell a visible bomb can reach, for the nearest one it cannot.
    flee = dodge & (seen.heat[pos] > 0)
    goal = jnp.where(flee, jnp.argmin(jnp.where(seen.heat > 0, 999.0, d)), goal)

    after, turn = policy.poses(o)
    cost = policy.DIST[after * 4 + turn, goal] + 99.0 * dodge * seen.danger[after]
    legal = o["mask"] & (jnp.arange(6) != BOMB)
    move = jnp.argmin(jnp.where(legal, cost + 0.01 * luck[:6], jnp.inf))
    # Now and then a random step, so two agents never block each other for good.
    stray = jnp.argmax(jnp.where(legal, luck[:6], -1))
    move = jnp.where((luck[6] < 0.08) & ~flee, stray, move)

    lands = o["step"] + FUSE + 1 < STEPS
    already = (policy.REACH[m.mine] & seen.live[:, None]).any(0)
    at_base = (in_reach[MAP["base"]] * left).max() > 0
    at_foe = (in_reach & (prey > 0.99) & ~already).any()
    drop = (at_base & (w[3] > 0)) | (at_foe & (w[4] > 0) & (bombs > keep))
    choice = jnp.where(drop & lands & o["mask"][BOMB] & ~flee, BOMB, move)
    return choice, policy.remember(seen, o, m, choice)


class Setup(NamedTuple):
    agents: jax.Array  # who is on the map
    bases: jax.Array
    tiles: jax.Array  # tile kinds in play
    kind: jax.Array  # how each other seat plays


def setup(key, level, seat, low=0, high=TRAINED):
    """A random game on one level. Styles come from STYLES[low:high]."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    me = jnp.arange(TEAMS) == seat
    order = jnp.argsort(jnp.where(me, -1.0, jax.random.uniform(k1, (TEAMS,))))
    rank = jnp.zeros(TEAMS, jnp.int32).at[order].set(jnp.arange(TEAMS))  # the learner is 0
    agents = rank <= FOES[level]
    bases = jnp.where(level == 0, rank <= 1, agents)
    tiles = jnp.where(level <= 1, jnp.arange(4) == 3, True)  # only bombs to pick up at first
    style = SCRIPT + jax.random.randint(k2, (TEAMS,), low, high)
    # In a third of the style games two or three opponents gang up on the learner.
    ganged = (jax.random.uniform(k3) < 1 / 3) & (rank <= jax.random.randint(k4, (), 2, 4))
    style = jnp.where(ganged & (low == 0), SCRIPT + GANG, style)
    easy = jnp.where(jax.random.uniform(k5) < 0.3, RANDOM, NETWORK)
    mixed = jax.random.randint(k5, (TEAMS,), 0, 3)  # network, random or script
    mixed = jnp.where(mixed == SCRIPT, style, mixed)
    kind = jnp.select(
        [level <= 1, level <= 3, level == 4],
        [jnp.full(TEAMS, SCRIPT + STYLES.index("camper")), mixed, jnp.full(TEAMS, easy)], style)
    return Setup(agents, bases, tiles, kind)


def play(key, genes, foes, game, seat):
    """One game on a level. Returns the learner's score and everyone's."""
    genes = foes.at[seat].set(genes)
    who = jnp.arange(TEAMS)
    kind = jnp.where(who == seat, NETWORK, game.kind)
    memory = jax.tree.map(lambda x: jnp.stack([x] * TEAMS), policy.new_memory())
    start = sim.reset(game.agents, game.bases, game.tiles)

    def round_(carry, key):
        s, memory, total = carry
        o = sim.observe(s)
        luck = jax.random.uniform(key, (TEAMS, 7))
        a_net, m_net = jax.vmap(policy.act)(genes, who, o, memory)
        a_rule, m_rule = jax.vmap(scripted, (0, 0, 0, 0, 0, None, None))(
            jnp.maximum(kind - SCRIPT, 0), who, o, memory, luck, seat, s.pos[seat])
        a_rand = jnp.argmax(jnp.where(o["mask"], luck[:, :6], -1), -1)
        action = jnp.select([kind == NETWORK, kind == RANDOM], [a_net, a_rand], a_rule)
        rule = kind >= SCRIPT
        memory = jax.tree.map(
            lambda a, b: jnp.where(rule.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), m_rule, m_net)
        s, r = sim.step(s, action)
        return (s, memory, total + r), None

    (_, _, total), _ = jax.lax.scan(
        round_, (start, memory, jnp.zeros(TEAMS)), jax.random.split(key, STEPS))
    return total[seat], total


def mix(stage):
    """How often each level is played: half the newest, half all the earlier ones."""
    p = np.zeros(len(LEVELS))
    if stage >= len(LEVELS):  # every level learned
        return np.array([0.04, 0.06, 0.1, 0.1, 0.35, 0.35])
    p[:stage] = 0.5 / max(stage, 1)
    p[stage] = 1 - p.sum()
    return p


@partial(jax.jit, static_argnames="games")
def evaluate(key, pop, league, league_size, games, weights):
    """Mean score of each individual. Everyone gets the same games."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    pick = jax.random.randint(k1, (games, TEAMS), 0, league_size)
    seats = jnp.arange(games) % TEAMS
    # Deal the levels out evenly, so every generation sees the intended mix.
    spread = (jax.random.permutation(k2, games) + 0.5) / games
    level = jnp.minimum((spread[:, None] > jnp.cumsum(weights)).sum(1), len(LEVELS) - 1)
    game = jax.vmap(setup)(jax.random.split(k3, games), level, seats)
    keys = jax.random.split(k4, games)
    one = lambda g: jax.vmap(lambda k, f, s, i: play(k, g, league[f], s, i)[0])(keys, pick, game, seats)
    return jax.vmap(one)(pop).mean(1)


@partial(jax.jit, static_argnames=("games", "low", "high"))
def score(key, genes, league, size, games, level, low=0, high=TRAINED):
    """Scores of one agent over many games on one level."""
    k1, k2, k3 = jax.random.split(key, 3)
    pick = jax.random.randint(k1, (games, TEAMS), 0, size)
    seats = jnp.arange(games) % TEAMS
    game = jax.vmap(lambda k, s: setup(k, level, s, low, high))(jax.random.split(k2, games), seats)
    keys = jax.random.split(k3, games)
    return jax.vmap(lambda k, f, s, i: play(k, genes, league[f], s, i))(keys, pick, game, seats)


def report(genes, rivals, games=480):
    """Mean score and standard error on each level and against each style."""
    out = {}
    size = len(genes)
    rivals = policy.grow(rivals) if size == policy.BIG_GENES else rivals
    for i, name in enumerate(LEVELS):
        v = np.asarray(score(jax.random.key(1), genes, rivals, len(rivals), games, i)[0])
        out[name] = [float(v.mean()), float(v.std() / games ** 0.5)]
    for i, name in enumerate(STYLES):
        if i == GANG:
            continue  # part of the styles level
        v, total = score(jax.random.key(2), genes, rivals, len(rivals), games, 5, i, i + 1)
        others = (np.asarray(total).sum(1) - np.asarray(v)) / (TEAMS - 1)
        label = f"five {name}s" + (" (never trained against)" if name in HELD_OUT else "")
        v = np.asarray(v)
        out[label] = [float(v.mean()), float(v.std() / games ** 0.5), float(others.mean())]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--games", type=int, default=480)
    args = ap.parse_args()
    from evolve import RIVALS
    for path in args.agents:
        print(path)
        for k, v in report(jnp.asarray(np.load(path)["genes"]), jnp.asarray(np.load(RIVALS)["genes"]), args.games).items():
            print(f"  {k:42s} {v[0]:7.1f} +/- {v[1]:4.1f}" + (f"   opponents {v[2]:7.1f}" if len(v) > 2 else ""))
