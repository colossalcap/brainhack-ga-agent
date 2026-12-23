"""The BrainHack Novice game rewritten in JAX, so thousands of games run at once.

The rules follow til_environment. test_sim.py plays the same moves in both and
compares every observation and reward.
"""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

N, TEAMS, STEPS = 16, 6, 200
FORWARD, BACKWARD, LEFT, RIGHT, STAY, BOMB = range(6)
AGENT_HP, BASE_HP, DAMAGE = 60.0, 100.0, 20.0
KILL, DESTROY = 15.0, 50.0
FREEZE, FUSE, SLOTS = 3, 4, 6
BOMB_COST, BASE_INCOME, RESOURCE_INCOME = 15, 1, 5  # tenths of a resource

_m = np.load(Path(__file__).with_name("map.npz"))
MAP = {k: jnp.asarray(_m[k]) for k in _m.files}
TILE_REWARD = jnp.array([0.0, 1.0, 5.0, 2.0])  # none, recon, mission, resource
MOVES = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])


def _line(tx, ty):
    """Cells crossed by a straight line from the origin to (tx, ty)."""
    nx, ny, sx, sy = abs(tx), abs(ty), np.sign(tx), np.sign(ty)
    x = y = ix = iy = 0
    path = [(0, 0)]
    while ix < nx or iy < ny:
        a, b = (1 + 2 * ix) * ny, (1 + 2 * iy) * nx
        if a <= b:
            x, ix = x + sx, ix + 1
        if a >= b:
            y, iy = y + sy, iy + 1
        path.append((x, y))
    return path


def _sight_table(targets):
    """For each target, the wall edges that can block the line to it.

    Edge = (dx, dy, axis): axis 0 is the wall right of a cell, 1 the wall below.
    A step is blocked when (e0 or e1) and (e2 or e3).
    """
    rows = []
    for tx, ty in targets:
        steps = []
        path = _line(tx, ty)
        for (x, y), (u, v) in zip(path, path[1:]):
            h = lambda yy: (min(x, u), yy, 0)
            w = lambda xx: (xx, min(y, v), 1)
            if x != u and y != v:
                steps.append([h(y), w(u), w(x), h(v)])
            else:
                e = h(y) if x != u else w(x)
                steps.append([e] * 4)
        rows.append(steps)
    depth = max(map(len, rows))
    table = np.zeros((len(rows), depth, 4, 3), np.int32)
    used = np.zeros((len(rows), depth), bool)
    for i, steps in enumerate(rows):
        for j, s in enumerate(steps):
            table[i, j], used[i, j] = s, True
    return jnp.asarray(table), jnp.asarray(used)


def _cone(d):
    out = []
    for i in range(7):
        for j in range(5):
            a, b = i - 2, j - 2
            out.append([(a, b), (-b, a), (-a, -b), (b, -a)][d])
    return out


CONE = jnp.asarray(np.array([_cone(d) for d in range(4)]))  # 4, 35, 2
_tables = [_sight_table(_cone(d)) for d in range(4)]
CONE_EDGES = jnp.stack([t[0] for t in _tables])
CONE_USED = jnp.stack([t[1] for t in _tables])
BLAST = np.array([(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)])
BLAST_EDGES, BLAST_USED = _sight_table(BLAST)


def sight(walls, x, y, offsets, edges, used):
    """Which offset cells have a clear line from (x, y)."""
    ex = jnp.clip(x + edges[..., 0], 0, N - 1)
    ey = jnp.clip(y + edges[..., 1], 0, N - 1)
    hit = walls[edges[..., 2], ex, ey]
    blocked = (hit[..., 0] | hit[..., 1]) & (hit[..., 2] | hit[..., 3]) & used
    tx, ty = x + offsets[:, 0], y + offsets[:, 1]
    inside = (tx >= 0) & (tx < N) & (ty >= 0) & (ty < N)
    return inside & ~blocked.any(-1), jnp.clip(tx, 0, N - 1), jnp.clip(ty, 0, N - 1)


class State(NamedTuple):
    pos: jax.Array
    facing: jax.Array
    hp: jax.Array
    frozen: jax.Array
    bombs: jax.Array
    pool: jax.Array
    base_hp: jax.Array
    walls: jax.Array  # 2, 16, 16: right of cell, below cell
    tile: jax.Array  # collectible present
    respawn: jax.Array
    bomb_pos: jax.Array  # 6 agents, 6 slots
    bomb_fuse: jax.Array  # rounds left plus one, 0 when there is no bomb
    step: jax.Array


def reset(agents=None, bases=None, tiles=None):
    """The start of a game. Training levels can leave out agents, bases or tiles."""
    agents = jnp.ones(TEAMS, bool) if agents is None else agents
    bases = jnp.ones(TEAMS, bool) if bases is None else bases
    tiles = jnp.ones(4, bool) if tiles is None else tiles
    return State(
        # An agent that is left out stands off the map and stays frozen.
        pos=jnp.where(agents, MAP["start"], N * N * 4).astype(jnp.int32),
        facing=MAP["facing"].astype(jnp.int32),
        hp=jnp.full(TEAMS, AGENT_HP),
        frozen=jnp.where(agents, 0, 10 * STEPS).astype(jnp.int32),
        bombs=jnp.full(TEAMS, 3),
        pool=jnp.zeros(TEAMS, jnp.int32),
        base_hp=jnp.where(bases, BASE_HP, 0.0),
        walls=jnp.stack([MAP["right"], MAP["down"]]),
        tile=(MAP["kind"] > 0) & tiles[MAP["kind"]],
        respawn=jnp.zeros(N * N, jnp.int32),
        bomb_pos=jnp.zeros((TEAMS, SLOTS), jnp.int32),
        bomb_fuse=jnp.zeros((TEAMS, SLOTS), jnp.int32),
        step=jnp.int32(0),
    )


SOFT = jnp.stack([MAP["right_soft"], MAP["down_soft"]])


def open_moves(walls, pos):
    """Whether each of the four directions is free of walls, per position."""
    x, y = pos // N, pos % N
    return jnp.stack(
        [
            (x < N - 1) & ~walls[0, x, y],
            (y < N - 1) & ~walls[1, x, y],
            (x > 0) & ~walls[0, jnp.maximum(x - 1, 0), y],
            (y > 0) & ~walls[1, x, jnp.maximum(y - 1, 0)],
        ],
        -1,
    )


def action_mask(s):
    free = open_moves(s.walls, s.pos)
    i = jnp.arange(TEAMS)
    yes = jnp.ones(TEAMS, bool)
    m = jnp.stack(
        [free[i, s.facing], free[i, (s.facing + 2) % 4], yes, yes, yes, s.bombs > 0], -1
    )
    return jnp.where((s.frozen > 0)[:, None], jnp.arange(6) == STAY, m)


def observe(s):
    """Same viewcone and numbers as the original game, for all six agents."""
    walls = s.walls
    left = jnp.pad(walls[0], ((1, 0), (0, 0)), constant_values=True)[:-1]
    up = jnp.pad(walls[1], ((0, 0), (1, 0)), constant_values=True)[:, :-1]
    edge = jnp.stack([walls[0], walls[1], left, up], -1)
    soft_now = SOFT & walls
    s_left = jnp.pad(soft_now[0], ((1, 0), (0, 0)))[:-1]
    s_up = jnp.pad(soft_now[1], ((0, 0), (1, 0)))[:, :-1]
    soft = jnp.stack([soft_now[0], soft_now[1], s_left, s_up], -1)
    kind = jnp.where(s.tile, MAP["kind"], 0).reshape(N, N)
    tiles = jnp.stack([kind == 0, kind == 1, kind == 2, kind == 3], -1)

    def one(i):
        x, y, d = s.pos[i] // N, s.pos[i] % N, s.facing[i]
        see, tx, ty = sight(walls, x, y, CONE[d], CONE_EDGES[d], CONE_USED[d])
        cell = tx * N + ty
        mine = jnp.arange(TEAMS) == i
        at_agent = cell[:, None] == s.pos
        alive = s.base_hp > 0
        at_base = (cell[:, None] == MAP["base"]) & alive
        at_bomb = (cell[:, None, None] == s.bomb_pos) & (s.bomb_fuse > 0)
        fuse = jnp.where(at_bomb, s.bomb_fuse - 1, 0).max(-1)
        at_bomb = at_bomb.any(-1)
        a, e = lambda q: (q & mine).any(-1), lambda q: (q & ~mine).any(-1)
        va = lambda q, v: jnp.where(q & mine, v, 0).max(-1)
        ve = lambda q, v: jnp.where(q & ~mine, v, 0).max(-1)
        cols = [
            jnp.ones((35, 1)), edge[tx, ty], tiles[tx, ty],
            jnp.stack([a(at_agent), e(at_agent), a(at_base), e(at_base)], -1),
            soft[tx, ty],
            jnp.stack([a(at_bomb), e(at_bomb), va(at_bomb, fuse), ve(at_bomb, fuse)], -1),
            jnp.stack([
                va(at_agent, s.hp / AGENT_HP), ve(at_agent, s.hp / AGENT_HP),
                va(at_base, s.base_hp / BASE_HP), ve(at_base, s.base_hp / BASE_HP)], -1),
        ]
        return jnp.concatenate([c.astype(jnp.float32) for c in cols], -1) * see[:, None]

    return {
        "view": jax.vmap(one)(jnp.arange(TEAMS)),  # 6, 35, 25
        "pos": s.pos,
        "facing": s.facing,
        "hp": s.hp,
        "frozen": s.frozen,
        "bombs": s.bombs,
        "pool": s.pool,
        "mask": action_mask(s),
        "step": jnp.full(TEAMS, s.step),
    }


def step(s, action):
    """Play one round. Returns the new state and each agent's reward."""
    who = jnp.arange(TEAMS)
    reward = jnp.zeros(TEAMS)
    action = jnp.where(action_mask(s)[who, action], action, STAY)

    # 1. Place bombs.
    placed = action == BOMB
    slot = s.step % SLOTS
    bombs = s.bombs - placed
    bomb_pos = s.bomb_pos.at[:, slot].set(s.pos)
    bomb_fuse = s.bomb_fuse.at[:, slot].set(jnp.where(placed, FUSE + 2, 0))

    # 2. Move, one agent after another.
    facing = (s.facing + 3 * (action == LEFT) + (action == RIGHT)) % 4
    pos, tile, respawn, pool = s.pos, s.tile, s.respawn, s.pool
    way = jnp.where(action == FORWARD, s.facing, (s.facing + 2) % 4)
    delta = jnp.asarray(MOVES @ np.array([N, 1]))[way]
    for i in range(TEAMS):
        goal = pos[i] + delta[i]
        taken = ((pos == goal) & (who != i)).any()
        go = (action[i] <= BACKWARD) & ~taken
        got = go & tile[goal]
        k = jnp.where(got, MAP["kind"][goal], 0)
        pos = pos.at[i].set(jnp.where(go, goal, pos[i]))
        reward = reward.at[i].add(TILE_REWARD[k])
        pool = pool.at[i].add(RESOURCE_INCOME * (k == 3))
        respawn = respawn.at[goal].set(jnp.where(got, MAP["respawn"][goal], respawn[goal]))
        tile = tile.at[goal].set(jnp.where(got, False, tile[goal]))

    # 3. Explode. Bombs placed on the same round go off together, one by one.
    due = (s.step + 1) % SLOTS  # the slot filled five rounds ago
    old_pos, booms = bomb_pos[:, due], bomb_fuse[:, due] == 1
    walls = s.walls
    hits = []
    for i in range(TEAMS):
        x, y = old_pos[i] // N, old_pos[i] % N
        see, tx, ty = sight(walls, x, y, jnp.asarray(BLAST), BLAST_EDGES, BLAST_USED)
        see = see & booms[i]
        reach = jnp.zeros((N, N), bool).at[tx, ty].max(see)
        hits.append(reach.reshape(-1))
        right_n = jnp.pad(reach, ((0, 1), (0, 0)))[1:]
        down_n = jnp.pad(reach, ((0, 0), (0, 1)))[:, 1:]
        gone = SOFT & jnp.stack([reach | right_n, reach | down_n])
        walls = walls & ~gone
    hits = jnp.stack(hits)
    enemy = ~jnp.eye(TEAMS, dtype=bool)

    def damage(hp, cells, open_):
        on = hits[:, cells] & enemy & open_  # attacker, defender
        raw = jnp.where(on, DAMAGE, 0.0)
        before = jnp.cumsum(raw, 0) - raw
        dealt = jnp.clip(hp - before, 0, raw)
        return dealt, hp - dealt.sum(0)

    dealt, hp = damage(s.hp, pos, s.frozen == 0)
    killed = (dealt.sum(0) > 0) & (hp <= 0)
    dealt_b, base_hp = damage(s.base_hp, MAP["base"], s.base_hp > 0)
    fell = (dealt_b.sum(0) > 0) & (base_hp <= 0)
    share = lambda d: (d > 0) / jnp.maximum((d > 0).sum(0), 1)
    reward = (
        reward + dealt.sum(1) - dealt.sum(0) + dealt_b.sum(1) - dealt_b.sum(0)
        + KILL * (share(dealt) * killed).sum(1)
        + DESTROY * (share(dealt_b) * fell).sum(1) - DESTROY * fell
    )

    # 4. Upkeep.
    frozen = jnp.where(killed, FREEZE, s.frozen)
    thaw = frozen == 1
    frozen = jnp.maximum(frozen - 1, 0)
    hp = jnp.where(thaw, AGENT_HP, hp)
    pool = pool + BASE_INCOME
    earned = pool // BOMB_COST
    waiting = respawn > 0
    respawn = jnp.maximum(respawn - 1, 0)
    return (
        State(
            pos, facing, hp, frozen, bombs + earned, pool - earned * BOMB_COST, base_hp,
            walls, tile | (waiting & (respawn == 0)), respawn, bomb_pos,
            jnp.maximum(bomb_fuse - 1, 0), s.step + 1,
        ),
        reward,
    )
