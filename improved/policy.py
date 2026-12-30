"""The improved agent: a small evolved network with a memory of the map.

The hackathon network saw only the last two views. This one remembers which
tiles it has seen taken, when they come back, and how damaged each enemy base
is. One small network scores every cell on the map. Each action is then judged
by how close it brings the agent to the cells that score well.

The agent only uses what the competition gave it: its own observation and the
Novice map, which was the same every game.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sim import BLAST, BLAST_EDGES, BLAST_USED, BOMB, CONE, FUSE, MAP, MOVES, N, STEPS, TEAMS, sight

CELL_IN, ACT_REST = 13, 22  # inputs per cell, inputs per action besides the heads


def layout(heads, cell_hid, act_hid):
    act_in = ACT_REST + heads
    return [
        (CELL_IN, cell_hid), (cell_hid,), (cell_hid, heads), (heads,), (heads,),
        (act_in, act_hid), (act_hid,), (act_hid,), (act_in,),
    ]


count = lambda shapes: sum(int(np.prod(s)) for s in shapes)
SMALL, BIG = layout(4, 12, 16), layout(8, 48, 64)
GENES, BIG_GENES = count(SMALL), count(BIG)
LAYOUTS = {GENES: SMALL, BIG_GENES: BIG}

DIST = MAP["dist"].astype(jnp.float32)
KIND = MAP["kind"]


def _reach(walls):
    c = jnp.arange(N * N)

    def one(p):
        see, x, y = sight(walls, p // N, p % N, jnp.asarray(BLAST), BLAST_EDGES, BLAST_USED)
        return jnp.zeros(N * N, bool).at[x * N + y].max(see)

    return jax.vmap(one)(c)


# Which cells a bomb reaches once the breakable walls are gone.
REACH = _reach(jnp.stack([MAP["right"] & ~MAP["right_soft"], MAP["down"] & ~MAP["down_soft"]]))


class Memory(NamedTuple):
    gone: jax.Array  # step when a tile was last seen empty, -1 if thought present
    foe: jax.Array  # step when an enemy was last seen on each cell
    base_hp: jax.Array  # last known health of each base, 0 to 1
    mine: jax.Array  # own recent bombs: cell per slot
    lit: jax.Array  # own recent bombs: step they explode


class Seen(NamedTuple):
    gone: jax.Array
    foe: jax.Array
    base_hp: jax.Array
    ready: jax.Array  # how likely each tile is back, 0 to 1
    live: jax.Array  # which of its own bombs have not gone off yet
    left: jax.Array  # health left per enemy base after those bombs, 0 to 1
    target: jax.Array  # the same, on the map
    prey: jax.Array  # where enemies were seen, fading with time
    danger: jax.Array  # cells about to be hit
    heat: jax.Array  # cells that will be hit, higher when sooner


def new_memory():
    return Memory(
        jnp.full(N * N, -1, jnp.int32), jnp.full(N * N, -99, jnp.int32), jnp.ones(TEAMS),
        jnp.zeros(6, jnp.int32), jnp.full(6, -1, jnp.int32),
    )


def new_memories():
    """An empty memory for every seat."""
    return jax.tree.map(lambda x: jnp.stack([x] * TEAMS), new_memory())


def pick(where, a, b):
    """Take each seat's part of `a` where the condition holds, and of `b` elsewhere."""
    return jax.tree.map(lambda x, y: jnp.where(where.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)


def load(path):
    """The genes in a saved file. Some agents are stored in half precision."""
    with np.load(path) as saved:
        return jnp.asarray(saved["genes"], jnp.float32)


def load_all(paths):
    """The agents in several files, all as big networks."""
    return jnp.concatenate([grow(jnp.atleast_2d(load(p))) for p in paths])


def unpack(genes):
    """Split a flat list of genes into layers. Its length says which network it is."""
    out, i = [], 0
    for shape in LAYOUTS[genes.shape[-1]]:
        size = int(np.prod(shape))
        out.append(genes[..., i:i + size].reshape(genes.shape[:-1] + shape))
        i += size
    return out


def grow(genes):
    """The same small network written as a big one. It plays identically."""
    if genes.shape[-1] == BIG_GENES:
        return genes
    w1, b1, w2, b2, decay, v1, c1, v2, skip = unpack(jnp.asarray(genes))
    h, lead = b2.shape[-1], genes.shape[:-1]
    heads = BIG[3][0]

    def widen(x):  # the new heads sit between the old ones and the other inputs, axis -1
        gap = jnp.zeros(x.shape[:-1] + (heads - h,))
        return jnp.concatenate([x[..., :6 + h], gap, x[..., 6 + h:]], -1)

    parts = [w1, b1, w2, b2, decay, jnp.swapaxes(widen(jnp.swapaxes(v1, -1, -2)), -1, -2), c1, v2, widen(skip)]
    out = []
    for x, shape in zip(parts, BIG):
        pad = [(0, 0)] * len(lead) + [(0, b - a) for a, b in zip(x.shape[len(lead):], shape)]
        out.append(jnp.pad(x, pad).reshape(lead + (-1,)))
    return jnp.concatenate(out, -1)


def look(me, o, m):
    """Update the memory from the current view and work out what is where."""
    t, pos, facing = o["step"], o["pos"], o["facing"]
    view = o["view"]
    xy = jnp.stack([pos // N, pos % N]) + CONE[facing]
    seen = view[:, 0] > 0
    cell = jnp.clip(xy[:, 0], 0, N - 1) * N + jnp.clip(xy[:, 1], 0, N - 1)
    put = lambda v: jnp.zeros(N * N).at[cell].max(jnp.where(seen, v, 0.0))
    vis = put(jnp.ones(35)) > 0
    empty = put(view[:, 5]) > 0
    foe_now = put(view[:, 10]) > 0
    gone = jnp.where(vis, jnp.where(empty, jnp.where(m.gone < 0, t, m.gone), -1), m.gone)
    foe = jnp.where(vis, jnp.where(foe_now, t, -99), m.foe)
    base = MAP["base"]
    base_hp = jnp.where(vis[base], (put(view[:, 23]) + put(view[:, 24]))[base], m.base_hp)

    # Tiles come back a fixed number of steps after they are taken.
    ready = jnp.where(gone < 0, 1.0, jnp.clip((t - gone) / MAP["respawn"], 0, 1))
    live = m.lit > t
    enemy = jnp.arange(TEAMS) != me
    pending = (REACH[m.mine][:, base] & live[:, None]).sum(0) * 0.2
    left = jnp.where(enemy, jnp.maximum(base_hp - pending, 0), 0.0)
    target = jnp.zeros(N * N).at[base].set(left)
    prey = jnp.where(foe >= 0, jnp.exp(-(t - foe) / 4.0), 0.0)
    boom, fuse = view[:, 18] > 0, view[:, 20]
    blast = REACH[cell]  # visible cells, cells
    danger = (blast & (boom & (fuse <= 1))[:, None]).any(0)  # about to explode
    heat = (blast * (boom * jnp.exp(-fuse / 2.0))[:, None]).max(0)
    return Seen(gone, foe, base_hp, ready, live, left, target, prey, danger, heat)


def poses(o):
    """Cell and direction after each action: forward, backward, left, right, stay, bomb."""
    pos, facing, ok = o["pos"], o["facing"], o["mask"]
    step = jnp.asarray(MOVES @ np.array([N, 1]))
    after = jnp.stack(
        [
            jnp.where(ok[0], pos + step[facing], pos),
            jnp.where(ok[1], pos + step[(facing + 2) % 4], pos),
            pos, pos, pos, pos,
        ]
    )
    return after, jnp.stack([facing, facing, (facing + 3) % 4, (facing + 1) % 4, facing, facing])


def remember(seen, o, m, choice):
    """The memory to carry into the next round, with any bomb just placed."""
    k = o["step"] % 6
    bombed = (choice == BOMB) & (o["bombs"] > 0) & (o["frozen"] == 0)
    return Memory(
        seen.gone, seen.foe, seen.base_hp, m.mine.at[k].set(o["pos"]),
        m.lit.at[k].set(jnp.where(bombed, o["step"] + FUSE + 1, -1)),
    )


def judge(genes, me, o, m):
    """Score every action. `me` is the agent's team number, `o` its observation."""
    w1, b1, w2, b2, decay, v1, c1, v2, skip = unpack(genes)
    t, pos, ok = o["step"], o["pos"], o["mask"]
    seen = look(me, o, m)
    gone, ready, live, left, target = seen.gone, seen.ready, seen.live, seen.left, seen.target
    prey, danger, heat = seen.prey, seen.danger, seen.heat
    stock = jnp.minimum(o["bombs"], 10) / 5.0
    clock = 1.0 - t / STEPS
    near_target = (REACH[:, MAP["base"]] * left).max(1)

    f = jnp.stack(
        [
            (KIND == 1) * ready, (KIND == 2) * ready, (KIND == 3) * ready, gone < 0,
            target, near_target, near_target * stock, prey, prey * stock, heat,
            jnp.full(N * N, stock), jnp.full(N * N, clock),
            jnp.arange(N * N) == pos,
        ],
        -1,
    ).astype(jnp.float32)
    worth = jnp.tanh(f @ w1 + b1) @ w2 + b2  # cells, heads

    after, turn = poses(o)
    d = DIST[after * 4 + turn]  # actions, cells
    rate = 0.05 + jax.nn.softplus(decay)
    pull = jnp.stack([(jnp.exp(-rate[h] * d) * worth[:, h]).sum(1) for h in range(len(decay))], -1)

    in_reach = REACH[pos]
    foes_hit = (in_reach * prey).sum()
    base_hit = (in_reach * target).max()
    lands = t + FUSE + 1 < STEPS
    is_bomb = jnp.arange(6) == BOMB
    moved = after != pos
    a = jnp.concatenate(
        [
            jnp.eye(6), pull,
            (moved * (KIND[after] == 1) * ready[after])[:, None],
            (moved * (KIND[after] == 2) * ready[after])[:, None],
            (moved * (KIND[after] == 3) * ready[after])[:, None],
            heat[after][:, None], danger[after][:, None],
            jnp.stack(
                [
                    is_bomb * lands, is_bomb * lands * (base_hit > 0), is_bomb * lands * base_hit,
                    is_bomb * lands * foes_hit, is_bomb * stock, is_bomb * clock,
                    is_bomb * live.sum() / 3.0,
                ],
                -1,
            ),
            jnp.tile(jnp.stack([o["hp"] / 60.0, stock, clock, heat[pos]]), (6, 1)),
        ],
        -1,
    ).astype(jnp.float32)
    score = jnp.tanh(a @ v1 + c1) @ v2 + a @ skip
    return jnp.where(ok, score, -jnp.inf), seen


def act(genes, me, o, m):
    """Choose the action that scores best."""
    score, seen = judge(genes, me, o, m)
    choice = jnp.argmax(score)
    return choice, remember(seen, o, m, choice)
