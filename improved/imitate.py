"""Train the network by gradient descent to copy the hand-coded teacher.

    python improved/imitate.py --minutes 20 --out copied.npz
    python improved/evolve.py --size big --start copied.npz ...    # then evolve it

Copying only the teacher's own games fails once the network makes a mistake the
teacher never makes. So the network plays too, and the teacher says what it
would have done in every position that comes up.
"""

import argparse
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import levels
import policy
import sim
import teacher
from sim import STEPS, TEAMS

STUDENT, TEACHER, OTHER = 0, 1, 2


@partial(jax.jit, static_argnames="games")
def rollout(key, genes, taste, foes, games, p_teacher):
    """Play games with mixed seats and note the teacher's move in every position."""
    who = jnp.arange(TEAMS)

    def one(key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        u = jax.random.uniform(k1, (TEAMS,))
        role = jnp.where(u < 0.5, jnp.where(u < 0.5 * p_teacher, TEACHER, STUDENT), OTHER)
        rivals = foes[jax.random.randint(k2, (TEAMS,), 0, len(foes))]
        style = jax.random.randint(k3, (TEAMS,), -levels.TRAINED + 1, levels.TRAINED - 1)  # no gang
        memory = jax.tree.map(lambda x: jnp.stack([x] * TEAMS), policy.new_memory())

        def round_(carry, key):
            s, memory = carry
            o = sim.observe(s)
            luck = jax.random.uniform(key, (TEAMS, 7))
            a_t, m_t = jax.vmap(teacher.act, (None, 0, 0, 0))(taste, who, o, memory)
            a_s, m_s = jax.vmap(policy.act, (None, 0, 0, 0))(genes, who, o, memory)
            a_n, m_n = jax.vmap(policy.act)(rivals, who, o, memory)
            a_r, m_r = jax.vmap(levels.scripted, (0, 0, 0, 0, 0, None, None))(
                jnp.maximum(style, 0), who, o, memory, luck, 0, s.pos[0])
            seat = jnp.where(role == OTHER, jnp.where(style >= 0, 3, 2), role)
            choose = lambda *x: jnp.stack(x)[seat, who]
            action = choose(a_s, a_t, a_n, a_r)
            new = jax.tree.map(choose, m_s, m_t, m_n, m_r)
            s2, _ = sim.step(s, action)
            return (s2, new), (o, memory, a_t)

        return jax.lax.scan(round_, (sim.reset(), memory), jax.random.split(k4, STEPS))[1]

    o, m, a = jax.vmap(one)(jax.random.split(key, games))
    seat = jnp.broadcast_to(who, a.shape)
    return jax.tree.map(lambda x: x.reshape((-1,) + x.shape[3:]), (o, m, seat, a))


def loss(genes, batch):
    o, m, seat, a = batch
    score = jax.vmap(lambda *x: policy.judge(genes, *x)[0])(seat, o, m)
    score = jnp.where(jnp.isfinite(score), score, -1e9)
    real = o["mask"].sum(-1) > 1  # a frozen agent has no choice to copy
    right = jnp.take_along_axis(jax.nn.log_softmax(score), a[:, None], 1)[:, 0]
    n = jnp.maximum(real.sum(), 1)
    return -(right * real).sum() / n, ((score.argmax(-1) == a) * real).sum() / n


@partial(jax.jit, static_argnames="size")
def learn(key, genes, moment, data, size, rate):
    """One pass over the positions, with Adam."""
    n = len(data[3]) // size
    order = jax.random.permutation(key, len(data[3]))[: n * size].reshape(n, size)

    def step(carry, pick):
        genes, (a, b, t) = carry
        (l, hit), g = jax.value_and_grad(loss, has_aux=True)(genes, jax.tree.map(lambda x: x[pick], data))
        g = g / jnp.maximum(jnp.linalg.norm(g), 1.0)
        a, b, t = 0.9 * a + 0.1 * g, 0.999 * b + 0.001 * g * g, t + 1
        genes = genes - rate * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8)
        return (genes, (a, b, t)), (l, hit)

    (genes, moment), (l, hit) = jax.lax.scan(step, (genes, moment), order)
    return genes, moment, l.mean(), hit.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--games", type=int, default=32, help="games per round of copying")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--rate", type=float, default=0.003)
    ap.add_argument("--start", help="agent to start from instead of random weights")
    ap.add_argument("--foes", nargs="+", required=True, help="agents for the other seats")
    ap.add_argument("--taste", help="file written by teacher.py --tune")
    ap.add_argument("--exam-games", type=int, default=480)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="copied.npz")
    args = ap.parse_args()

    read = lambda p: policy.grow(jnp.atleast_2d(jnp.asarray(np.load(p)["genes"])))
    foes, taste = jnp.concatenate([read(p) for p in args.foes]), teacher.load(args.taste)
    key = jax.random.key(args.seed)
    if args.start:
        genes = read(args.start)[0]
    else:  # small random weights, scaled to the number of inputs of each layer
        parts = []
        for i, shape in enumerate(policy.BIG):
            scale = shape[0] ** -0.5 if len(shape) == 2 else 0.0
            parts.append(scale * jax.random.normal(jax.random.key(args.seed + 100 + i), shape).reshape(-1))
        genes = jnp.concatenate(parts)
    moment = (jnp.zeros_like(genes), jnp.zeros_like(genes), 0.0)

    start, n = time.time(), 0
    while (used := (time.time() - start) / 60) < args.minutes:
        key, k1, k2 = jax.random.split(key, 3)
        rate = args.rate * 0.5 * (1 + np.cos(np.pi * min(used / args.minutes, 1)))
        data = rollout(k1, genes, taste, foes, args.games, max(1 - n / 30, 0.1))
        genes, moment, l, hit = learn(k2, genes, moment, data, args.batch, rate)
        n += 1
        if n % 10 == 0 or n == 1:
            print(f"{used:5.1f} min  round {n}  loss {l:.3f}  same move {hit:.1%}", flush=True)
            np.savez(args.out, genes=np.asarray(genes))
    np.savez(args.out, genes=np.asarray(genes))
    from evolve import RIVALS
    rivals = jnp.asarray(np.load(RIVALS)["genes"])
    for name, v in levels.report(genes, rivals, args.exam_games).items():
        print(f"  {name:42s} {v[0]:7.1f} +/- {v[1]:4.1f}", flush=True)


if __name__ == "__main__":
    main()
