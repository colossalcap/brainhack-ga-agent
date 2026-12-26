"""Train the network with PPO, starting from the one that copied our own planner.

    python improved/ppo.py --minutes 60 --start copied.npz --foes a.npz b.npz --out runs/ppo

Evolution only learns from the final score of a game. PPO learns from every move.
The copied network keeps playing, and a larger network that starts at zero adds
corrections to its scores, so training begins at exactly the copied strength.

Three seats learn. The other three are older versions of the agent, evolved agents
or scripted styles. No other team's bot is used.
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
from sim import MAP, N, STEPS, TEAMS

ACTOR_IN = 35 * 25 + 4 * N * N + TEAMS + TEAMS + 4 + 5 + N * N
CRITIC_IN = TEAMS * 10 + 2 * N * N + TEAMS + 1
EXTRA = [ACTOR_IN, 256, 128, 6]
CRITIC = [CRITIC_IN, 256, 128, 1]
SIZES = [(a, b) for a, b in zip(EXTRA, EXTRA[1:])]
GENES = policy.BIG_GENES + sum(a * b + b for a, b in SIZES)
PAST, EVOLVED, STYLE = 0, 1, 2


def born(key, sizes):
    """Random layers, except the last one, which starts at zero."""
    out = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        w = jax.random.normal(jax.random.fold_in(key, i), (a, b)) * (2 / a) ** 0.5
        out.append((w * (i < len(sizes) - 2), jnp.zeros(b)))
    return out


def forward(layers, x):
    for w, b in layers[:-1]:
        x = jax.nn.relu(x @ w + b)
    return x @ layers[-1][0] + layers[-1][1]


def pack(actor):
    return jnp.concatenate([actor["base"]] + [x.reshape(-1) for layer in actor["extra"] for x in layer])


def unpack(genes):
    i, extra = policy.BIG_GENES, []
    for a, b in SIZES:
        extra.append((genes[i:i + a * b].reshape(a, b), genes[i + a * b:i + a * b + b]))
        i += a * b + b
    return {"base": genes[:policy.BIG_GENES], "extra": extra}


def judge(actor, me, o, m):
    """Score every action: the copied network plus the learned corrections."""
    score, seen = policy.judge(actor["base"], me, o, m)
    hot = lambda i, n: (jnp.arange(n) == i).astype(jnp.float32)
    x = jnp.concatenate([
        o["view"].reshape(-1), seen.ready * (MAP["kind"] > 0), seen.prey, seen.heat,
        (seen.gone < 0).astype(jnp.float32), seen.left, hot(me, TEAMS), hot(o["facing"], 4),
        jnp.stack([o["hp"] / 60.0, jnp.minimum(o["bombs"], 10) / 5.0, o["step"] / STEPS,
                   (o["frozen"] > 0) * 1.0, seen.live.sum() / 3.0]),
        hot(o["pos"], N * N),
    ])
    return score + forward(actor["extra"], x), seen


def act(genes, me, o, m):
    """Choose the action that scores best. Used in matches."""
    score, seen = judge(unpack(genes), me, o, m)
    choice = jnp.argmax(score)
    return choice, policy.remember(seen, o, m, choice)


def draw(actor, key, me, o, m):
    """Pick an action at random, better ones more often. Used while learning."""
    score, seen = judge(actor, me, o, m)
    choice = jax.random.categorical(key, score)
    return choice, policy.remember(seen, o, m, choice), jax.nn.log_softmax(score)[choice]


def whole(s):
    """The full state from each seat's side. Only the value estimate sees it, and only in training."""
    each = jnp.concatenate([
        jnp.stack([s.pos // N / N, s.pos % N / N, s.hp / 60.0, jnp.minimum(s.bombs, 10) / 5.0,
                   (s.frozen > 0) * 1.0, s.base_hp / sim.BASE_HP], -1), jnp.eye(4)[s.facing]], -1)
    bombs = jnp.zeros(N * N).at[s.bomb_pos.reshape(-1)].max((s.bomb_fuse / 7.0).reshape(-1))
    shared = jnp.concatenate([s.tile * 1.0, bombs, jnp.array([s.step / STEPS])])
    order = (jnp.arange(TEAMS)[:, None] + jnp.arange(TEAMS)) % TEAMS
    return jnp.concatenate(
        [each[order].reshape(TEAMS, -1), jnp.eye(TEAMS), jnp.tile(shared, (TEAMS, 1))], -1).astype(jnp.float32)


def line_up(key, foes, exam):
    """Who sits where: three seats for the agent, and who plays the other three."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    seats = jax.random.permutation(k1, TEAMS)
    ours = (seats[:, None] == jnp.arange(TEAMS)).argmax(0) < 3
    p = jnp.array([0.0, 0.5, 0.5]) if exam else jnp.array([0.4, 0.3, 0.3])
    kind = jax.random.choice(k2, 3, (TEAMS,), p=p)
    pick = jax.random.randint(k3, (TEAMS,), 0, len(foes))
    low, high = (levels.TRAINED, len(levels.STYLES)) if exam else (0, levels.TRAINED - 1)
    style = jax.random.randint(k4, (TEAMS,), low, high)
    same = jax.random.bernoulli(k5)  # half the time the three opponents are alike, as in a match
    kind, pick, style = [jnp.where(same, x[0], x) for x in (kind, pick, style)]
    return seats, ours, kind, foes[pick], style


def game(key, actor, past, foes, greedy, exam):
    """One game. Returns what the three learning seats saw and did, and all rewards."""
    who = jnp.arange(TEAMS)
    k1, k6 = jax.random.split(key)
    seats, ours, kind, rivals, style = line_up(k1, foes, exam)
    memory = jax.tree.map(lambda x: jnp.stack([x] * TEAMS), policy.new_memory())

    def round_(carry, key):
        s, memory = carry
        o = sim.observe(s)
        ka, kb, kc = jax.random.split(key, 3)
        a, m_a, logp = jax.vmap(draw, (None, 0, 0, 0, 0))(actor, jax.random.split(ka, TEAMS), who, o, memory)
        if greedy:
            a, m_a = jax.vmap(act, (None, 0, 0, 0))(pack(actor), who, o, memory)
        b, m_b, _ = jax.vmap(draw, (None, 0, 0, 0, 0))(past, jax.random.split(kb, TEAMS), who, o, memory)
        c, m_c = jax.vmap(policy.act)(rivals, who, o, memory)
        d, m_d = jax.vmap(levels.scripted, (0, 0, 0, 0, 0, None, None))(
            style, who, o, memory, jax.random.uniform(kc, (TEAMS, 7)), 0, s.pos[0])
        seat = jnp.where(ours, 0, 1 + kind)
        choose = lambda *x: jnp.stack(x)[seat, who]
        action = choose(a, b, c, d)
        new = jax.tree.map(choose, m_a, m_b, m_c, m_d)
        s2, reward = sim.step(s, action)
        me = seats[:3]
        kept = () if exam else jax.tree.map(lambda x: x[me], (o, memory, whole(s), action, logp)) + (me,)
        return (s2, new), (kept, reward)

    kept, reward = jax.lax.scan(round_, (sim.reset(), memory), jax.random.split(k6, STEPS))[1]
    return kept, reward[:, seats]


@partial(jax.jit, static_argnames="games")
def rollout(key, actor, critic, past, foes, games, gamma, lam):
    (o, m, full, a, logp, me), r = jax.vmap(lambda k: game(k, actor, past, foes, False, False))(
        jax.random.split(key, games))
    score = r.sum(1)  # games, seats
    value = forward(critic, full)[..., 0]  # games, rounds, 3
    r = r[..., :3] / 20.0
    after = jnp.concatenate([value[:, 1:], jnp.zeros_like(value[:, :1])], 1)
    delta = r + gamma * after - value

    def back(run, d):
        run = d + gamma * lam * run
        return run, run

    gain = jax.lax.scan(back, jnp.zeros_like(delta[:, 0]), jnp.swapaxes(delta, 0, 1), reverse=True)[1]
    gain = jnp.swapaxes(gain, 0, 1)
    data = (o, m, full, a, logp, me, gain, gain + value, value)
    told = 1 - ((gain + value - value) ** 2).mean() / jnp.maximum((gain + value).var(), 1e-6)
    return jax.tree.map(lambda x: x.reshape((-1,) + x.shape[3:]), data), score, told


def loss(nets, batch, clip, spread, teach):
    actor, critic = nets
    o, m, full, a, old, me, gain, goal, _ = batch
    score = jax.vmap(lambda *x: judge(actor, *x)[0])(me, o, m)
    score = jnp.where(o["mask"], score, -1e9)
    logs = jax.nn.log_softmax(score)
    new = jnp.take_along_axis(logs, a[:, None], 1)[:, 0]
    real = o["mask"].sum(-1) > 1
    n = jnp.maximum(real.sum(), 1)
    mean = (gain * real).sum() / n
    gain = (gain - mean) / jnp.sqrt((((gain - mean) ** 2) * real).sum() / n + 1e-6)
    ratio = jnp.exp(new - old)
    better = jnp.minimum(ratio * gain, jnp.clip(ratio, 1 - clip, 1 + clip) * gain)
    mix = -(jnp.exp(logs) * jnp.where(o["mask"], logs, 0)).sum(-1)
    value = forward(critic, full)[:, 0]
    err = ((value - goal) ** 2).mean()
    drift = ((ratio - 1 - (new - old)) * real).sum() / n
    main = -((better + spread * mix) * real).sum() / n
    return teach * main + 0.5 * err, (drift, (mix * real).sum() / n)


@partial(jax.jit, static_argnames=("size", "passes"))
def learn(key, nets, moment, data, size, passes, rate, spread, teach):
    """A few passes over the moves just played, with Adam."""
    total = len(data[3])
    n = total // size
    order = jnp.concatenate([jax.random.permutation(k, total)[: n * size].reshape(n, size)
                             for k in jax.random.split(key, passes)])

    def step(carry, pick):
        nets, (a, b, t) = carry
        g, told = jax.grad(loss, has_aux=True)(nets, jax.tree.map(lambda x: x[pick], data), 0.2, spread, teach)
        clip = lambda tree: jax.tree.map(
            lambda x, s=jnp.sqrt(sum((y ** 2).sum() for y in jax.tree.leaves(tree))): x * jnp.minimum(1, 0.5 / (s + 1e-8)), tree)
        g = (clip(g[0]), clip(g[1]))
        t = t + 1
        a = jax.tree.map(lambda x, y: 0.9 * x + 0.1 * y, a, g)
        b = jax.tree.map(lambda x, y: 0.999 * x + 0.001 * y * y, b, g)
        move = lambda x, p, q: x - rate * (p / (1 - 0.9 ** t)) / (jnp.sqrt(q / (1 - 0.999 ** t)) + 1e-5)
        new = jax.tree.map(move, nets, a, b)
        new = (jax.tree.map(lambda x, y: jnp.where(teach > 0, x, y), new[0], nets[0]), new[1])
        return (new, (a, b, t)), told

    (nets, moment), told = jax.lax.scan(step, (nets, moment), order)
    return nets, moment, jax.tree.map(lambda x: x[-n:].mean(), told)


@partial(jax.jit, static_argnames="games")
def exam(key, actor, foes, games):
    """Three each, best moves only, against agents and styles it never trained with."""
    r = jax.vmap(lambda k: game(k, actor, actor, foes, True, True)[1])(jax.random.split(key, games)).sum(1)
    us, them = r[:, :3].mean(1), r[:, 3:].mean(1)
    return us.mean(), them.mean(), (us > them).mean()


def main():
    from evolve import RIVALS, save
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--start", required=True, help="copied network, or an agent this script saved")
    ap.add_argument("--foes", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--rate", type=float, default=3e-4)
    ap.add_argument("--spread", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--warm", type=int, default=10, help="rounds that only teach the value estimate")
    ap.add_argument("--exam-every", type=int, default=20)
    ap.add_argument("--exam-games", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/ppo")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    read = lambda p: jnp.asarray(np.load(p)["genes"], jnp.float32)  # some are saved in half precision
    foes = jnp.concatenate([policy.grow(jnp.atleast_2d(read(p))) for p in args.foes])
    rivals = policy.grow(read(RIVALS))
    key = jax.random.key(args.seed)
    first = read(args.start)
    if first.shape[-1] == GENES:
        actor = unpack(first)
    else:
        actor = {"base": policy.grow(jnp.atleast_2d(first))[0], "extra": born(jax.random.fold_in(key, 1), EXTRA)}
    nets = (actor, born(jax.random.fold_in(key, 2), CRITIC))
    zero = jax.tree.map(jnp.zeros_like, nets)
    moment, old = (zero, zero, 0.0), [actor]
    start, n, best = time.time(), 0, -1e9
    test = lambda n: [float(x) for x in exam(jax.random.key(1000 + n), nets[0], rivals, args.exam_games)]
    print("before", np.round(test(0), 3), jax.devices()[0], flush=True)
    while (used := (time.time() - start) / 60) < args.minutes:
        key, k1, k2, k3 = jax.random.split(key, 4)
        left = 1 - used / args.minutes
        past = old[int(jax.random.randint(k3, (), 0, len(old)))]
        data, score, told = rollout(k1, *nets, past, foes, args.games, args.gamma, 0.95)
        nets, moment, (drift, mix) = learn(k2, nets, moment, data, args.batch, args.passes,
                                           args.rate * max(left, 0.1), args.spread * max(left, 0.1),
                                           float(n >= args.warm))
        n += 1
        if n % args.exam_every == 0:
            old = (old + [nets[0]])[-12:]
            us, them, won = test(n)
            if us - them > best:
                best = us - them
                save(out / "best.npz", genes=np.asarray(pack(nets[0]), np.float32))
            save(out / "last.npz", genes=np.asarray(pack(nets[0]), np.float32))
            print(json.dumps(dict(n=n, minutes=round((time.time() - start) / 60, 1),
                                  us=round(float(score[:, :3].mean())), them=round(float(score[:, 3:].mean())),
                                  exam=[round(us), round(them), round(won, 3)], told=round(float(told), 2),
                                  drift=round(float(drift), 4), mix=round(float(mix), 3))), flush=True)
    save(out / "last.npz", genes=np.asarray(pack(nets[0]), np.float32))
    print("after", np.round(test(1), 3), flush=True)


if __name__ == "__main__":
    main()
