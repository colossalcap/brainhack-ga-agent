"""Evolve the improved agent on a GPU.

    python improved/evolve.py --minutes 60

What changed from the hackathon trainers:
  - games run in the JAX simulator, thousands at once
  - fitness is the plain game score, averaged over all six starting seats
  - every individual in a generation faces the same opponents and random moves,
    so differences in score come from the agent and not from luck
  - each individual carries its own mutation sizes, which evolve with it
  - the best few are replayed in extra games before one is kept as champion
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import policy
import sim

SEATS = sim.TEAMS


def play(key, genes, foes, foe_random, seat):
    """One full game. Returns the score of the agent in `seat`."""
    genes = foes.at[seat].set(genes)
    who = jnp.arange(SEATS)
    rnd = foe_random & (who != seat)
    memory = jax.tree.map(lambda x: jnp.stack([x] * SEATS), policy.new_memory())

    def round_(carry, key):
        s, memory, total = carry
        o = sim.observe(s)
        action, memory = jax.vmap(policy.act)(genes, who, o, memory)
        luck = jax.random.uniform(key, (SEATS, 6))
        action = jnp.where(rnd, jnp.argmax(jnp.where(o["mask"], luck, -1), -1), action)
        s, r = sim.step(s, action)
        return (s, memory, total + r), None

    keys = jax.random.split(key, sim.STEPS)
    (_, _, total), _ = jax.lax.scan(round_, (sim.reset(), memory, jnp.zeros(SEATS)), keys)
    return total[seat], total


@partial(jax.jit, static_argnames="games")
def evaluate(key, pop, league, league_size, games, p_random):
    """Mean score of each individual. Everyone gets the same games."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    pick = jax.random.randint(k1, (games, SEATS), 0, league_size)
    # Some games are all random, some all league, the rest a mix.
    share = jnp.where(jax.random.uniform(k2, (games, 1)) < p_random, 1.0, 0.0)
    is_random = jax.random.uniform(k3, (games, SEATS)) < share
    seats = jnp.arange(games) % SEATS
    keys = jax.random.split(k4, games)
    game = lambda g: jax.vmap(lambda k, f, r, s: play(k, g, league[f], r, s)[0])(
        keys, pick, is_random, seats)
    return jax.vmap(game)(pop).mean(1)


@partial(jax.jit, static_argnames=("elite", "parents"))
def breed(key, pop, sigma, fitness, elite, parents, p_cross):
    """Keep the elite, fill the rest with mutated children of the best parents."""
    n, g = pop.shape
    order = jnp.argsort(-fitness)
    pop, sigma = pop[order], sigma[order]
    ks = jax.random.split(key, 6)
    pa = jax.random.randint(ks[0], (n,), 0, parents)
    pb = jax.random.randint(ks[1], (n,), 0, parents)
    cross = jax.random.uniform(ks[2], (n, 1)) < p_cross
    take = jax.random.uniform(ks[3], (n, g)) < 0.5
    child = jnp.where(cross & take, pop[pb], pop[pa])
    s = jnp.where(cross, jnp.sqrt(sigma[pa] * sigma[pb]), sigma[pa])
    s = jnp.clip(s * jnp.exp(0.2 * jax.random.normal(ks[4], (n, 1))), 0.003, 0.5)
    k5, k6 = jax.random.split(ks[5])
    hit = jax.random.uniform(k5, (n, g)) < 0.3
    child = child + hit * s * jax.random.normal(k6, (n, g))
    keep = jnp.arange(n)[:, None] < elite
    return jnp.where(keep, pop, child), jnp.where(keep, sigma, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--generations", type=int, default=100000)
    ap.add_argument("--population", type=int, default=512)
    ap.add_argument("--games", type=int, default=12, help="games per individual, a multiple of 6")
    ap.add_argument("--elite", type=int, default=16)
    ap.add_argument("--parents", type=int, default=96)
    ap.add_argument("--crossover", type=float, default=0.5)
    ap.add_argument("--league", type=int, default=16)
    ap.add_argument("--random-share", type=float, default=0.3, help="share of games against random opponents")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="improved/runs/latest")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    key = jax.random.key(args.seed)
    key, k = jax.random.split(key)
    pop = 0.3 * jax.random.normal(k, (args.population, policy.GENES))
    sigma = jnp.full((args.population, 1), 0.1)
    league = jnp.zeros((args.league, policy.GENES))
    league_n, best, champion, played, log = 0, -1e9, None, 0, []
    start = time.time()
    print(f"{policy.GENES} genes, {args.population} individuals, {args.games} games each, {jax.devices()[0]}")

    for gen in range(1, args.generations + 1):
        key, k1, k2, k3 = jax.random.split(key, 4)
        p_random = 1.0 if league_n == 0 else args.random_share
        fit = evaluate(k1, pop, league, max(league_n, 1), args.games, p_random)
        top = pop[jnp.argsort(-fit)[:args.elite]]
        check = evaluate(k2, top, league, max(league_n, 1), args.games * 8, p_random)
        played += args.population * args.games + args.elite * args.games * 8
        i = int(check.argmax())
        champion = np.asarray(top[i])
        # A confirmed champion joins the league every few generations.
        if gen % 10 == 0:
            league = league.at[(gen // 10 - 1) % args.league].set(champion)
            league_n = min(league_n + 1, args.league)
        # Move the confirmed scores into the ranking so lucky runs do not breed.
        fit = fit.at[jnp.argsort(-fit)[:args.elite]].set(check)
        pop, sigma = breed(k3, pop, sigma, fit, args.elite, args.parents, args.crossover)
        minutes = (time.time() - start) / 60
        row = dict(gen=gen, minutes=round(minutes, 2), games=played, mean=float(fit.mean()),
                   champion=float(check[i]), sigma=float(sigma.mean()))
        if gen % 10 == 0:  # one yardstick that never changes
            row["vs_random"] = float(evaluate(jax.random.key(999), jnp.asarray(champion)[None], league, 1, 96, 1.0)[0])
            np.savez(out / "champion.npz", genes=champion)
            (out / "log.json").write_text(json.dumps(log + [row]))
        log.append(row)
        if gen <= 3 or gen % 10 == 0:
            print(json.dumps(row), flush=True)
        if minutes >= args.minutes:
            break
    np.savez(out / "champion.npz", genes=champion)
    (out / "log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
