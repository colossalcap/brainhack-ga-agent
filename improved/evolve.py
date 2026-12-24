"""Evolve the improved agent on a GPU.

    python improved/evolve.py --minutes 60

What changed from the hackathon trainers:
  - games run in the JAX simulator, thousands at once
  - fitness is the plain game score, averaged over all six starting seats
  - every individual in a generation faces the same opponents and random moves,
    so differences in score come from the agent and not from luck
  - each individual carries its own mutation sizes, which evolve with it
  - the best few are replayed in extra games before one is kept as champion
  - every ten generations the champion sits an exam against agents it never
    trains on (rivals.npz, the winners of two earlier runs), and the best is kept

With --levels it starts on small tasks and works up to full games against varied
enemies (levels.py). With --size big the network has 3,150 genes instead of 698.

Run the same command again to carry on from the last save. With --patience the
run ends by itself once the exam score has stopped improving.
"""

import argparse
import base64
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
def breed(key, pop, sigma, fitness, elite, parents, p_cross, smallest=0.003):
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
    s = jnp.clip(s * jnp.exp(0.2 * jax.random.normal(ks[4], (n, 1))), smallest, 0.5)
    k5, k6 = jax.random.split(ks[5])
    hit = jax.random.uniform(k5, (n, g)) < 0.3
    child = child + hit * s * jax.random.normal(k6, (n, g))
    keep = jnp.arange(n)[:, None] < elite
    return jnp.where(keep, pop, child), jnp.where(keep, sigma, s)


RIVALS = Path(__file__).resolve().parent / "rivals.npz"


@partial(jax.jit, static_argnames="games")
def exam(key, genes, rivals, games):
    """Mean score against five rivals that are never used in training."""
    k1, k2 = jax.random.split(key)
    pick = jax.random.randint(k1, (games, SEATS), 0, len(rivals))
    nobody = jnp.zeros(SEATS, bool)
    one = lambda k, f, seat: play(k, genes, rivals[f], nobody, seat)[0]
    return jax.vmap(one)(jax.random.split(k2, games), pick, jnp.arange(games) % SEATS).mean()


def broad_exam(key, genes, rivals, games):
    """The exam above and the three strategies nobody trains on, a quarter each."""
    part, names = games // 24 * 6, levels.HELD_OUT
    parts = [exam(key, genes, rivals, part)]
    for i in (levels.STYLES.index(n) for n in names):
        parts.append(levels.score(key, genes, rivals, len(rivals), part, 5, i, i + 1)[0].mean())
    return sum(parts) / len(parts)


def save(path, **arrays):
    """Write to a temporary file first, so a disconnect cannot leave half a file."""
    temp = path.with_name("temp_" + path.name)
    np.savez(temp, **arrays)
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--generations", type=int, default=1000000)
    ap.add_argument("--population", type=int, default=512)
    ap.add_argument("--games", type=int, default=12, help="games per individual, a multiple of 6")
    ap.add_argument("--elite", type=int, default=16)
    ap.add_argument("--parents", type=int, default=96)
    ap.add_argument("--crossover", type=float, default=0.5)
    ap.add_argument("--league", type=int, default=32)
    ap.add_argument("--random-share", type=float, default=0.3, help="share of games against random opponents")
    ap.add_argument("--size", choices=["small", "big"], default="small")
    ap.add_argument("--levels", action="store_true", help="work up through the levels in levels.py")
    ap.add_argument("--level-minutes", type=float, default=5, help="longest time spent on one new level")
    ap.add_argument("--styles", type=float, default=0, help="share of games against the scripted enemies in levels.py")
    ap.add_argument("--broad-exam", action="store_true", help="also examine against the strategies nobody trains on")
    ap.add_argument("--level-step", type=float, default=0, help="mutation size to go back up to on each new level")
    ap.add_argument("--min-step", type=float, default=0.003, help="mutation never gets smaller than this")
    ap.add_argument("--focus", type=int, default=0,
                    help="after this many generations of the final training, a quarter of the agents play four times the games")
    ap.add_argument("--start", nargs="*", default=[], help="begin from these trained agents, small or big")
    ap.add_argument("--stage", type=int, default=0, help="level to begin at, 6 for the full mix")
    ap.add_argument("--patience", type=float, default=0,
                    help="minutes without a new best before mutation is turned up again (0 = never)")
    ap.add_argument("--kicks", type=int, default=3, help="stop after this many of those in a row fail")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="improved/runs/latest")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = jax.random.key(args.seed)
    rivals = jnp.asarray(np.load(RIVALS)["genes"])
    genes = policy.GENES
    if args.size == "big":
        genes, rivals = policy.BIG_GENES, policy.grow(rivals)
    examine = broad_exam if args.broad_exam else exam
    n, half = args.population, args.league // 2
    state = out / "state.npz"
    if state.exists():  # carry on where the last run stopped
        with np.load(state) as f:
            d = dict(f)
        pop, sigma, league = (jnp.asarray(d[k]) for k in ("pop", "sigma", "league"))
        champion, best_genes = d["champion"], d["best_genes"]
        c = json.loads(str(d["counters"]))
        log = json.loads((out / "log.json").read_text())
        print(f"resuming after generation {c['gen']}")
    else:
        pop = 0.3 * jax.random.normal(jax.random.fold_in(base, 0), (n, genes))
        sigma = jnp.full((n, 1), 0.1)
        league = jnp.zeros((args.league, genes))
        champion = best_genes = np.zeros(genes, np.float32)
        c, log = dict(gen=0, minutes=0.0, games=0, league_n=0, best=-1e9, best_at=0.0, mark=0.0, kicks=0,
                      stage=args.stage, stage_at=0.0, stage_best=-1e9, stage_gen=0), []
        if args.start:  # variations of the given agents, which also open the league
            old = [jnp.asarray(np.load(f)["genes"]) for f in args.start]
            old = jnp.stack([policy.grow(g) if args.size == "big" else g for g in old])
            k = len(old)
            pop = old[jnp.arange(n) % k] + 0.17 * pop * (jnp.arange(n) >= k)[:, None]
            sigma, league = jnp.full((n, 1), 0.05), league.at[:k].set(old)
            c["league_n"] = k
    before, start, shown = c["minutes"], time.time(), c["minutes"]
    print(f"{genes} genes, {n} individuals, {args.games} games each, {jax.devices()[0]}", flush=True)

    for gen in range(c["gen"] + 1, args.generations + 1):
        final = not args.levels or c["stage"] >= len(levels.LEVELS)
        if args.focus and final and gen - c["stage_gen"] > args.focus and len(pop) == args.population:
            # Good agents end up close together, so telling them apart takes more games.
            n = args.population // 4
            pop, sigma = pop[:n], sigma[:n]  # the elite come first
        if len(pop) < args.population:
            n = len(pop)
            games, elite, parents = args.games * 4, args.elite // 2, args.parents // 4
        else:
            games, elite, parents = args.games, args.elite, args.parents
        k1, k2, k3, k4, k5, k6 = jax.random.split(jax.random.fold_in(base, gen), 6)
        size = max(c["league_n"], 1)
        p_random = 1.0 if c["league_n"] == 0 else args.random_share
        if args.levels:
            share = jnp.asarray(levels.mix(c["stage"]))
            test = lambda k, p, games: levels.evaluate(k, p, league, size, games, share)
        elif args.styles:
            share = jnp.array([0, 0, 0, 0, 1 - args.styles, args.styles])
            test = lambda k, p, games: levels.evaluate(k, p, league, size, games, share)
        else:
            test = lambda k, p, games: evaluate(k, p, league, size, games, p_random)
        fit = test(k1, pop, games)
        lead = jnp.argsort(-fit)[:elite]
        top = pop[lead]
        check = test(k2, top, games * 8)
        i = int(check.argmax())
        champion = np.asarray(top[i])
        # Move the confirmed scores into the ranking so lucky runs do not breed.
        fit = fit.at[lead].set(check)
        pop, sigma = breed(k3, pop, sigma, fit, elite, parents, args.crossover, args.min_step)
        minutes = before + (time.time() - start) / 60
        c.update(gen=gen, minutes=minutes, games=c["games"] + n * games + elite * games * 8)
        row = dict(gen=gen, minutes=round(minutes, 2), games=c["games"], mean=float(fit.mean()),
                   champion=float(check[i]), sigma=float(sigma.mean()))
        if args.levels:
            row["level"] = c["stage"]
        if args.levels and c["stage"] < len(levels.LEVELS) and gen % 5 == 0:
            # Move on once ten generations bring no real gain, or the time is up.
            now = float(levels.score(jax.random.key(7), jnp.asarray(champion), league, size, 240, c["stage"])[0].mean())
            row["level_score"] = now
            if now > c["stage_best"] + max(3, 0.03 * abs(c["stage_best"])):
                c.update(stage_best=now, stage_gen=gen)
            if gen - c["stage_gen"] >= 10 or minutes - c["stage_at"] > args.level_minutes:
                print(f"level {levels.LEVELS[c['stage']]} done after generation {gen}, score {now:.0f}", flush=True)
                c.update(stage=c["stage"] + 1, stage_at=minutes, stage_best=-1e9, stage_gen=gen)
                sigma = jnp.maximum(sigma, args.level_step)  # a new task needs big changes again
        if gen % 10 == 0:
            # Half the league is the latest champions, the other half is a spread of old ones.
            turn = gen // 10 - 1
            if c["league_n"] < args.league:
                spot = c["league_n"]
            elif turn % 4:
                spot = turn % half
            else:
                spot = half + int(jax.random.randint(k4, (), 0, args.league - half))
            league = league.at[spot].set(champion)
            c["league_n"] = min(c["league_n"] + 1, args.league)
            row["vs_random"] = float(evaluate(jax.random.key(999), jnp.asarray(champion)[None], league, 1, 96, 1.0)[0])
            # A new best has to beat the record twice, on different games.
            row["vs_rivals"] = float(examine(k5, jnp.asarray(champion), rivals, 960))
            if row["vs_rivals"] > c["best"]:
                again = float(examine(k6, jnp.asarray(champion), rivals, 1920))
                if again > c["best"]:
                    best_genes = champion
                    if again > c["best"] + 5 or c["best"] < 0:  # small gains do not reset the clock
                        c.update(mark=minutes, kicks=0)
                    c.update(best=again, best_at=minutes)
                    save(out / "champion.npz", genes=best_genes)
            row["best"] = c["best"]
        log.append(row)
        if gen <= 3 or gen % 10 == 0:
            print(json.dumps(row), flush=True)
        stop = minutes >= args.minutes
        if args.patience and minutes - c["mark"] > args.patience:
            if c["kicks"] >= args.kicks:
                print("no better agent after several tries, stopping", flush=True)
                stop = True
            else:  # restart the search around the best agent with big mutations
                c.update(kicks=c["kicks"] + 1, mark=minutes)
                sigma = jnp.full((n, 1), 0.1)
                noise = 0.1 * jax.random.normal(k4, pop.shape)
                pop = pop.at[n // 2:].set((jnp.asarray(best_genes) + noise)[n // 2:]).at[0].set(best_genes)
                print(f"no better agent for {args.patience:g} minutes, turning mutation up", flush=True)
        if gen % 10 == 0 or stop:
            save(state, pop=np.asarray(pop), sigma=np.asarray(sigma), league=np.asarray(league),
                 champion=champion, best_genes=best_genes, counters=json.dumps(c))
            (out / "log.json").write_text(json.dumps(log))
        if minutes - shown > 30 or stop:  # a copy in the notebook itself
            shown = minutes
            print("BEST", base64.b64encode(np.asarray(best_genes, "<f4").tobytes()).decode(), flush=True)
        if stop:
            break


if __name__ == "__main__":
    main()
