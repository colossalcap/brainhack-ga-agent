"""What the two trainers share: the evolution loop, its opponents and its checkpoints.

Opponents get harder in three phases: random moves, then the rule-based bot, then
past champions. If the best fitness stalls, part of the population is replaced.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from evaluation import OPPONENTS, Weights, evaluate
from network import HIDDEN, MLPPolicy, export_torchscript, input_size

PHASES = ["random moves", "the rule-based bot", "past champions"]


class Population:
    """The networks being evolved. After every generation the elite come first."""

    def __init__(self, input_dim, pop_size=100, elite=10, tourney=5,
                 mut_rate=0.03, mut_scale=0.05, crossover_p=0.0, hidden=HIDDEN):
        self.input_dim, self.hidden = input_dim, list(hidden)
        self.pop_size, self.elite, self.tourney = pop_size, elite, tourney
        self.mut_rate, self.mut_scale, self.crossover_p = mut_rate, mut_scale, crossover_p
        self.pop = [self.newcomer() for _ in range(pop_size)]
        self.gen, self.best_fitness, self.best_theta = 0, -np.inf, None

    def newcomer(self):
        return MLPPolicy(self.input_dim, self.hidden).theta

    def select_parent(self, fitnesses):
        """The best of a few networks picked at random."""
        entrants = np.random.choice(self.pop_size, self.tourney, replace=False)
        return self.pop[entrants[np.argmax(fitnesses[entrants])]]

    def mix(self, a, b):
        """Uniform crossover: every weight comes from one parent or the other."""
        return np.where(np.random.random(len(a)) < 0.5, a, b)

    def mutate(self, theta):
        theta, hit = theta.copy(), np.random.random(len(theta)) < self.mut_rate
        theta[hit] += np.random.randn(hit.sum()).astype(np.float32) * self.mut_scale
        return theta

    def child(self, fitnesses):
        raise NotImplementedError

    def restart(self):
        raise NotImplementedError

    def admit(self, league):
        """Whether the new best network joins the past champions."""
        return True

    def step(self, fitnesses):
        """Keep the elite and fill the other places with children."""
        self.gen += 1
        order = np.argsort(-fitnesses)
        if fitnesses[order[0]] > self.best_fitness:
            self.best_fitness, self.best_theta = float(fitnesses[order[0]]), self.pop[order[0]].copy()
        elite = [self.pop[i] for i in order[:self.elite]]
        self.pop = elite + [self.child(fitnesses) for _ in range(self.pop_size - len(elite))]
        return {"gen": self.gen, "best": float(fitnesses.max()), "mean": float(fitnesses.mean()),
                "median": float(np.median(fitnesses)), "worst": float(fitnesses.min()),
                "all_time_best": self.best_fitness}

    def decay_mutation(self, target_rate=0.03, target_scale=0.05):
        self.mut_rate = max(target_rate, self.mut_rate * 0.95)
        self.mut_scale = max(target_scale, self.mut_scale * 0.95)


def parser(description, **defaults):
    """The options that both trainers take. `defaults` are the ones that differ."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--generations", type=int, default=1000)
    ap.add_argument("--population", type=int, default=100)
    ap.add_argument("--hidden", type=int, nargs="+", default=list(HIDDEN), help="sizes of the hidden layers")
    ap.add_argument("--elite", type=int, default=10, help="networks that survive unchanged")
    ap.add_argument("--tournament", type=int, default=5, help="networks that compete to be a parent")
    ap.add_argument("--crossover", type=float, help="chance that a child has two parents")
    ap.add_argument("--mutation-rate", type=float, default=0.03, help="share of the weights that change")
    ap.add_argument("--mutation-scale", type=float, default=0.05, help="size of those changes")
    ap.add_argument("--base-rounds", type=int, default=2, help="games per network")
    ap.add_argument("--elite-rounds", type=int, default=12, help="games per elite network")
    ap.add_argument("--opponent", choices=["curriculum", "random", "advanced", "league", "champion"],
                    default="curriculum", help="curriculum works through random, advanced (rule-based) and league")
    ap.add_argument("--phase-threshold", type=float, help="fitness that ends the phase against random moves")
    ap.add_argument("--advanced-threshold", type=float, default=400, help="the same for the rule-based bot")
    ap.add_argument("--phase-window", type=int, default=10, help="generations in a row it has to be reached")
    ap.add_argument("--league-size", type=int, default=5, help="past champions kept as opponents")
    ap.add_argument("--mix-adv", type=int, help="rule-based bots among the opponents in the league phase")
    ap.add_argument("--bomb-penalty", type=float, help="points lost per bomb")
    ap.add_argument("--stay-penalty", type=float, default=0.5, help="points lost per step standing still")
    ap.add_argument("--spin-penalty", type=float, default=1.0, help="points lost per step of the longest spin")
    ap.add_argument("--explore-bonus", type=float, help="points per cell visited")
    ap.add_argument("--explore-cap", type=int, default=80, help="cells beyond this count for half")
    ap.add_argument("--penalty-ramp", type=int, default=200, help="generations until penalties count in full")
    ap.add_argument("--plateau-gens", type=int, default=50, help="generations without a new best before a restart")
    ap.add_argument("--no-auto-restart", action="store_true")
    ap.add_argument("--workers", type=int, help="processes, one game each; all cores but one if not given")
    ap.add_argument("--seed", type=int, default=42, help="for breeding; the games themselves still vary")
    ap.add_argument("--logdir")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--resume", help="checkpoint to carry on from; the latest one in --logdir if not given")
    ap.add_argument("--output", help="where to export the best network")
    ap.set_defaults(**defaults)
    return ap


def save_checkpoint(path, ga, phase, streak, league, history):
    np.savez(path, best_theta=ga.best_theta, best_fitness=ga.best_fitness, generation=ga.gen,
             input_dim=ga.input_dim, hidden_sizes=ga.hidden, pop_thetas=np.array(ga.pop),
             league=np.array(league), curriculum_phase=phase, phase_streak=streak, history=json.dumps(history))


def load_checkpoint(path, ga):
    """Put a saved run back into `ga`. Returns its phase, streak, league and history."""
    with np.load(path) as saved:
        if int(saved["input_dim"]) != ga.input_dim or list(saved["hidden_sizes"]) != ga.hidden:
            raise SystemExit(f"{path} is for a different network")
        ga.gen, ga.best_fitness = int(saved["generation"]), float(saved["best_fitness"])
        ga.best_theta = saved["best_theta"]
        if len(saved["pop_thetas"]) == ga.pop_size:
            ga.pop = list(saved["pop_thetas"])
        else:  # a new population size: start from variations of the best
            ga.pop = [ga.best_theta] + [ga.mutate(ga.best_theta) for _ in range(ga.pop_size - 1)]
        return (int(saved["curriculum_phase"]), int(saved["phase_streak"]), list(saved["league"]),
                json.loads(str(saved["history"])))


def opponents_for(mode, phase, mix_adv, league, best):
    """The champions and the number of rule-based bots to train against."""
    if mode == "curriculum":
        mode = ["random", "advanced", "league"][phase]
    if mode == "league":
        return league or ([best] if best is not None else []), mix_adv
    if mode == "champion":
        return [best] if best is not None else [], 0
    return [], OPPONENTS if mode == "advanced" else 0


def train(ga, args, one_hot):
    """Run the evolution, saving the best network whenever there is a new one."""
    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    phase, streak, league, history = 0, 0, [], []
    saved = sorted(logdir.glob("full_checkpoint_gen*.npz"))
    resume = args.resume or (saved[-1] if saved else None)
    if resume:
        phase, streak, league, history = load_checkpoint(resume, ga)
        print(f"Resuming from {resume}, generation {ga.gen}, best {ga.best_fitness:.1f}")
    thresholds = [args.phase_threshold, args.advanced_threshold]
    context = get_context("spawn")
    workers = args.workers or max(1, context.cpu_count() - 1)
    print(f"{ga.pop_size} networks of {len(ga.pop[0]):,} weights, {workers} workers, opponents: {args.opponent}")

    first, start, stalled, restarts = ga.gen + 1, time.time(), 0, 0
    with context.Pool(workers) as pool:
        for gen in range(first, args.generations + 1):
            champions, rule_bots = opponents_for(args.opponent, phase, args.mix_adv, league, ga.best_theta)
            ramp = min(1.0, 0.1 + 0.9 * gen / args.penalty_ramp) if args.penalty_ramp > 0 else 1.0
            weights = Weights(args.bomb_penalty * ramp, args.stay_penalty * ramp, args.spin_penalty * ramp,
                              args.explore_bonus * ramp, args.explore_cap)
            # The elite of the last generation come first and play more games.
            rounds = [args.elite_rounds if gen > first and i < ga.elite else args.base_rounds
                      for i in range(ga.pop_size)]
            jobs = [(theta, ga.hidden, one_hot, r, champions, rule_bots, weights) for theta, r in zip(ga.pop, rounds)]
            previous = ga.best_fitness
            stats = ga.step(np.array(pool.map(evaluate, jobs), np.float32))
            history.append(stats)

            if ga.best_fitness > previous:
                stalled = streak = 0
                if ga.admit(league):
                    league = [ga.best_theta, *league][:args.league_size]
                best = MLPPolicy(ga.input_dim, ga.hidden, ga.best_theta)
                np.savez(logdir / "best_policy.npz", theta=ga.best_theta, input_dim=ga.input_dim,
                         hidden_sizes=ga.hidden, fitness=ga.best_fitness, generation=gen)
                export_torchscript(best, args.output)
                print(f"  generation {gen}: new best {ga.best_fitness:.1f}, {len(league)} in the league")
            else:
                stalled += 1
                if ga.mut_rate > args.mutation_rate:
                    ga.decay_mutation(args.mutation_rate, args.mutation_scale)

            if args.opponent == "curriculum" and phase < 2:
                streak = streak + 1 if stats["best"] >= thresholds[phase] else 0
                if streak >= args.phase_window:
                    phase, streak = phase + 1, 0
                    ga.best_fitness = -np.inf  # scores against other opponents don't compare
                    print(f"  generation {gen}: moving on to {PHASES[phase]}")

            if not args.no_auto_restart and stalled >= args.plateau_gens and gen < args.generations - 20:
                restarts, stalled = restarts + 1, 0
                save_checkpoint(logdir / f"pre_restart_{restarts}_gen{gen:04d}.npz", ga, phase, streak, league, history)
                ga.restart()
                print(f"  generation {gen}: no progress for {args.plateau_gens} generations, restart {restarts}")

            if gen % 5 == 0 or gen == first:
                per_gen = (time.time() - start) / 60 / (gen - first + 1)
                print(f"  generation {gen}/{args.generations}  best {stats['best']:7.1f}  mean {stats['mean']:7.1f}  "
                      f"all-time {stats['all_time_best']:7.1f}  {per_gen * (args.generations - gen):.0f} min left",
                      flush=True)
            if gen % args.save_every == 0:
                save_checkpoint(logdir / f"full_checkpoint_gen{gen:04d}.npz", ga, phase, streak, league, history)
                for old in sorted(logdir.glob("full_checkpoint_gen*.npz"))[:-10]:
                    old.unlink()

    (logdir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Done. Best {ga.best_fitness:.1f}, {restarts} restarts, model in {args.output}, logs in {logdir}")


def run(kind, args, one_hot, **extra):
    """Set up a population of the given kind from the options and train it."""
    np.random.seed(args.seed)
    ga = kind(input_size(one_hot), pop_size=args.population, elite=args.elite, tourney=args.tournament,
              mut_rate=args.mutation_rate, mut_scale=args.mutation_scale, crossover_p=args.crossover,
              hidden=args.hidden, **extra)
    train(ga, args, one_hot)
