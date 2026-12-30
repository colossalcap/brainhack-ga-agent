"""Plays a network in the organisers' game and works out its fitness."""

from __future__ import annotations

import os
import sys
import warnings
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import numpy as np

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
warnings.filterwarnings("ignore", message=".*pkg_resources.*")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from heuristic_agent import HeuristicAgent
from network import MLPPolicy, Player, input_size
from til_environment.bomberman_env import Bomberman
from til_environment.config import default_config

LEFT, RIGHT, STAY, BOMB = 2, 3, 4, 5
OPPONENTS = 5


class Weights(NamedTuple):
    """What is taken off the game score, and the bonus for exploring."""

    bomb: float
    stay: float
    spin: float
    explore: float
    explore_cap: int  # cells beyond this many count for half


class Game(NamedTuple):
    """What our agent did in one game, step by step."""

    rewards: list
    actions: list
    cells: list


def play(player, opponents, seed, frames=None):
    """One full game with `player` in the first seat.

    An opponent of None makes random moves. Pictures of every step are added to
    `frames` when a list is given."""
    cfg = default_config()
    cfg.env.novice = True
    cfg.env.render_mode = None if frames is None else "rgb_array"
    cfg.renderer.window_size = 768
    env = Bomberman(cfg)
    env.reset(seed=seed)
    game = Game([], [], [])
    for agent in env.agent_iter():
        obs, reward, terminated, truncated, _ = env.last()
        seat = int(agent[-1])
        if seat == 0:
            game.rewards.append(float(reward))
        if terminated or truncated:
            env.step(None)
            continue
        bot = player if seat == 0 else opponents[seat - 1]
        action = int(bot.act(obs) if bot else env.action_space(agent).sample())
        if seat == 0:
            game.actions.append(action)
            game.cells.append(tuple(map(int, obs["location"])))
        env.step(action)
        if frames is not None and seat == OPPONENTS:
            frames.append(env.render())
    env.close()
    return game


def longest_run(actions, wanted):
    """The most steps in a row spent on any of the wanted actions."""
    return max((len(list(run)) for hit, run in groupby(a in wanted for a in actions) if hit), default=0)


def fitness(game, weights):
    cells = len(set(game.cells))
    explored = min(cells, weights.explore_cap) + 0.5 * max(0, cells - weights.explore_cap)
    return (
        sum(game.rewards)
        - weights.bomb * game.actions.count(BOMB)
        - weights.stay * game.actions.count(STAY)
        - weights.spin * longest_run(game.actions, (LEFT, RIGHT))
        + weights.explore * explored
    )


def evaluate(job):
    """Mean fitness of one network over several games. Runs in a worker process.

    The first `rule_bots` opponents are rule-based. The others play a past champion,
    picked again for every game, or random moves when there is none yet."""
    theta, hidden, one_hot, rounds, champions, rule_bots, weights = job
    size = input_size(one_hot)
    player = Player(MLPPolicy(size, hidden, theta).forward, one_hot)
    total = 0.0
    for i in range(rounds):
        opponents = [HeuristicAgent(seat + 1) for seat in range(rule_bots)]
        if champions:
            champion = MLPPolicy(size, hidden, champions[np.random.randint(len(champions))])
            opponents += [Player(champion.forward, one_hot) for _ in range(OPPONENTS - rule_bots)]
        opponents += [None] * (OPPONENTS - len(opponents))
        total += fitness(play(player, opponents, seed=i * 997 + 13), weights)
    return total / rounds
