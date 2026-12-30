"""The hackathon version: its network, its trainers and the class that plays it in the container."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from evaluation import OPPONENTS, Weights, evaluate, fitness, play, Game
from heuristic_agent import HeuristicAgent
from network import MLPPolicy, Player, export_torchscript, flatten, input_size, load_player
from train_ga import GeneticAlgorithm
from train_ga_v2 import GeneticAlgorithmV2
from training import opponents_for

ROOT = Path(__file__).resolve().parent.parent


def observation(step=0, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "agent_viewcone": rng.random((7, 5, 25), np.float32), "direction": 2, "location": np.array([3, 12]),
        "health": np.array([40.0]), "team_bombs": 4, "action_mask": np.array([1, 0, 1, 1, 1, 1]), "step": step,
    }


@pytest.mark.parametrize("one_hot, size", [(False, 1761), (True, 1764)])
def test_input_size(one_hot, size):
    assert input_size(one_hot) == size
    assert len(flatten(observation(), np.zeros((7, 5, 25)), one_hot)) == size


@pytest.mark.parametrize("one_hot", [False, True])
def test_exported_model_plays_the_same_in_the_container(one_hot, tmp_path, monkeypatch):
    np.random.seed(1)
    policy = MLPPolicy(input_size(one_hot), (16, 8))
    export_torchscript(policy, tmp_path / "model.pt")
    monkeypatch.setenv("AE_MODEL_PATH", str(tmp_path / "model.pt"))
    spec = importlib.util.spec_from_file_location("ae_manager", ROOT / "agent" / "ae_manager.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trained, loaded, container = Player(policy.forward, one_hot), load_player(tmp_path / "model.pt"), module.AEManager()
    assert loaded.one_hot == one_hot
    for step in range(20):
        obs = observation(step % 10, seed=step)  # the second round starts at step 10
        assert trained.act(obs) == loaded.act(obs) == container.ae(obs)


@pytest.mark.parametrize("kind", [GeneticAlgorithm, GeneticAlgorithmV2])
def test_elite_come_first_and_survive_a_restart(kind):
    np.random.seed(2)
    ga = kind(20, pop_size=30, elite=5, hidden=(4,))
    scores = np.random.randn(30)
    best = [ga.pop[i] for i in np.argsort(-scores)[:5]]
    ga.step(scores)
    assert all(np.array_equal(a, b) for a, b in zip(ga.pop, best))
    ga.restart()
    assert len(ga.pop) == 30
    assert all(np.array_equal(a, b) for a, b in zip(ga.pop, best))
    assert np.array_equal(ga.best_theta, best[0])


def test_opponents_get_harder():
    league = ["champion"]
    assert opponents_for("curriculum", 0, 3, league, None) == ([], 0)
    assert opponents_for("curriculum", 1, 3, league, None) == ([], OPPONENTS)
    assert opponents_for("curriculum", 2, 3, league, None) == (league, 3)


def test_fitness():
    game = Game(rewards=[5.0, 2.0], actions=[5, 4, 2, 3, 3, 0], cells=[(0, 0), (0, 0), (0, 1)])
    assert fitness(game, Weights(2.0, 0.5, 1.0, 0.1, 80)) == pytest.approx(7 - 2 - 0.5 - 3 + 0.2)


def test_rule_based_opponents_play_the_whole_game(monkeypatch):
    moves = []
    act = HeuristicAgent.act
    monkeypatch.setattr(HeuristicAgent, "act", lambda self, obs: moves.append(self) or act(self, obs))
    theta = MLPPolicy(input_size(False), (4,)).theta
    evaluate((theta, (4,), False, 1, [], OPPONENTS, Weights(0, 0, 0, 0, 80)))
    assert len(moves) == 200 * OPPONENTS
    assert len(set(map(id, moves))) == OPPONENTS


def test_a_game_lasts_200_steps():
    player = Player(MLPPolicy(input_size(True), (4,)).forward, True)
    game = play(player, [None] * OPPONENTS, seed=0)
    assert len(game.actions) == len(game.cells) == 200
