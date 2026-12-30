"""The improved version: the fast game, the saved agents and the match plans."""

from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import arena
import overflow
import policy
import ppo
import sim
import test_sim

IMPROVED = Path(policy.__file__).resolve().parent
AGENTS = [IMPROVED / "champion.npz", *sorted((IMPROVED / "agents").glob("*.npz"))]


def test_fast_game_matches_the_original():
    assert test_sim.main(games=1) == 0


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.stem)
def test_saved_agents_make_legal_moves(path):
    genes = policy.load(path)
    act = ppo.act if len(genes) == ppo.GENES else policy.act
    obs = sim.observe(sim.reset())
    moves, _ = jax.vmap(act, (None, 0, 0, 0))(genes, jnp.arange(sim.TEAMS), obs, policy.new_memories())
    assert np.asarray(obs["mask"])[np.arange(sim.TEAMS), moves].all()


def test_a_grown_network_plays_the_same():
    genes = policy.load(IMPROVED / "champion.npz")
    obs, memory = sim.observe(sim.reset()), policy.new_memories()
    scores = [jax.vmap(policy.judge, (None, 0, 0, 0))(g, jnp.arange(sim.TEAMS), obs, memory)[0]
              for g in (genes, policy.grow(genes))]
    np.testing.assert_allclose(*scores, rtol=1e-4)


def test_ppo_agent_packs_and_unpacks():
    genes = policy.load(IMPROVED / "agents" / "ppo_final.npz")
    assert np.array_equal(ppo.pack(ppo.unpack(genes)), genes)


def test_every_line_up_against_a_rival_is_played_once():
    plan = overflow.line_ups()
    assert Counter(n for n, _ in plan) == {3: 20, 1: 6, 5: 6}
    assert len(set(plan)) == len(plan)


@pytest.mark.parametrize("plan, matches", [
    (arena.qualify_plan(arena.TEAMS), 120), (arena.final_plan(["ours", "a", "b", "c"]), 144)])
def test_arena_seats_are_shared_fairly(plan, matches):
    assert len(plan) == matches
    assert len(set(Counter((seat, bot) for line in plan for seat, bot in enumerate(line)).values())) == 1
