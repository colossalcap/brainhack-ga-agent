"""
advanced_opponent.py: rule-based opponent for the second training phase.

At the event this wrapped a teammate's bot. That bot is not part of this
repository, so this version uses the A* agent in heuristic_agent.py.
"""

from heuristic_agent import HeuristicAgent


class AdvancedHeuristic:
    """Gives HeuristicAgent the act/reset interface the trainers expect."""

    name = "HeuristicAgent"

    def __init__(self, team_id: int = 1, grid_size: int = 16):
        self.team_id = team_id
        self.grid_size = grid_size
        self.reset()

    def act(self, obs) -> int:
        return self.agent.act(obs)

    def reset(self):
        self.agent = HeuristicAgent(team_id=self.team_id, grid_size=self.grid_size)
