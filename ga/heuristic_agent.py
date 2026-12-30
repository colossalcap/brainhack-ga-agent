"""The rule-based opponent: it collects tiles with A* and bombs enemies in range.

It needs no training. It builds a map from what it sees, avoids bombs, walks to the
best tile it knows and otherwise explores.

Known fault: `see` reads the view with its two axes the wrong way round, and the map
is written as [y, x] but read as [x, y]. So the bot often heads for tiles that are not
there. It is left this way because the published results were measured against it.
"""

from __future__ import annotations

import heapq

import numpy as np

FORWARD, BACKWARD, LEFT, RIGHT, STAY, BOMB = range(6)
MOVES = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # by direction: right, down, left, up
UNKNOWN, EMPTY, RECON, MISSION, RESOURCE = range(5)
PRIORITY = {RECON: 1, MISSION: 3, RESOURCE: 2}
BLAST_RADIUS = 2
MEMORY = 5  # steps for which a seen enemy still counts


class HeuristicAgent:
    def __init__(self, team_id=0, grid_size=16):
        self.team_id, self.grid_size = team_id, grid_size
        self.reset()

    def reset(self):
        """Forget everything, for a new game."""
        self.seen = np.zeros((self.grid_size, self.grid_size), bool)
        self.tiles = np.full((self.grid_size, self.grid_size), UNKNOWN)
        self.enemies = {}  # cell: step it was last seen there
        self.danger = set()  # cells that a visible bomb can reach
        self.position, self.direction = (0, 0), 0
        self.step = self.stuck = 0
        self.path, self.target = [], None

    def act(self, obs):
        """The next action, 0 to 5."""
        self.step += 1
        before, self.position = self.position, (int(obs["location"][0]), int(obs["location"][1]))
        self.direction = int(obs["direction"])
        self.stuck = self.stuck + 1 if self.position == before and self.step > 1 else max(0, self.stuck - 1)
        self.see(np.asarray(obs["agent_viewcone"]))
        legal = obs["action_mask"]
        if legal[BOMB] and self.enemy_in_range():
            return BOMB
        for choose in (self.flee, self.collect, self.explore):
            action = choose(legal)
            if action is not None:
                return action
        return STAY

    # What it knows

    def inside(self, x, y):
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def see(self, view):
        """Add the current view to the map. The channels are listed in til_environment/observation.py."""
        self.danger.clear()
        (px, py), (ax, ay) = self.position, MOVES[self.direction]
        rows, columns, _ = view.shape
        for row, column in np.argwhere(view[:, :, 0] >= 0.5):
            across, along = int(column) - columns // 2, int(row) - rows // 2
            x, y = px + across * ax - along * ay, py + across * ay + along * ax
            if not self.inside(x, y):
                continue
            cell = view[row, column]
            self.seen[y, x] = True
            for kind, channel in ((MISSION, 7), (RESOURCE, 8), (RECON, 6), (EMPTY, 5)):
                if cell[channel] > 0.5:
                    self.tiles[y, x] = kind
                    break
            if cell[10] > 0.5:
                self.enemies[x, y] = self.step
            if cell[17] > 0.5 or cell[18] > 0.5:
                self.danger.update(
                    (x + d * dx, y + d * dy) for dx, dy in MOVES for d in range(BLAST_RADIUS + 1))

    def enemy_in_range(self):
        px, py = self.position
        return any(
            self.step - step <= MEMORY and min(abs(x - px), abs(y - py)) == 0
            and max(abs(x - px), abs(y - py)) <= BLAST_RADIUS
            for (x, y), step in self.enemies.items())

    # What it does

    def flee(self, legal):
        """Step out of a bomb's reach."""
        if self.position not in self.danger:
            return None
        (px, py), (dx, dy) = self.position, MOVES[self.direction]
        for action, x, y in ((FORWARD, px + dx, py + dy), (BACKWARD, px - dx, py - dy)):
            if legal[action] and self.inside(x, y) and (x, y) not in self.danger:
                return action
        return None

    def collect(self, legal):
        """Walk to the best known tile."""
        if self.path and self.tiles[self.target] >= RECON:
            if self.path[0] == self.position and len(self.path) > 1:
                self.path.pop(0)
            if self.path[0] != self.position:
                return self.walk_to(self.path[0], legal)
        self.path, self.target = [], None

        target = self.best_tile()
        if target is None:
            return None
        path = self.find_path(target)
        if len(path) < 2:  # out of reach, or already there
            self.tiles[target] -= 1
            return None
        self.path, self.target = path[1:], target
        return self.walk_to(self.path[0], legal)

    def explore(self, legal):
        """Walk to the nearest cell it has not seen."""
        unknown = [(x, y) for x, y in np.argwhere(~self.seen).tolist()]
        if unknown:
            target = min(unknown, key=self.distance)
            path = self.find_path(target)
            if len(path) >= 2:
                return self.walk_to(path[1], legal)
            self.seen[target] = True
        if self.stuck > 3 and not legal[RIGHT]:  # frozen, not stuck
            self.stuck = 0
        order = (FORWARD, LEFT, RIGHT) if self.stuck <= 3 else (RIGHT,)
        return next((a for a in order if legal[a]), None)

    # Finding the way

    def distance(self, cell, other=None):
        x, y = other or self.position
        return abs(cell[0] - x) + abs(cell[1] - y)

    def best_tile(self):
        """The most valuable tile, less one point for every step away."""
        tiles = [(x, y) for x, y in np.argwhere(self.tiles >= RECON).tolist() if (x, y) not in self.danger]
        worth = {t: 10 * PRIORITY[int(self.tiles[t])] - self.distance(t) for t in tiles}
        best = max(worth, key=worth.get, default=None)
        return best if best and worth[best] > -1 else None

    def find_path(self, goal):
        """A* over the grid, around dangerous cells. Walls are not considered."""
        queue, came_from, cost = [(0, self.position)], {}, {self.position: 0}
        while queue:
            _, cell = heapq.heappop(queue)
            if cell == goal:
                path = [cell]
                while cell in came_from:
                    cell = came_from[cell]
                    path.append(cell)
                return path[::-1]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                after = cell[0] + dx, cell[1] + dy
                if not self.inside(*after) or after in self.danger:
                    continue
                if cost[cell] + 1 < cost.get(after, 999):
                    came_from[after], cost[after] = cell, cost[cell] + 1
                    heapq.heappush(queue, (cost[after] + self.distance(after, goal), after))
        return []

    def walk_to(self, cell, legal):
        """Face a neighbouring cell, then step onto it."""
        dx, dy = cell[0] - self.position[0], cell[1] - self.position[1]
        wanted = MOVES.index((np.sign(dx), 0) if dx else (0, np.sign(dy)))
        order = {0: (FORWARD, LEFT, RIGHT), 1: (RIGHT, FORWARD), 2: (RIGHT, LEFT, FORWARD), 3: (LEFT, FORWARD)}
        return next((a for a in order[(wanted - self.direction) % 4] if legal[a]), STAY)
