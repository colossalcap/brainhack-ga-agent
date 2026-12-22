"""
heuristic_agent.py — Rule-based AE agent using A* pathfinding and combat logic.

This agent works without training and is designed for the Novice track (fixed map).
It builds an internal map from viewcone observations over time, then uses A*
to navigate toward valuable tiles and places bombs when enemies are in range.

Key behaviors:
  1. Build & maintain an internal 16×16 map from viewcone observations
  2. A* pathfinding to nearest valuable tile (missions > resources > recon)
  3. Place bombs when enemies are within blast radius (2 cells)
  4. Evade bombs — don't walk into cells that will explode
  5. Use action masks to avoid illegal moves
"""

from __future__ import annotations

import heapq
from enum import IntEnum
from typing import Optional

import numpy as np


# ── Action constants (must match the environment) ───────────────────────
class Action(IntEnum):
    FORWARD = 0
    BACKWARD = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4
    PLACE_BOMB = 5


# ── Direction constants ─────────────────────────────────────────────────
class Direction(IntEnum):
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


# Direction → (dx, dy) movement delta
DIRECTION_DELTA = {
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.UP: (0, -1),
}

# Which direction you face after turning LEFT/RIGHT
TURN_LEFT = {
    Direction.RIGHT: Direction.UP,
    Direction.UP: Direction.LEFT,
    Direction.LEFT: Direction.DOWN,
    Direction.DOWN: Direction.RIGHT,
}
TURN_RIGHT = {
    Direction.RIGHT: Direction.DOWN,
    Direction.DOWN: Direction.LEFT,
    Direction.LEFT: Direction.UP,
    Direction.UP: Direction.RIGHT,
}

# Priority for collectible tiles (higher = more valuable)
TILE_PRIORITY = {
    "TILE_MISSION": 3,
    "TILE_RESOURCE": 2,
    "TILE_RECON": 1,
    "TILE_EMPTY": 0,
}

# Blast radius of bombs
BLAST_RADIUS = 2
BOMB_TIMER = 4  # steps until detonation


class HeuristicAgent:
    """Rule-based Bomberman agent that builds a map and uses A* pathfinding."""

    def __init__(self, team_id: int = 0, grid_size: int = 16):
        self.team_id = team_id
        self.grid_size = grid_size

        # ── Internal state ─────────────────────────────────────────────
        # Known map: grid_size × grid_size, each cell is a dict of known properties
        # 0 = unknown, 1 = empty/walkable, 2 = wall, 3 = destructible wall
        self.map: np.ndarray = np.zeros((grid_size, grid_size), dtype=np.int32)
        # Tile types on known cells: 0=unknown, 1=empty, 2=recon, 3=mission, 4=resource
        self.tiles: np.ndarray = np.zeros((grid_size, grid_size), dtype=np.int32)
        # Last-seen enemy positions: dict of enemy_idx → (x, y, step_seen)
        self.enemy_positions: dict[int, tuple[int, int, int]] = {}
        # Known bomb positions: set of (x, y, timer, team)
        self.bombs: list[tuple[int, int, int, int]] = []
        # Own position and direction
        self.position: tuple[int, int] = (0, 0)
        self.direction: int = Direction.RIGHT
        self.health: float = 60.0
        self.team_bombs: int = 0
        self.team_resources: float = 0.0
        self.step: int = 0
        self.base_location: tuple[int, int] = (0, 0)

        # ── Exploration / pathfinding state ────────────────────────────
        self.current_path: list[tuple[int, int]] = []
        self.path_target: Optional[tuple[int, int]] = None
        self.stuck_counter: int = 0
        self.last_position: tuple[int, int] = (0, 0)

        # ── Danger zones: cells that will be hit by a bomb blast ───────
        self.danger_cells: set[tuple[int, int]] = set()
        # Cells that are safe to stand on (no imminent explosion)
        self.safe_cells: set[tuple[int, int]] = set()

    # ── Public API ─────────────────────────────────────────────────────
    def reset(self) -> None:
        """Reset all internal state for a new round."""
        self.map.fill(0)
        self.tiles.fill(0)
        self.enemy_positions.clear()
        self.bombs.clear()
        self.position = (0, 0)
        self.direction = Direction.RIGHT
        self.health = 60.0
        self.team_bombs = 0
        self.team_resources = 0.0
        self.step = 0
        self.base_location = (0, 0)
        self.current_path = []
        self.path_target = None
        self.stuck_counter = 0
        self.last_position = (0, 0)
        self.danger_cells.clear()
        self.safe_cells.clear()

    def act(self, observation: dict) -> int:
        """Return the next action (0–5) given the current observation."""
        self.step += 1
        self._update_state(observation)

        action_mask = observation.get("action_mask", [1] * 6)

        # 1. COMBAT: Place bomb if enemy is in blast range and we have bombs
        combat_action = self._try_place_bomb(action_mask)
        if combat_action is not None:
            return combat_action

        # 2. EVADE: If we're in danger, move to safety
        evade_action = self._try_evade(action_mask)
        if evade_action is not None:
            return evade_action

        # 3. COLLECT: Move toward the nearest valuable tile
        collect_action = self._move_to_target(action_mask)
        if collect_action is not None:
            return collect_action

        # 4. EXPLORE: Move toward unknown areas
        explore_action = self._explore(action_mask)
        if explore_action is not None:
            return explore_action

        # 5. DEFAULT: Stay or pick any legal action
        return self._default_action(action_mask)

    # ── State Update ───────────────────────────────────────────────────
    @staticmethod
    def _safe_float(value, default: float = 0.0) -> float:
        """Safely extract a float from a value that may be scalar, list, or array."""
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return float(value)
        if hasattr(value, '__len__') and hasattr(value, '__getitem__'):
            try:
                return float(value[0]) if len(value) > 0 else default
            except (IndexError, TypeError):
                return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_int(value, default: int = 0) -> int:
        """Safely extract an int from a value that may be scalar, list, or array."""
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return int(value)
        if hasattr(value, '__len__') and hasattr(value, '__getitem__'):
            try:
                return int(value[0]) if len(value) > 0 else default
            except (IndexError, TypeError):
                return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _update_state(self, obs: dict) -> None:
        """Update internal map and state from a new observation."""
        self.last_position = self.position

        # Update scalar state
        self.direction = self._safe_int(obs.get("direction", self.direction))
        loc = obs.get("location", [0, 0])
        if hasattr(loc, '__getitem__'):
            self.position = (int(loc[0]), int(loc[1]))
        self.health = self._safe_float(obs.get("health"), 60.0)
        self.team_bombs = self._safe_int(obs.get("team_bombs"), 0)
        self.team_resources = self._safe_float(obs.get("team_resources"), 0.0)
        base_loc = obs.get("base_location", [0, 0])
        if hasattr(base_loc, '__getitem__'):
            self.base_location = (int(base_loc[0]), int(base_loc[1]))

        # Detect stuck
        if self.position == self.last_position and self.step > 1:
            self.stuck_counter += 1
        else:
            self.stuck_counter = max(0, self.stuck_counter - 1)

        # Parse viewcone to update internal map
        viewcone = obs.get("agent_viewcone", None)
        if viewcone is not None:
            self._parse_viewcone(np.array(viewcone))

        # Update danger zones from known bombs
        self._update_danger_zones()

    def _parse_viewcone(self, viewcone: np.ndarray) -> None:
        """Parse the 7×5×25 viewcone tensor into internal map state."""
        # Viewcone shape: (H, W, 25) where H=7, W=5
        # Channel indices (from ViewChannel enum):
        #   0: VISIBLE, 1-4: WALL_*, 5: TILE_EMPTY, 6: TILE_RECON,
        #   7: TILE_MISSION, 8: TILE_RESOURCE, 9: ALLY_AGENT, 10: ENEMY_AGENT,
        #   11: ALLY_BASE, 12: ENEMY_BASE, 13-16: DESTR_WALL_*,
        #   17: ALLY_BOMB, 18: ENEMY_BOMB, 19: ALLY_BOMB_TIMER, 20: ENEMY_BOMB_TIMER,
        #   21: ALLY_AGENT_HEALTH, 22: ENEMY_AGENT_HEALTH,
        #   23: ALLY_BASE_HEALTH, 24: ENEMY_BASE_HEALTH

        H, W, _ = viewcone.shape
        center_x, center_y = W // 2, H // 2  # agent is at center of viewcone

        # Clear bomb tracking for this step (will be repopulated)
        self.bombs.clear()

        for vy in range(H):
            for vx in range(W):
                if viewcone[vy, vx, 0] < 0.5:  # Not visible
                    continue

                # Convert viewcone coords to world coords
                wx, wy = self._viewcone_to_world(vx, vy, center_x, center_y)

                if not (0 <= wx < self.grid_size and 0 <= wy < self.grid_size):
                    continue

                # ── Map walls ──────────────────────────────────────────
                # Check if any wall edge exists on this cell
                has_wall_right = viewcone[vy, vx, 1] > 0.5
                has_wall_down = viewcone[vy, vx, 2] > 0.5
                has_wall_left = viewcone[vy, vx, 3] > 0.5
                has_wall_up = viewcone[vy, vx, 4] > 0.5

                has_destr_right = viewcone[vy, vx, 13] > 0.5
                has_destr_down = viewcone[vy, vx, 14] > 0.5
                has_destr_left = viewcone[vy, vx, 15] > 0.5
                has_destr_up = viewcone[vy, vx, 16] > 0.5

                # A cell is walkable if it's visible and not blocked by walls on all sides?
                # Actually, the cell itself is walkable if it's visible. Walls are edges.
                # For our purposes, we mark cells as walkable (1) unless blocked.
                if self.map[wy, wx] == 0:
                    self.map[wy, wx] = 1  # Mark as empty/walkable

                # ── Map tile types ─────────────────────────────────────
                if viewcone[vy, vx, 7] > 0.5:
                    self.tiles[wy, wx] = 3  # MISSION
                elif viewcone[vy, vx, 8] > 0.5:
                    self.tiles[wy, wx] = 4  # RESOURCE
                elif viewcone[vy, vx, 6] > 0.5:
                    self.tiles[wy, wx] = 2  # RECON
                elif viewcone[vy, vx, 5] > 0.5:
                    self.tiles[wy, wx] = 1  # EMPTY

                # ── Track enemies ──────────────────────────────────────
                if viewcone[vy, vx, 10] > 0.5:  # ENEMY_AGENT
                    # Use position as a simple key
                    enemy_key = wx * self.grid_size + wy
                    self.enemy_positions[enemy_key] = (wx, wy, self.step)

                # ── Track bombs ────────────────────────────────────────
                if viewcone[vy, vx, 17] > 0.5:  # ALLY_BOMB
                    timer = int(viewcone[vy, vx, 19])
                    self.bombs.append((wx, wy, timer, self.team_id))
                elif viewcone[vy, vx, 18] > 0.5:  # ENEMY_BOMB
                    timer = int(viewcone[vy, vx, 20])
                    self.bombs.append((wx, wy, timer, -1))

    def _viewcone_to_world(self, vx: int, vy: int, cx: int, cy: int) -> tuple[int, int]:
        """Convert viewcone coordinates to world coordinates based on agent position and direction."""
        # Viewcone is centered on agent. Agent is at (cx, cy) in viewcone space.
        # dx, dy relative to center in viewcone space
        dx = vx - cx
        dy = vy - cy

        px, py = self.position

        match self.direction:
            case Direction.RIGHT:
                return (px + dx, py + dy)
            case Direction.DOWN:
                return (px - dy, py + dx)
            case Direction.LEFT:
                return (px - dx, py - dy)
            case Direction.UP:
                return (px + dy, py - dx)

    def _update_danger_zones(self) -> None:
        """Compute cells that will be hit by bomb blasts soon."""
        self.danger_cells.clear()

        for bx, by, timer, _team in self.bombs:
            if timer <= 0:
                continue
            # The bomb will explode in `timer` steps
            # Blast extends BLAST_RADIUS in all 4 cardinal directions
            # But is blocked by walls

            # Mark the blast cells (simplified: mark all cells in cross pattern)
            # In practice, we should check for walls, but we don't have full wall info
            # So we mark the cross pattern and let pathfinding avoid them
            blast_cells = [(bx, by)]
            for d in range(1, BLAST_RADIUS + 1):
                blast_cells.append((bx + d, by))
                blast_cells.append((bx - d, by))
                blast_cells.append((bx, by + d))
                blast_cells.append((bx, by - d))

            for cell in blast_cells:
                if 0 <= cell[0] < self.grid_size and 0 <= cell[1] < self.grid_size:
                    self.danger_cells.add(cell)

        # Also mark cells adjacent to bombs as dangerous (safety margin)
        for bx, by, timer, _team in self.bombs:
            if timer <= 1:  # About to explode
                for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
                               (2, 0), (-2, 0), (0, 2), (0, -2)]:
                    nx, ny = bx + dx, by + dy
                    if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                        self.danger_cells.add((nx, ny))

    # ── Combat ─────────────────────────────────────────────────────────
    def _try_place_bomb(self, action_mask: list[int]) -> Optional[int]:
        """Try to place a bomb if enemies are in blast range."""
        if action_mask[Action.PLACE_BOMB] == 0:
            return None
        if self.team_bombs <= 0:
            return None

        # Check if any known enemy is within blast radius (Manhattan distance ≤ 2
        # and aligned on same row or column)
        px, py = self.position
        for enemy_key, (ex, ey, step_seen) in self.enemy_positions.items():
            # Only consider enemies seen recently (within last 5 steps)
            if self.step - step_seen > 5:
                continue

            # Enemy must be on same row or column for bomb to hit
            if ex == px and abs(ey - py) <= BLAST_RADIUS:
                return Action.PLACE_BOMB
            if ey == py and abs(ex - px) <= BLAST_RADIUS:
                return Action.PLACE_BOMB

        # Also bomb destructible walls near enemies or resources
        # Check if there's a destructible wall adjacent that would open up a path
        # to a mission tile

        return None

    # ── Evasion ────────────────────────────────────────────────────────
    def _try_evade(self, action_mask: list[int]) -> Optional[int]:
        """If we're in a danger cell, move to a safe adjacent cell."""
        px, py = self.position

        if (px, py) not in self.danger_cells:
            return None

        # We're in danger! Find a safe adjacent cell and move there.
        safe_moves = []
        for action, dx, dy in self._get_movement_options():
            if action_mask[action] == 0:
                continue
            nx, ny = px + dx, py + dy
            if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                continue
            if (nx, ny) not in self.danger_cells:
                safe_moves.append((action, nx, ny))

        if safe_moves:
            # Pick the safe move that gets us furthest from danger
            best_action = safe_moves[0][0]
            return best_action

        return None

    # ── Collection / Pathfinding ───────────────────────────────────────
    def _move_to_target(self, action_mask: list[int]) -> Optional[int]:
        """Find nearest valuable tile and move toward it."""
        px, py = self.position

        # If we have a valid path, follow it
        if self.current_path and len(self.current_path) > 0:
            # Check if the path target is still valuable
            if self.path_target is not None:
                tx, ty = self.path_target
                if self.tiles[tx, ty] >= 2:  # Still has a collectible
                    next_cell = self.current_path[0]
                    if next_cell == (px, py) and len(self.current_path) > 1:
                        self.current_path.pop(0)
                        next_cell = self.current_path[0]
                    if next_cell != (px, py):
                        return self._move_toward(next_cell, action_mask)

            # Path is stale, clear it
            self.current_path = []
            self.path_target = None

        # Find the nearest valuable tile
        target = self._find_best_target()
        if target is None:
            return None

        # Compute path to target
        path = self._astar(self.position, target)
        if path is None or len(path) < 2:
            # Can't reach or already there — clear this tile from consideration
            tx, ty = target
            self.tiles[tx, ty] = max(0, self.tiles[tx, ty] - 1)
            return None

        self.current_path = path[1:]  # Skip current position
        self.path_target = target

        next_cell = self.current_path[0]
        return self._move_toward(next_cell, action_mask)

    def _find_best_target(self) -> Optional[tuple[int, int]]:
        """Find the most valuable reachable tile."""
        px, py = self.position
        best_target = None
        best_score = -1
        best_dist = 999

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                tile_type = self.tiles[x, y]
                if tile_type < 2:  # Unknown or empty — skip
                    continue
                if (x, y) in self.danger_cells:
                    continue

                priority = TILE_PRIORITY.get(
                    {2: "TILE_RECON", 3: "TILE_MISSION", 4: "TILE_RESOURCE"}.get(tile_type, "TILE_EMPTY"),
                    0,
                )
                if priority == 0:
                    continue

                dist = abs(x - px) + abs(y - py)
                # Score: prioritize high-value tiles that are close
                score = priority * 10 - dist

                if score > best_score:
                    best_score = score
                    best_target = (x, y)
                    best_dist = dist

        return best_target

    def _astar(
        self, start: tuple[int, int], goal: tuple[int, int]
    ) -> Optional[list[tuple[int, int]]]:
        """A* pathfinding from start to goal on the known map."""
        if start == goal:
            return [start]

        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start: 0}

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            for neighbor in self._get_neighbors(current):
                tentative_g = g_score.get(current, 999) + 1

                if tentative_g < g_score.get(neighbor, 999):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))

        return None  # No path found

    def _get_neighbors(self, cell: tuple[int, int]) -> list[tuple[int, int]]:
        """Get walkable neighbors of a cell."""
        x, y = cell
        neighbors = []

        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                continue
            # Can walk if map says walkable (1) or unknown (0 — assume walkable)
            if self.map[nx, ny] <= 1:
                # Avoid danger zones unless this is our current cell
                if (nx, ny) not in self.danger_cells or (nx, ny) == (x, y):
                    neighbors.append((nx, ny))

        return neighbors

    def _heuristic(self, a: tuple[int, int], b: tuple[int, int]) -> float:
        """Manhattan distance heuristic."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # ── Exploration ────────────────────────────────────────────────────
    def _explore(self, action_mask: list[int]) -> Optional[int]:
        """Move toward the nearest unknown cell."""
        px, py = self.position

        # Find nearest unknown cell
        best_target = None
        best_dist = 999

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.map[x, y] == 0:  # Unknown
                    dist = abs(x - px) + abs(y - py)
                    if dist < best_dist:
                        best_dist = dist
                        best_target = (x, y)

        if best_target is None:
            # Map is fully explored, wander
            return self._wander(action_mask)

        path = self._astar(self.position, best_target)
        if path is None or len(path) < 2:
            self.map[best_target[0], best_target[1]] = 1  # Mark as explored/empty
            return self._wander(action_mask)

        next_cell = path[1]  # path[0] is current position
        return self._move_toward(next_cell, action_mask)

    def _wander(self, action_mask: list[int]) -> Optional[int]:
        """Random-ish exploration when nothing better to do."""
        # If stuck, try turning
        if self.stuck_counter > 3:
            if action_mask[Action.RIGHT]:
                return Action.RIGHT
            if action_mask[Action.LEFT]:
                return Action.LEFT
            self.stuck_counter = 0

        # Prefer forward movement
        if action_mask[Action.FORWARD]:
            return Action.FORWARD
        if action_mask[Action.LEFT]:
            return Action.LEFT
        if action_mask[Action.RIGHT]:
            return Action.RIGHT

        return None

    # ── Movement Helpers ───────────────────────────────────────────────
    def _get_movement_options(self) -> list[tuple[int, int, int, int]]:
        """Return list of (action, dx, dy) for all movement actions based on current direction."""
        dx, dy = DIRECTION_DELTA[self.direction]
        return [
            (Action.FORWARD, dx, dy),
            (Action.BACKWARD, -dx, -dy),
            (Action.LEFT, 0, 0),   # LEFT/RIGHT are turns, not moves
            (Action.RIGHT, 0, 0),
        ]

    def _move_toward(self, target: tuple[int, int], action_mask: list[int]) -> Optional[int]:
        """Pick the best action to move toward a target cell."""
        px, py = self.position
        tx, ty = target

        # Determine which direction to face/move
        dx = tx - px
        dy = ty - py

        # We need to either move or turn to face the target
        desired_dx = 1 if dx > 0 else (-1 if dx < 0 else 0)
        desired_dy = 1 if dy > 0 else (-1 if dy < 0 else 0)

        # Determine which direction we WANT to face
        if desired_dx == 1:
            desired_dir = Direction.RIGHT
        elif desired_dx == -1:
            desired_dir = Direction.LEFT
        elif desired_dy == 1:
            desired_dir = Direction.DOWN
        elif desired_dy == -1:
            desired_dir = Direction.UP
        else:
            # Already at target
            return Action.STAY

        # If already facing the right direction, move forward
        if self.direction == desired_dir:
            if action_mask[Action.FORWARD]:
                return Action.FORWARD
            # Forward blocked — maybe turn and try another way
            if action_mask[Action.LEFT]:
                return Action.LEFT
            if action_mask[Action.RIGHT]:
                return Action.RIGHT
            return Action.STAY

        # Need to turn to face the right direction
        # Figure out if LEFT or RIGHT is shorter
        dirs = list(Direction)
        cur_idx = dirs.index(Direction(self.direction))
        desired_idx = dirs.index(desired_dir)
        diff = (desired_idx - cur_idx) % 4

        if diff == 1:  # RIGHT is shorter
            if action_mask[Action.RIGHT]:
                return Action.RIGHT
        elif diff == 3:  # LEFT is shorter
            if action_mask[Action.LEFT]:
                return Action.LEFT
        else:  # diff == 2 (opposite) — pick either
            if action_mask[Action.RIGHT]:
                return Action.RIGHT
            if action_mask[Action.LEFT]:
                return Action.LEFT

        # Can't turn? Try forward anyway
        if action_mask[Action.FORWARD]:
            return Action.FORWARD
        return Action.STAY

    def _default_action(self, action_mask: list[int]) -> int:
        """Pick the safest legal action."""
        # Prefer STAY over invalid actions
        if action_mask[Action.STAY]:
            return Action.STAY
        if action_mask[Action.FORWARD]:
            return Action.FORWARD
        if action_mask[Action.RIGHT]:
            return Action.RIGHT
        if action_mask[Action.LEFT]:
            return Action.LEFT
        if action_mask[Action.BACKWARD]:
            return Action.BACKWARD
        return Action.STAY
