"""Save the fixed Novice map from the organisers' game as map.npz.

Every Novice game uses the same map, start positions and tiles, so the fast
simulator can load them once instead of generating them each time.
"""

import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from til_environment.config import default_config
from til_environment.dynamics import Dynamics

N = 16
MOVES = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # right, down, left, up


def pose_distances(right, down):
    """Fewest actions from every (cell, direction) to every cell, walls intact."""
    def blocked(x, y, d):
        dx, dy = MOVES[d]
        nx, ny = x + dx, y + dy
        if not (0 <= nx < N and 0 <= ny < N):
            return True
        return [right[x, y], down[x, y], right[nx, ny], down[nx, ny]][d]

    # Search backwards from each target cell over (cell, direction) poses.
    back = [[] for _ in range(N * N * 4)]
    for x in range(N):
        for y in range(N):
            for d in range(4):
                s = (x * N + y) * 4 + d
                back[(x * N + y) * 4 + (d + 1) % 4].append(s)
                back[(x * N + y) * 4 + (d + 3) % 4].append(s)
                for m in (d, (d + 2) % 4):
                    if not blocked(x, y, m):
                        dx, dy = MOVES[m]
                        back[((x + dx) * N + y + dy) * 4 + d].append(s)
    out = np.full((N * N * 4, N * N), 255, np.uint8)
    for c in range(N * N):
        dist = {c * 4 + d: 0 for d in range(4)}
        queue = deque(dist)
        while queue:
            s = queue.popleft()
            for p in back[s]:
                if p not in dist:
                    dist[p] = dist[s] + 1
                    queue.append(p)
        for s, v in dist.items():
            out[s, c] = v
    return out


def main():
    cfg = default_config()
    cfg.env.novice = True
    dyn = Dynamics(cfg)
    dyn.reset(0)
    reg, state = dyn.registry, dyn.arena_state._state
    kind = np.zeros(N * N, np.int8)  # 0 none, 1 recon, 2 mission, 3 resource
    for k, group in ((1, reg.recons()), (2, reg.missions()), (3, reg.resources())):
        for e in group:
            kind[int(e.position[0]) * N + int(e.position[1])] = k
    agents = [reg.get(f"agent_{i}") for i in range(6)]
    bases = [reg.bases(i)[0] for i in range(6)]
    right, down = (state & 1).astype(bool), ((state >> 1) & 1).astype(bool)
    np.savez_compressed(
        Path(__file__).with_name("map.npz"),
        right=right,
        down=down,
        right_soft=((state >> 4) & 1).astype(bool),
        down_soft=((state >> 5) & 1).astype(bool),
        kind=kind,
        respawn=dyn.respawn_map.reshape(-1).astype(np.int32),
        start=np.array([int(a.position[0]) * N + int(a.position[1]) for a in agents]),
        facing=np.array([int(a.direction) for a in agents]),
        base=np.array([int(b.position[0]) * N + int(b.position[1]) for b in bases]),
        dist=pose_distances(right, down),
    )


if __name__ == "__main__":
    main()
