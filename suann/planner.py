"""A* path planner on an occupancy grid, with line-of-sight path smoothing."""

from __future__ import annotations

import heapq
import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .world import BOUND_X, BOUND_Y, GRID, ROBOT_RADIUS, Obstacle

Point = Tuple[float, float]

DEFAULT_INFLATE = ROBOT_RADIUS + 8   # clearance kept from obstacles and walls [px]
WAYPOINT_RADIUS = 12.0               # advance to the next waypoint inside this distance [px]


class AStarPlanner:
    """8-connected A* with a Euclidean heuristic and no corner cutting.

    Parameters
    ----------
    cell:
        Grid cell size in pixels (default 4 px -> 150 x 150 grid).
    """

    def __init__(self, cell: int = 4):
        self.cell = cell
        self.nx = GRID // cell
        self.ny = GRID // cell
        self.occ = np.zeros((self.ny, self.nx), dtype=bool)

    def build(self, obstacles: Iterable[Obstacle], inflate: float = DEFAULT_INFLATE) -> None:
        """Mark out-of-bounds cells and cells inside inflated obstacles as occupied."""
        c = self.cell
        xs = (np.arange(self.nx) * c + c / 2)[None, :].repeat(self.ny, axis=0)
        ys = (np.arange(self.ny) * c + c / 2)[:, None].repeat(self.nx, axis=1)
        inside = ((xs >= BOUND_X[0] + inflate) & (xs <= BOUND_X[1] - inflate) &
                  (ys >= BOUND_Y[0] + inflate) & (ys <= BOUND_Y[1] - inflate))
        occ = ~inside
        for ob in obstacles:
            occ |= ob.contains_grid(xs, ys, margin=inflate)
        self.occ = occ

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        return (min(self.nx - 1, max(0, int(x // self.cell))),
                min(self.ny - 1, max(0, int(y // self.cell))))

    def _free(self, i: int, j: int) -> bool:
        return 0 <= i < self.nx and 0 <= j < self.ny and not self.occ[j, i]

    def plan(self, start_xy: Sequence[float], goal_xy: Sequence[float]) -> List[Point]:
        """Return a list of (x, y) world waypoints from start to goal, or [] if no path.

        A start or goal inside an occupied cell is moved to the nearest free
        cell; the last waypoint is snapped back onto the requested goal.
        """
        si, sj = self._cell(*start_xy)
        gi, gj = self._cell(*goal_xy)
        if not self._free(gi, gj):
            gi, gj = self._nearest_free(gi, gj)
            if gi is None:
                return []
        if not self._free(si, sj):
            si, sj = self._nearest_free(si, sj)
            if si is None:
                return []

        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        openq = [(0.0, (si, sj))]
        g = {(si, sj): 0.0}
        came = {}
        goal = (gi, gj)
        found = False
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == goal:
                found = True
                break
            ci, cj = cur
            for di, dj in nbrs:
                ni, nj = ci + di, cj + dj
                if not self._free(ni, nj):
                    continue
                if di and dj and not (self._free(ci + di, cj) and self._free(ci, cj + dj)):
                    continue  # no corner cutting
                ng = g[cur] + math.hypot(di, dj)
                nd = (ni, nj)
                if ng < g.get(nd, float("inf")):
                    g[nd] = ng
                    came[nd] = cur
                    heapq.heappush(openq, (ng + math.hypot(ni - gi, nj - gj), nd))
        if not found:
            return []

        path = [goal]
        while path[-1] in came:
            path.append(came[path[-1]])
        path.reverse()
        world = [((i + 0.5) * self.cell, (j + 0.5) * self.cell) for i, j in path]
        world[-1] = (float(goal_xy[0]), float(goal_xy[1]))
        return self._simplify(world)

    def _nearest_free(self, i: int, j: int, radius: int = 20):
        for r in range(1, radius):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if self._free(i + di, j + dj):
                        return i + di, j + dj
        return None, None

    def line_of_sight(self, p: Point, q: Point) -> bool:
        """True if the straight segment p-q crosses only free cells."""
        steps = int(max(abs(q[0] - p[0]), abs(q[1] - p[1])) / (self.cell / 2)) + 1
        for k in range(steps + 1):
            t = k / steps
            i, j = self._cell(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
            if not self._free(i, j):
                return False
        return True

    def _simplify(self, pts: List[Point]) -> List[Point]:
        """Greedy string-pulling: keep only turning waypoints with clear line of sight."""
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        anchor = 0
        for k in range(2, len(pts)):
            if not self.line_of_sight(pts[anchor], pts[k]):
                out.append(pts[k - 1])
                anchor = k - 1
        out.append(pts[-1])
        return out


class WaypointFollower:
    """Plans with A* and hands out the current waypoint to a low-level controller.

    This reproduces the global-local scheme of the paper: A* gives waypoints,
    and any controller (pursuit law or an RL policy) drives the robot to the
    current waypoint. Re-planning every ``replan_every`` steps lets it react to
    obstacles that appear or move.
    """

    def __init__(self, obstacles: Iterable[Obstacle] = (), cell: int = 4,
                 inflate: float = DEFAULT_INFLATE, replan_every: int = 12,
                 waypoint_radius: float = WAYPOINT_RADIUS):
        self.planner = AStarPlanner(cell=cell)
        self.obstacles = list(obstacles)
        self.inflate = inflate
        self.replan_every = replan_every
        self.waypoint_radius = waypoint_radius
        self.path: List[Point] = []
        self.index = 0
        self.dirty = True
        self._steps = 0

    def set_obstacles(self, obstacles: Iterable[Obstacle]) -> None:
        self.obstacles = list(obstacles)
        self.dirty = True

    def replan(self, pos: Sequence[float], target: Sequence[float]) -> List[Point]:
        self.planner.build(self.obstacles, inflate=self.inflate)
        self.path = self.planner.plan(tuple(pos), tuple(target))
        self.index = 0
        self.dirty = False
        return self.path

    def current_waypoint(self, pos: Sequence[float], target: Sequence[float]) -> Optional[Point]:
        """Return the waypoint to steer toward now (None if no path exists)."""
        if self.dirty or not self.path or self._steps % self.replan_every == 0:
            self.replan(pos, target)
        self._steps += 1
        if not self.path:
            return None
        while self.index < len(self.path) - 1:
            wx, wy = self.path[self.index]
            if math.hypot(wx - pos[0], wy - pos[1]) < self.waypoint_radius:
                self.index += 1
            else:
                break
        return self.path[self.index]

    def reset(self) -> None:
        self.path, self.index, self.dirty, self._steps = [], 0, True, 0


def pursuit_current(pos: Sequence[float], waypoint: Optional[Point], ease: float = 25.0) -> Tuple[float, float]:
    """Simple pursuit law: unit vector toward the waypoint, scaled down near it."""
    if waypoint is None:
        return 0.0, 0.0
    dx, dy = waypoint[0] - pos[0], waypoint[1] - pos[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return 0.0, 0.0
    mag = min(1.0, dist / ease)
    return dx / dist * mag, dy / dist * mag
