"""Gymnasium environment: point-to-point microrobot navigation driven by SuANN.

Formulation follows Salehi et al., Adv. Intell. Syst. 2026, Sec. 2.5:

* **Action** ``(Ix, Iy)`` in ``[-1, 1]^2``: normalized currents of the two
  orthogonal coil pairs.
* **Observation** (12 values): the current and the four previous per-step
  displacements ``(dx_t, dy_t, ..., dx_{t-4}, dy_{t-4})`` plus the vector from
  the robot to the target ``(tx - x, ty - y)``. Displacements are divided by
  ``disp_scale`` (15 px) and the target vector by the workspace size (600 px).
* **Reward** (Eq. 2): ``R = -a*d_e - b*d_p + g*dd - c*t + l`` with
  ``d_e`` distance to target, ``d_p`` distance to the straight line from the
  episode start to the target, ``dd`` decrease of the distance to target in
  this step, ``t`` the step index; plus ``+80`` when the target is reached and
  ``-1`` when a move is blocked by a wall (or an obstacle).
* **Episode**: starts at (300, 300) with a random target; terminates when the
  robot is within ``reached_radius`` (default 10 px) of the target and is
  truncated after ``max_steps`` (default 300) steps.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .engine import SuANNEngine
from .world import (BOUND_X, BOUND_Y, GRID, REACHED_RADIUS, ROBOT_RADIUS, START_POS,
                    Obstacle, make_obstacles, move_allowed)

HISTORY = 5          # current + 4 previous displacements
DISP_SCALE = 15.0    # px; full current gives ~10-14 px per step
OBS_DISP_CLIP = 5.0  # normalized displacements are clipped to +-5 (only reachable with large noise)

DEFAULT_REWARD = dict(
    alpha=0.0075,       # weight of distance to target
    beta=0.01,          # weight of distance to the straight start-target line
    gamma=0.01,         # weight of progress toward the target
    delta=0.003,        # weight of the time step
    lam=0.001,          # small constant
    goal_bonus=80.0,    # reward on reaching the target
    collision_penalty=-1.0,
)


def point_line_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """Distance from point p to the infinite line through a and b."""
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    n = math.hypot(vx, vy)
    if n < 1e-9:
        return math.hypot(p[0] - ax, p[1] - ay)
    return abs(vx * (p[1] - ay) - vy * (p[0] - ax)) / n


def build_observation(history: Iterable[Tuple[float, float]], pos: Sequence[float],
                      target: Sequence[float], disp_scale: float = DISP_SCALE) -> np.ndarray:
    """Build the 12-D observation. ``history`` is ordered newest first."""
    h = np.clip(np.asarray(list(history), dtype=np.float32).reshape(-1) / disp_scale,
                -OBS_DISP_CLIP, OBS_DISP_CLIP)
    rel = np.array([(target[0] - pos[0]) / GRID, (target[1] - pos[1]) / GRID], dtype=np.float32)
    return np.concatenate([h, rel]).astype(np.float32)


class MicrorobotEnv(gym.Env):
    """Magnetic microrobot navigation with a learned (SuANN) motion model.

    Parameters
    ----------
    model_path:
        SuANN checkpoint; defaults to the bundled ``model_ANN_3.ckpt``.
    engine:
        An existing :class:`SuANNEngine` to share between environments.
    obstacles:
        ``None``/``"none"``, a preset name (``"maze"``, ``"capillary"``,
        ``"random"``) or a list of :class:`Obstacle`. ``"random"`` is resampled
        at each reset.
    target:
        Fixed target ``(x, y)``; ``None`` samples a random free target each episode.
    start:
        Start position, default (300, 300).
    reached_radius:
        Success distance in px (default 10; the paper's evaluation used 6).
    max_steps:
        Episode length limit (default 300).
    reward_kwargs:
        Overrides for :data:`DEFAULT_REWARD`.
    noise_std:
        Optional Gaussian noise [px] added to each displacement, for robustness
        studies. 0 (default) keeps the dynamics deterministic.
    collide_obstacles:
        If True, moves into obstacles are blocked (and penalized).
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, model_path: Optional[str] = None, engine: Optional[SuANNEngine] = None,
                 obstacles=None, target: Optional[Sequence[float]] = None,
                 start: Sequence[float] = START_POS, reached_radius: float = REACHED_RADIUS,
                 max_steps: int = 300, reward_kwargs: Optional[Dict[str, float]] = None,
                 noise_std: float = 0.0, collide_obstacles: bool = True,
                 render_mode: Optional[str] = None):
        super().__init__()
        self.engine = engine or SuANNEngine(model_path)
        self._obstacle_spec = obstacles
        self.obstacles = make_obstacles(obstacles if obstacles != "random" else None)
        self.fixed_target = None if target is None else (float(target[0]), float(target[1]))
        self.start = (float(start[0]), float(start[1]))
        self.reached_radius = float(reached_radius)
        self.max_steps = int(max_steps)
        self.rw = dict(DEFAULT_REWARD)
        if reward_kwargs:
            unknown = set(reward_kwargs) - set(DEFAULT_REWARD)
            if unknown:
                raise ValueError(f"unknown reward keys: {sorted(unknown)}")
            self.rw.update(reward_kwargs)
        self.noise_std = float(noise_std)
        self.collide_obstacles = collide_obstacles
        self.render_mode = render_mode

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        low = np.array([-OBS_DISP_CLIP] * (2 * HISTORY) + [-1.0, -1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low, -low, dtype=np.float32)

        self.pos = list(self.start)
        self.target = self.fixed_target or (0.0, 0.0)
        self.line_start = tuple(self.start)
        self.history: deque = deque([(0.0, 0.0)] * HISTORY, maxlen=HISTORY)
        self.steps = 0
        self.prev_dist = 0.0
        self.trajectory = []

    # ------------------------------------------------------------------ helpers
    def _free_target(self, x: float, y: float) -> bool:
        if not (BOUND_X[0] + ROBOT_RADIUS <= x <= BOUND_X[1] - ROBOT_RADIUS and
                BOUND_Y[0] + ROBOT_RADIUS <= y <= BOUND_Y[1] - ROBOT_RADIUS):
            return False
        return not any(o.contains(x, y, margin=ROBOT_RADIUS + 4) for o in self.obstacles)

    def _sample_target(self) -> Tuple[float, float]:
        for _ in range(1000):
            x = float(self.np_random.uniform(BOUND_X[0] + 10, BOUND_X[1] - 10))
            y = float(self.np_random.uniform(BOUND_Y[0] + 10, BOUND_Y[1] - 10))
            if (math.hypot(x - self.pos[0], y - self.pos[1]) > 3 * self.reached_radius
                    and self._free_target(x, y)):
                return x, y
        raise RuntimeError("could not sample a free target")

    def _dist(self) -> float:
        return math.hypot(self.target[0] - self.pos[0], self.target[1] - self.pos[1])

    def _obs(self) -> np.ndarray:
        return build_observation(self.history, self.pos, self.target)

    def _info(self, **extra) -> Dict[str, Any]:
        info = {"position": tuple(self.pos), "target": tuple(self.target),
                "distance": self._dist(), "steps": self.steps,
                "is_success": self._dist() < self.reached_radius}
        info.update(extra)
        return info

    def set_target(self, target: Sequence[float], reset_line: bool = True) -> None:
        """Change the target mid-episode (used for A* waypoint following).

        The reference line for the path-deviation term is restarted from the
        current position when ``reset_line`` is True.
        """
        self.target = (float(target[0]), float(target[1]))
        if reset_line:
            self.line_start = tuple(self.pos)
        self.prev_dist = self._dist()

    def set_obstacles(self, obstacles) -> None:
        self.obstacles = make_obstacles(obstacles)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        options = options or {}
        if self._obstacle_spec == "random":
            self.obstacles = make_obstacles("random", seed=self.np_random)
        if "obstacles" in options:
            self.obstacles = make_obstacles(options["obstacles"])
        start = options.get("start", self.start)
        self.pos = [float(start[0]), float(start[1])]
        target = options.get("target", self.fixed_target)
        self.target = (float(target[0]), float(target[1])) if target is not None else self._sample_target()
        self.line_start = tuple(self.pos)
        self.history = deque([(0.0, 0.0)] * HISTORY, maxlen=HISTORY)
        self.steps = 0
        self.prev_dist = self._dist()
        self.trajectory = [tuple(self.pos)]
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        dx, dy = self.engine.displacement(float(a[0]), float(a[1]))
        if self.noise_std > 0:
            dx += float(self.np_random.normal(0, self.noise_std))
            dy += float(self.np_random.normal(0, self.noise_std))
        new = (self.pos[0] + dx, self.pos[1] + dy)
        collided = not move_allowed(self.pos, new, self.obstacles, self.collide_obstacles)
        if collided:
            dx, dy = 0.0, 0.0
        else:
            self.pos = [new[0], new[1]]
        self.history.appendleft((dx, dy))
        self.steps += 1
        self.trajectory.append(tuple(self.pos))

        rw = self.rw
        d_e = self._dist()
        d_p = point_line_distance(self.pos, self.line_start, self.target)
        progress = self.prev_dist - d_e
        self.prev_dist = d_e
        reward = (-rw["alpha"] * d_e - rw["beta"] * d_p + rw["gamma"] * progress
                  - rw["delta"] * self.steps + rw["lam"])
        if collided:
            reward += rw["collision_penalty"]
        terminated = d_e < self.reached_radius
        if terminated:
            reward += rw["goal_bonus"]
        truncated = (not terminated) and self.steps >= self.max_steps
        return (self._obs(), float(reward), bool(terminated), bool(truncated),
                self._info(collided=collided, displacement=(dx, dy)))

    def render(self):
        if self.render_mode == "ansi":
            return (f"step {self.steps:3d}  pos=({self.pos[0]:6.1f},{self.pos[1]:6.1f})  "
                    f"target=({self.target[0]:6.1f},{self.target[1]:6.1f})  dist={self._dist():6.1f}")
        return None
