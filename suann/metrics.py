"""Evaluation metrics used in the paper (Eq. 5-7) and a policy evaluation helper."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def _point_segment_distance(p: Point, a: Point, b: Point) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = p[0] - a[0], p[1] - a[1]
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, (wx * vx + wy * vy) / L2))
    return math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy))


def path_deviation(trajectory: Sequence[Point], path: Sequence[Point]) -> np.ndarray:
    """Shortest distance d_i from each trajectory point to the reference polyline (Eq. 7, static case)."""
    path = list(path)
    if len(path) == 1:
        path = path * 2
    return np.array([min(_point_segment_distance(p, path[k], path[k + 1]) for k in range(len(path) - 1))
                     for p in trajectory], dtype=float)


def trajectory_rmse(trajectory: Sequence[Point], path: Sequence[Point]) -> float:
    """Trajectory RMSE (Eq. 5)."""
    d = path_deviation(trajectory, path)
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else 0.0


def trajectory_std(trajectory: Sequence[Point], path: Sequence[Point]) -> float:
    """Trajectory STD (Eq. 6)."""
    d = path_deviation(trajectory, path)
    return float(np.std(d)) if len(d) else 0.0


def evaluate_policy(env, act: Callable[[np.ndarray], np.ndarray], n_episodes: int = 40,
                    seed: int = 0) -> Dict[str, float]:
    """Run ``n_episodes`` point-to-point episodes and report the paper's metrics.

    ``act`` maps an observation to an action, e.g.
    ``lambda o: model.predict(o, deterministic=True)[0]`` for a Stable-Baselines3 model.
    The reference path of each episode is the straight line from start to target.
    """
    base = env.unwrapped
    rewards: List[float] = []
    lengths: List[int] = []
    successes: List[bool] = []
    rmses: List[float] = []
    stds: List[float] = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        start, target = tuple(base.pos), tuple(base.target)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(act(obs))
            total += r
            done = term or trunc
        rewards.append(total)
        lengths.append(base.steps)
        successes.append(bool(info["is_success"]))
        rmses.append(trajectory_rmse(base.trajectory, [start, target]))
        stds.append(trajectory_std(base.trajectory, [start, target]))
    return {
        "episodes": n_episodes,
        "mean_reward": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": 100.0 * float(np.mean(successes)),
        "trajectory_rmse": float(np.mean(rmses)),
        "trajectory_std": float(np.mean(stds)),
    }
