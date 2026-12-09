"""SuANN: a data-driven simulator for magnetic microrobot navigation and control.

A supervised neural network (SuANN) trained on real actuation data replaces an
analytical motion model. Use it to develop and benchmark controllers, such as
reinforcement-learning policies, without continuous access to magnetic hardware.

Reference: A. Salehi, B. Zhu, H. Liu, T. Yu, "Adaptive Autonomy in Microrobot
Motion Control via Deep Reinforcement Learning and Path Planning Synergy",
Advanced Intelligent Systems, 2026. doi:10.1002/aisy.202501053
"""

from .engine import SuANNEngine, default_model_path, sMLP
from .world import (BOUND_X, BOUND_Y, GRID, MM_PER_PX, PRESET_TARGETS, REACHED_RADIUS,
                    ROBOT_RADIUS, START_POS, Obstacle, capillary_preset, make_obstacles,
                    maze_preset, move_allowed, random_static_preset)
from .planner import AStarPlanner, WaypointFollower, pursuit_current

__version__ = "1.0.0"

__all__ = [
    "SuANNEngine", "sMLP", "default_model_path",
    "Obstacle", "maze_preset", "capillary_preset", "random_static_preset", "make_obstacles",
    "move_allowed", "AStarPlanner", "WaypointFollower", "pursuit_current",
    "GRID", "MM_PER_PX", "BOUND_X", "BOUND_Y", "ROBOT_RADIUS", "START_POS",
    "REACHED_RADIUS", "PRESET_TARGETS", "MicrorobotEnv", "__version__",
]


def __getattr__(name):
    # Lazy import so that `import suann` does not require gymnasium.
    if name == "MicrorobotEnv":
        from .env import MicrorobotEnv
        return MicrorobotEnv
    raise AttributeError(name)


try:  # register the Gymnasium environment id if gymnasium is installed
    import gymnasium as _gym

    if "SuANN/Microrobot-v0" not in _gym.registry:
        _gym.register(id="SuANN/Microrobot-v0", entry_point="suann.env:MicrorobotEnv",
                      max_episode_steps=None)
except ImportError:  # pragma: no cover
    pass
