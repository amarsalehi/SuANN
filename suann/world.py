"""Workspace geometry, obstacles and the collision rule.

Coordinates are in pixels, world origin at the bottom-left, y pointing up.
The workspace is 600 x 600 px, which corresponds to 16 x 16 mm in the
physical setup (1 px ~= 26.7 um).
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

GRID = 600                      # workspace is 600 x 600 px
MM_PER_PX = 16.0 / GRID         # 600 px == 16 mm -> ~0.02667 mm/px (26.67 um)
BOUND_X = (50, 527)             # legal x range of the robot centre
BOUND_Y = (65, 546)             # legal y range of the robot centre
ROBOT_RADIUS = 5.25             # 280 um cube ~= 10.5 px across at this scale
START_POS = (300.0, 300.0)      # episode start position
REACHED_RADIUS = 10.0           # default "target reached" distance [px]

# Ten preset targets used for quick tests in the GUI and in examples.
PRESET_TARGETS = [
    (150, 440), (170, 350), (280, 270), (200, 140), (300, 400),
    (400, 410), (370, 320), (450, 310), (380, 150), (80, 420),
]


class Obstacle:
    """Circle or axis-aligned rectangle obstacle in world coordinates.

    ``kind='circle'``: ``a`` is the radius.
    ``kind='rect'``: ``a`` and ``b`` are the half-width and half-height.
    """

    def __init__(self, kind: str, cx: float, cy: float, a: float, b: Optional[float] = None):
        if kind not in ("circle", "rect"):
            raise ValueError("kind must be 'circle' or 'rect'")
        self.kind = kind
        self.cx, self.cy = float(cx), float(cy)
        self.a = float(a)
        self.b = float(b) if b is not None else float(a)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        if self.kind == "circle":
            return (x - self.cx) ** 2 + (y - self.cy) ** 2 <= (self.a + margin) ** 2
        return abs(x - self.cx) <= self.a + margin and abs(y - self.cy) <= self.b + margin

    def contains_grid(self, xs: np.ndarray, ys: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Vectorized ``contains`` for coordinate arrays."""
        if self.kind == "circle":
            return (xs - self.cx) ** 2 + (ys - self.cy) ** 2 <= (self.a + margin) ** 2
        return (np.abs(xs - self.cx) <= self.a + margin) & (np.abs(ys - self.cy) <= self.b + margin)

    def bbox(self) -> Tuple[float, float, float, float]:
        h = self.a if self.kind == "circle" else self.b
        return (self.cx - self.a, self.cy - h, self.cx + self.a, self.cy + h)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "cx": self.cx, "cy": self.cy, "a": self.a, "b": self.b}

    def __repr__(self) -> str:
        return f"Obstacle({self.kind!r}, cx={self.cx:.1f}, cy={self.cy:.1f}, a={self.a:.1f}, b={self.b:.1f})"


# --------------------------------------------------------------------------- #
#  Obstacle presets
# --------------------------------------------------------------------------- #
def maze_preset() -> List[Obstacle]:
    """A comb-style maze whose walls stay clear of the start point (300, 300)."""
    rects = [
        (160, 360, 8, 120),   # top-attached finger (left)
        (250, 240, 8, 120),   # bottom-attached finger
        (350, 360, 8, 120),   # top-attached finger (right of centre)
        (440, 240, 8, 120),   # bottom-attached finger
        (300, 470, 150, 8),   # top rail
        (300, 130, 150, 8),   # bottom rail
    ]
    return [Obstacle("rect", *r) for r in rects]


def capillary_preset() -> List[Obstacle]:
    """Staggered round 'cells' that mimic a vessel-like obstacle field."""
    pts = [(180, 200), (250, 330), (330, 230), (300, 430),
           (410, 360), (220, 460), (430, 200), (150, 360)]
    return [Obstacle("circle", x, y, 26) for x, y in pts]


def random_static_preset(n: int = 8, seed=None) -> List[Obstacle]:
    """Up to ``n`` random circles, keeping the start area clear."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    obs = []
    for _ in range(n):
        x = rng.uniform(BOUND_X[0] + 40, BOUND_X[1] - 40)
        y = rng.uniform(BOUND_Y[0] + 40, BOUND_Y[1] - 40)
        if math.hypot(x - START_POS[0], y - START_POS[1]) < 60:
            continue
        obs.append(Obstacle("circle", x, y, rng.uniform(15, 30)))
    return obs


PRESETS = {
    "none": lambda seed=None: [],
    "maze": lambda seed=None: maze_preset(),
    "capillary": lambda seed=None: capillary_preset(),
    "random": lambda seed=None: random_static_preset(seed=seed),
}


def make_obstacles(spec, seed=None) -> List[Obstacle]:
    """Build an obstacle list from a preset name, a list of Obstacles, or None."""
    if spec is None:
        return []
    if isinstance(spec, str):
        if spec not in PRESETS:
            raise ValueError(f"unknown obstacle preset {spec!r}; choose from {sorted(PRESETS)}")
        return PRESETS[spec](seed=seed)
    return list(spec)


# --------------------------------------------------------------------------- #
#  Collision rule
# --------------------------------------------------------------------------- #
def in_bounds(x: float, y: float) -> bool:
    return BOUND_X[0] <= x <= BOUND_X[1] and BOUND_Y[0] <= y <= BOUND_Y[1]


def move_allowed(pos: Sequence[float], new: Sequence[float],
                 obstacles: Iterable[Obstacle], collide_obstacles: bool = True) -> bool:
    """Return True if the robot may move from ``pos`` to ``new``.

    The new point must be inside the legal rectangle and, when obstacle
    collision is on, must not be inside any obstacle inflated by the robot
    radius. Escape rule: if the robot already overlaps an obstacle (e.g. one
    was dropped on it), it may move only in a direction that increases its
    distance from every obstacle it overlaps.
    """
    x, y = new
    if not in_bounds(x, y):
        return False
    if not collide_obstacles:
        return True
    obstacles = list(obstacles)
    new_hits = [o for o in obstacles if o.contains(x, y, margin=ROBOT_RADIUS)]
    if not new_hits:
        return True
    cur_hits = [o for o in obstacles if o.contains(pos[0], pos[1], margin=ROBOT_RADIUS)]
    if not cur_hits:
        return False  # entering an obstacle from free space is blocked
    for o in cur_hits:
        if math.hypot(x - o.cx, y - o.cy) <= math.hypot(pos[0] - o.cx, pos[1] - o.cy):
            return False
    return True
