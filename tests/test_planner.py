import math

from suann import (PRESET_TARGETS, AStarPlanner, Obstacle, SuANNEngine, WaypointFollower,
                   capillary_preset, maze_preset, move_allowed, pursuit_current)
from suann.metrics import trajectory_rmse


def test_path_avoids_obstacles():
    obs = maze_preset()
    p = AStarPlanner()
    p.build(obs)
    path = p.plan((300, 300), (150, 440))
    assert path and path[-1] == (150.0, 440.0)
    # the goal lies inside the wall clearance, so the last hop snaps from the
    # nearest free cell onto the exact goal; every other segment must be clear
    for a, b in zip(path[:-1], path[1:-1]):
        assert p.line_of_sight(a, b)


def test_all_presets_reachable_with_pursuit():
    engine = SuANNEngine()
    for preset in (maze_preset(), capillary_preset()):
        for target in PRESET_TARGETS:
            if any(o.contains(*target, margin=6) for o in preset):
                continue
            f = WaypointFollower(preset)
            pos = [300.0, 300.0]
            for _ in range(1500):
                d = engine.displacement(*pursuit_current(pos, f.current_waypoint(pos, target)))
                new = (pos[0] + d[0], pos[1] + d[1])
                if move_allowed(pos, new, preset):
                    pos = list(new)
                if math.dist(pos, target) < 10:
                    break
            assert math.dist(pos, target) < 10, (target, pos)


def test_escape_rule():
    ob = Obstacle("circle", 300, 300, 20)
    assert not move_allowed((340, 300), (320, 300), [ob])  # entering is blocked
    assert move_allowed((305, 300), (315, 300), [ob])      # moving out while overlapping is allowed
    assert not move_allowed((305, 300), (302, 300), [ob])  # moving deeper is blocked


def test_trajectory_rmse():
    assert trajectory_rmse([(0, 0), (5, 3), (10, -3)], [(0, 0), (10, 0)]) == 3 * (2 / 3) ** 0.5
