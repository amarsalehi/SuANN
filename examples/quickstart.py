"""Quick tour of the SuANN API (no GUI, no RL library needed).

    python examples/quickstart.py
"""
import gymnasium as gym

import suann
from suann import SuANNEngine, WaypointFollower, maze_preset, move_allowed, pursuit_current

# 1) The learned motion model: currents -> displacement per step [px]
engine = SuANNEngine()  # bundled model_ANN_3.ckpt
for Ix, Iy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7)]:
    dx, dy = engine.displacement(Ix, Iy)
    print(f"Ix={Ix:+.1f} Iy={Iy:+.1f}  ->  dx={dx:+6.2f} px  dy={dy:+6.2f} px")

# 2) The Gymnasium environment with a random policy
env = gym.make("SuANN/Microrobot-v0")
obs, info = env.reset(seed=0)
print("\nobservation shape:", obs.shape, " target:", tuple(round(v, 1) for v in info["target"]))
total = 0.0
for t in range(300):
    obs, r, terminated, truncated, info = env.step(env.action_space.sample())
    total += r
    if terminated or truncated:
        break
print(f"random policy: {t + 1} steps, return {total:.1f}, success={info['is_success']}")

# 3) Classical baseline: A* waypoints + pursuit law through the maze preset
obstacles = maze_preset()
follower = WaypointFollower(obstacles)
pos, target = [300.0, 300.0], (150.0, 440.0)
for step in range(1000):
    wp = follower.current_waypoint(pos, target)
    dx, dy = engine.displacement(*pursuit_current(pos, wp))
    if move_allowed(pos, (pos[0] + dx, pos[1] + dy), obstacles):
        pos = [pos[0] + dx, pos[1] + dy]
    if ((pos[0] - target[0]) ** 2 + (pos[1] - target[1]) ** 2) ** 0.5 < suann.REACHED_RADIUS:
        print(f"A* + pursuit reached {target} through the maze in {step + 1} steps")
        break
else:
    print("A* + pursuit did not reach the target")
