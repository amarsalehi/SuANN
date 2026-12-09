"""Global-local navigation: A* waypoints + a trained RL policy (paper Sec. 2.7 / 3.4).

    python examples/navigate_astar.py --policy runs/tqc_seed0/model.zip --obstacles maze
    python examples/navigate_astar.py --obstacles capillary          # pursuit law instead of RL

The policy was trained for point-to-point motion only; A* breaks a long,
obstacle-filled route into short straight segments that the policy can follow.
Prints the number of steps, success, and the trajectory RMSE / STD relative
to the initial A* path for each preset target.
"""
import argparse
import math

import gymnasium as gym
import numpy as np

import suann  # noqa: F401
from suann.metrics import trajectory_rmse, trajectory_std
from suann.planner import WaypointFollower, pursuit_current
from suann.world import PRESET_TARGETS


def run(env, act, target, max_steps=600):
    base = env.unwrapped
    obs, _ = env.reset(options={"target": target})
    follower = WaypointFollower(base.obstacles)
    ref_path = follower.replan(base.pos, target)
    if not ref_path:
        return None
    wp = None
    for step in range(max_steps):
        new_wp = follower.current_waypoint(base.pos, target)
        if new_wp is None:
            return None
        if new_wp != wp:
            wp = new_wp
            base.set_target(wp)
            obs = base._obs()
        obs, _, _, _, _ = env.step(act(obs))
        if math.dist(base.pos, target) < base.reached_radius:
            break
    success = math.dist(base.pos, target) < base.reached_radius
    return step + 1, success, trajectory_rmse(base.trajectory, ref_path), trajectory_std(base.trajectory, ref_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", help="Stable-Baselines3 model .zip (omit for the pursuit baseline)")
    ap.add_argument("--obstacles", default="maze", help="none | maze | capillary | random")
    args = ap.parse_args()

    env = gym.make("SuANN/Microrobot-v0", obstacles=args.obstacles, max_steps=10_000)
    base = env.unwrapped
    if args.policy:
        from suann.policy import load_sb3_policy
        model, name = load_sb3_policy(args.policy)
        act = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
    else:
        name = "pursuit"
        act = lambda o: np.array(pursuit_current(base.pos, base.target), dtype=np.float32)  # noqa: E731

    print(f"controller: {name}   obstacles: {args.obstacles}")
    print(f"{'target':>12} {'steps':>6} {'success':>8} {'traj RMSE':>10} {'traj STD':>9}")
    rows = []
    for tgt in PRESET_TARGETS:
        if any(o.contains(*tgt, margin=suann.ROBOT_RADIUS) for o in base.obstacles):
            print(f"{str(tgt):>12}   skipped (inside an obstacle)")
            continue
        out = run(env, act, tgt)
        if out is None:
            print(f"{str(tgt):>12}   no path")
            continue
        steps, ok, rmse, std = out
        rows.append(out)
        print(f"{str(tgt):>12} {steps:6d} {str(ok):>8} {rmse:10.2f} {std:9.2f}")
    if rows:
        a = np.array([[r[0], r[1], r[2], r[3]] for r in rows], dtype=float)
        print(f"{'mean':>12} {a[:, 0].mean():6.1f} {100 * a[:, 1].mean():7.0f}% {a[:, 2].mean():10.2f} {a[:, 3].mean():9.2f}")


if __name__ == "__main__":
    main()
