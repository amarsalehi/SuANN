"""Evaluate controllers on SuANN with the paper's metrics (Table 1 style).

    python examples/evaluate.py --policy runs/tqc_seed0/model.zip
    python examples/evaluate.py --baseline pursuit      # no learning, straight-line pursuit

Reports mean episode reward, reward STD, mean episode length, success rate,
trajectory RMSE and trajectory STD with respect to the straight start-target line.
"""
import argparse
import json

import gymnasium as gym
import numpy as np

import suann  # noqa: F401
from suann.metrics import evaluate_policy
from suann.planner import pursuit_current


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", help="Stable-Baselines3 model .zip")
    ap.add_argument("--baseline", choices=["pursuit", "random"], help="evaluate a non-learned baseline")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--obstacles", default=None)
    ap.add_argument("--reached-radius", type=float, default=10.0)
    args = ap.parse_args()

    env = gym.make("SuANN/Microrobot-v0", obstacles=args.obstacles, reached_radius=args.reached_radius)
    base = env.unwrapped

    if args.policy:
        from suann.policy import load_sb3_policy
        model, name = load_sb3_policy(args.policy)
        act = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
    elif args.baseline == "pursuit":
        name = "pursuit"
        act = lambda o: np.array(pursuit_current(base.pos, base.target), dtype=np.float32)  # noqa: E731
    elif args.baseline == "random":
        name = "random"
        act = lambda o: env.action_space.sample()  # noqa: E731
    else:
        raise SystemExit("give --policy or --baseline")

    res = evaluate_policy(env, act, n_episodes=args.episodes, seed=args.seed)
    res["controller"] = name
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
