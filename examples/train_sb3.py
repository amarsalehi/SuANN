"""Train an RL controller on the SuANN environment with Stable-Baselines3.

Examples
--------
    python examples/train_sb3.py --algo tqc --timesteps 115000
    python examples/train_sb3.py --algo sac --timesteps 50000 --seed 1
    python examples/train_sb3.py --algo ppo --timesteps 200000 --obstacles random

The trained model is saved to ``runs/<algo>_seed<seed>/model.zip`` and evaluated
over 40 episodes with the paper's metrics. Load it in the GUI with
``python -m suann.gui --policy runs/tqc_seed0/model.zip``.

Hyperparameters are Stable-Baselines3 defaults, except batch size 256 and
replay buffer 150 000 for off-policy algorithms, as reported in the paper.
"""
import argparse
import json
import os
import time

import gymnasium as gym

import suann  # noqa: F401  (registers SuANN/Microrobot-v0)
from suann.metrics import evaluate_policy


def get_algo(name):
    import stable_baselines3 as sb3
    table = {"sac": sb3.SAC, "td3": sb3.TD3, "ddpg": sb3.DDPG, "ppo": sb3.PPO, "a2c": sb3.A2C}
    try:
        import sb3_contrib as sbc
        for key, attr in [("tqc", "TQC"), ("crossq", "CrossQ"), ("trpo", "TRPO"), ("ars", "ARS")]:
            if hasattr(sbc, attr):
                table[key] = getattr(sbc, attr)
    except ImportError:
        pass
    if name not in table:
        raise SystemExit(f"unknown/unavailable algorithm {name!r}; available: {sorted(table)}")
    return table[name]


OFF_POLICY = {"sac", "td3", "ddpg", "tqc", "crossq"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", default="tqc")
    ap.add_argument("--timesteps", type=int, default=115_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obstacles", default=None, help="none | maze | capillary | random")
    ap.add_argument("--reached-radius", type=float, default=10.0)
    ap.add_argument("--eval-episodes", type=int, default=40)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tensorboard", action="store_true", help="log to <out>/tensorboard")
    args = ap.parse_args()

    env_kwargs = dict(obstacles=args.obstacles, reached_radius=args.reached_radius)
    env = gym.make("SuANN/Microrobot-v0", **env_kwargs)
    Algo = get_algo(args.algo)
    kwargs = dict(seed=args.seed, verbose=1)
    if args.algo in OFF_POLICY:
        kwargs.update(batch_size=256, buffer_size=150_000)
    if args.tensorboard:
        kwargs["tensorboard_log"] = os.path.join(args.out, "tensorboard")
    model = Algo("MlpPolicy", env, **kwargs)

    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    minutes = (time.time() - t0) / 60

    run_dir = os.path.join(args.out, f"{args.algo}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    model.save(os.path.join(run_dir, "model.zip"))

    eval_env = gym.make("SuANN/Microrobot-v0", **env_kwargs)
    results = evaluate_policy(eval_env, lambda o: model.predict(o, deterministic=True)[0],
                              n_episodes=args.eval_episodes, seed=10_000)
    results.update(algo=args.algo, timesteps=args.timesteps, seed=args.seed,
                   train_minutes=round(minutes, 2), env_kwargs=env_kwargs)
    with open(os.path.join(run_dir, "eval.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
