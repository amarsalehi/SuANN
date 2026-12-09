import math

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import suann  # noqa: F401
from suann.env import MicrorobotEnv
from suann.planner import pursuit_current


@pytest.fixture(scope="module")
def engine():
    return suann.SuANNEngine()


def test_registered_and_passes_checker():
    env = gym.make("SuANN/Microrobot-v0")
    check_env(env.unwrapped, skip_render_check=True)


def test_spaces_and_reset(engine):
    env = MicrorobotEnv(engine=engine)
    obs, info = env.reset(seed=1)
    assert obs.shape == (12,) and obs.dtype == np.float32
    assert env.action_space.shape == (2,)
    assert np.allclose(obs[:10], 0)
    assert info["position"] == (300.0, 300.0)


def test_seeding_is_reproducible(engine):
    env = MicrorobotEnv(engine=engine)
    o1, i1 = env.reset(seed=123)
    o2, i2 = env.reset(seed=123)
    assert i1["target"] == i2["target"]
    assert np.array_equal(o1, o2)


def test_pursuit_reaches_target_with_bonus(engine):
    env = MicrorobotEnv(engine=engine, target=(420, 420))
    env.reset(seed=0)
    total, term = 0.0, False
    for _ in range(300):
        a = pursuit_current(env.pos, env.target)
        _, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            break
    assert term and info["is_success"]
    assert r > 70  # goal bonus of +80 on the final step


def test_wall_collision_penalty_and_block(engine):
    env = MicrorobotEnv(engine=engine, start=(55, 300), target=(400, 300))
    env.reset(seed=0)
    pos_before = tuple(env.pos)
    _, r, _, _, info = env.step([-1.0, 0.0])
    assert info["collided"]
    assert tuple(env.pos) == pos_before
    assert r < -1.0


def test_obstacles_block_motion(engine):
    env = MicrorobotEnv(engine=engine, obstacles="maze", target=(150, 440))
    env.reset(seed=0)
    for _ in range(200):
        env.step([-1.0, 0.0])  # drive straight into the maze wall at x=250..258
    assert env.pos[0] > 258


def test_truncation(engine):
    env = MicrorobotEnv(engine=engine, max_steps=5, target=(500, 500))
    env.reset(seed=0)
    for k in range(5):
        _, _, term, trunc, _ = env.step([0.0, 0.0])
    assert trunc and not term


def test_reward_terms(engine):
    env = MicrorobotEnv(engine=engine, target=(300, 500))
    env.reset(seed=0)
    _, r, *_ = env.step([0.0, 1.0])
    d_e = math.dist(env.pos, env.target)
    progress = 200 - d_e
    expected_no_dp = -0.0075 * d_e + 0.01 * progress - 0.003 * 1 + 0.001
    assert r <= expected_no_dp + 1e-6  # the path-deviation term can only lower it


def test_random_obstacles_resampled(engine):
    env = MicrorobotEnv(engine=engine, obstacles="random")
    env.reset(seed=1)
    a = [o.to_dict() for o in env.obstacles]
    env.reset(seed=2)
    b = [o.to_dict() for o in env.obstacles]
    assert a and b and a != b
