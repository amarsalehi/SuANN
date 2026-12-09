import numpy as np
import pytest

from suann import SuANNEngine


@pytest.fixture(scope="module")
def engine():
    return SuANNEngine()


def test_loads_bundled_checkpoint(engine):
    assert engine.ckpt_path.endswith("model_ANN_3.ckpt")
    assert not engine.model.training


def test_direction_mapping(engine):
    # +Ix moves right, -Ix left, +Iy up, -Iy down
    assert engine.displacement(1, 0)[0] > 5
    assert engine.displacement(-1, 0)[0] < -5
    assert engine.displacement(0, 1)[1] > 5
    assert engine.displacement(0, -1)[1] < -5


def test_zero_current_small_bias(engine):
    dx, dy = engine.displacement(0, 0)
    assert abs(dx) < 2 and abs(dy) < 2


def test_full_current_step_size(engine):
    for a in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        assert 6 < np.hypot(*engine.displacement(*a)) < 20


def test_batch_matches_single(engine):
    cur = np.random.default_rng(0).uniform(-1, 1, size=(16, 2))
    batch = engine.displacement_batch(cur)
    single = np.array([engine.displacement(*c) for c in cur])
    assert np.allclose(batch, single, atol=1e-4)


def test_inputs_are_clipped(engine):
    assert np.allclose(engine.displacement(5, 0), engine.displacement(1, 0))


def test_missing_checkpoint_raises():
    with pytest.raises(FileNotFoundError):
        SuANNEngine("does_not_exist.ckpt")
