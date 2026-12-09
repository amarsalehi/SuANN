"""Load trained Stable-Baselines3 / sb3-contrib policies without knowing the algorithm."""

from __future__ import annotations

import os


def load_sb3_policy(path: str):
    """Load a model saved with ``model.save()``. Returns ``(model, algorithm_name)``.

    The algorithm is guessed from the file name first (e.g. ``tqc_...zip``),
    then every available algorithm class is tried.
    """
    classes = []
    try:
        import stable_baselines3 as sb3
        classes += [sb3.SAC, sb3.TD3, sb3.DDPG, sb3.PPO, sb3.A2C]
    except ImportError as ex:
        raise ImportError("Loading a policy needs stable-baselines3: pip install stable-baselines3") from ex
    try:
        import sb3_contrib as sbc
        classes += [getattr(sbc, n) for n in ("TQC", "CrossQ", "TRPO", "ARS", "RecurrentPPO") if hasattr(sbc, n)]
    except ImportError:
        pass
    hint = os.path.abspath(path).lower()
    classes.sort(key=lambda c: 0 if c.__name__.lower() in hint else 1)
    errors = []
    for cls in classes:
        try:
            return cls.load(path, device="cpu"), cls.__name__
        except Exception as ex:  # wrong class for this file, try the next one
            errors.append(f"{cls.__name__}: {ex}")
    raise RuntimeError("Could not load policy:\n" + "\n".join(errors[:3]))
