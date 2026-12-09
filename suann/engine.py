"""SuANN motion engine.

The engine is a supervised neural network trained on real actuation data
(coil currents -> measured microrobot displacement per control step) recorded
while a SAC agent was trained on the physical magnetic actuation system
(Salehi et al., Adv. Intell. Syst. 2026, doi:10.1002/aisy.202501053).

It maps the normalized coil currents ``(Ix, Iy)`` in ``[-1, 1]`` to the
displacement ``(dx, dy)`` in pixels that the microrobot makes in one step.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# Input / output standardization constants used when the network was trained.
# Do not change these: they are part of the model.
IN_X_OFFSET, IN_X_SCALE = 0.09810573, 0.53670194    # xs = (Ix + 0.0981) / 0.5367
IN_Y_OFFSET, IN_Y_SCALE = -0.15062757, 0.52198119   # ys = (Iy - 0.1506) / 0.5220
OUT_X_SCALE, OUT_X_OFFSET = 8.95445287, -0.37333333  # dx = out0 * 8.954 - 0.373
OUT_Y_SCALE, OUT_Y_OFFSET = 8.73124378, 0.48095694   # dy = out1 * 8.731 + 0.481

MODEL_FILENAME = "model_ANN_3.ckpt"


def default_model_path() -> str:
    """Path of the checkpoint shipped with the package."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", MODEL_FILENAME)


class sMLP(nn.Module):
    """Network architecture of ``model_ANN_3.ckpt``.

    Linear(2,256)-BN-ReLU-Dropout(0.05) -> Linear(256,256)-BN-ReLU
    -> Linear(256,128)-BN-ReLU -> Linear(128,2)
    """

    def __init__(self, input_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SuANNEngine:
    """Loads the trained network and turns currents into displacements.

    Parameters
    ----------
    ckpt_path:
        Path to the checkpoint. Defaults to the model shipped with the package.
    device:
        Torch device. CPU is plenty: one forward pass is a few microseconds.
    """

    def __init__(self, ckpt_path: Optional[str] = None, device: str = "cpu"):
        self.ckpt_path = ckpt_path or default_model_path()
        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(f"SuANN checkpoint not found: {self.ckpt_path}")
        self.device = torch.device(device)
        self.model = sMLP()
        try:
            state = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        except TypeError:  # torch < 1.13 has no weights_only
            state = torch.load(self.ckpt_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()  # BatchNorm uses running statistics, dropout is off

    @staticmethod
    def _standardize(currents: np.ndarray) -> np.ndarray:
        xs = (currents[:, 0] + IN_X_OFFSET) / IN_X_SCALE
        ys = (currents[:, 1] + IN_Y_OFFSET) / IN_Y_SCALE
        return np.stack([xs, ys], axis=1)

    @staticmethod
    def _destandardize(out: np.ndarray) -> np.ndarray:
        dx = out[:, 0] * OUT_X_SCALE + OUT_X_OFFSET
        dy = out[:, 1] * OUT_Y_SCALE + OUT_Y_OFFSET
        return np.stack([dx, dy], axis=1)

    @torch.no_grad()
    def displacement_batch(self, currents) -> np.ndarray:
        """Vectorized: array of shape (N, 2) currents -> (N, 2) displacements [px]."""
        c = np.clip(np.asarray(currents, dtype=np.float32).reshape(-1, 2), -1.0, 1.0)
        x = torch.as_tensor(self._standardize(c), dtype=torch.float32, device=self.device)
        out = self.model(x).cpu().numpy()
        return self._destandardize(out)

    def displacement(self, Ix: float, Iy: float) -> Tuple[float, float]:
        """Currents ``(Ix, Iy)`` in [-1, 1] -> displacement ``(dx, dy)`` in pixels."""
        d = self.displacement_batch([[Ix, Iy]])[0]
        return float(d[0]), float(d[1])

    def __call__(self, Ix: float, Iy: float) -> Tuple[float, float]:
        return self.displacement(Ix, Iy)
