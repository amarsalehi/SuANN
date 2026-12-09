# Model card: `model_ANN_3.ckpt`

The SuANN motion model is the "physics engine" of this simulator. It is a
supervised neural network that predicts how far a magnetic microrobot moves in
one control step for a given pair of coil currents.

## What it predicts

| | |
|---|---|
| **Input** | `(Ix, Iy)`: normalized currents of the two orthogonal coil pairs, each in `[-1, 1]` |
| **Output** | `(dx, dy)`: displacement of the microrobot in one control step, in pixels |
| **Scale** | 600 px = 16 mm, so 1 px ≈ 26.7 µm |
| **Coordinates** | origin bottom-left, x to the right, y up |

The model is memoryless: the displacement depends only on the current command,
not on the position or on previous steps. Collisions with walls and obstacles
are handled geometrically by the simulator (`suann/world.py`), not by the network.

## Where the data came from

The training data are real measurements from the physical system described in
Salehi et al., *Adv. Intell. Syst.* 2026 ([doi:10.1002/aisy.202501053](https://doi.org/10.1002/aisy.202501053)):

* **Microrobot**: a 280 µm cube printed from PEGDA with 80 wt% NdFeB particles.
  It rolls along the bottom of the workspace in deionized water.
* **Actuation**: a five-coil electromagnetic system. Two orthogonal coil pairs
  steer in the X–Y plane, and a Z coil below the workspace drives the rotating
  field that starts and stops the rolling.
* **Sensing**: an optical microscope and camera. The robot's position is
  extracted with OpenCV in each frame.
* **Data collection**: a SAC agent was trained directly on the hardware in an
  obstacle-free 16 × 16 mm workspace. Every commanded current and the resulting
  measured displacement were logged. The first **50,000 time steps** cover one
  full transition from exploration to exploitation and the whole action space
  (paper Fig. 3d). These steps formed the SuANN dataset, split 70/15/15 into
  train, validation and test sets.

The dataset is not part of this repository. As stated in the paper, it is
available from the corresponding author on reasonable request.

## Architecture of the released checkpoint

```
input (2) ──► standardize
Linear(2, 256)   → BatchNorm1d → ReLU → Dropout(0.05)
Linear(256, 256) → BatchNorm1d → ReLU
Linear(256, 128) → BatchNorm1d → ReLU
Linear(128, 2)   ──► de-standardize ──► (dx, dy) [px]
```

The checkpoint is a plain PyTorch `state_dict` (≈ 0.4 MB). Run it in `eval()`
mode so that BatchNorm uses its running statistics. `SuANNEngine` does this for you.

### Input / output scaling (part of the model)

```
xs = (Ix + 0.09810573) / 0.53670194
ys = (Iy - 0.15062757) / 0.52198119
dx = out[0] * 8.95445287 - 0.37333333
dy = out[1] * 8.73124378 + 0.48095694
```

These constants are the mean and standard deviation of the training data. Do
not change them.

### Relation to the configuration reported in the paper

`model_ANN_3.ckpt` is the SuANN network that was deployed as the simulation
environment for training the RL controllers. Section 3.2 of the paper reports
the best configuration from the Optuna hyperparameter search: two hidden layers
of 256 neurons, Tanh activation, dropout 0.175, AdamW (lr 7.17e-4, batch 256),
with test RMSE 0.5304 and R² 0.7411. The released checkpoint uses the
architecture shown above, which is different. The metrics reported in the
paper refer to the Optuna configuration.

## Behavior at a glance

Values computed with the released checkpoint (`examples/quickstart.py`):

| `(Ix, Iy)` | `dx` [px] | `dy` [px] |
|---|---:|---:|
| (0, 0) | +0.22 | −0.59 |
| (+1, 0) | +13.26 | −1.30 |
| (−1, 0) | −11.66 | −1.76 |
| (0, +1) | −0.25 | +9.99 |
| (0, −1) | +0.65 | −14.04 |
| (+0.7, +0.7) | +9.69 | +7.20 |

The asymmetries (for example, −y is faster than +y, and there is a small drift
at zero current) come from the real hardware data. They are part of what makes
the learned model more realistic than an idealized analytical model.

## Intended use and limitations

**Intended use:** developing, training and benchmarking 2-D motion controllers
(reinforcement learning, MPC, classical) for a rolling magnetic microrobot
before deploying them on hardware, and teaching or demonstrating
learning-based microrobot control.

**Limitations**

* Valid for the system it was trained on: this robot, coil setup, fluid and
  workspace surface. A different microrobot or actuation system needs new data.
* 2-D planar motion on a flat surface. No fluid flow, slopes or 3-D motion are
  modeled (the paper's sloped-maze experiments were run on hardware).
* Deterministic and memoryless. Real motion is noisy and depends on history.
  Use `noise_std` in the environment to test robustness.
* The data come from an obstacle-free workspace. Wall and obstacle contacts are
  approximated by a geometric rule (a blocked move), not learned.
* The coil and field arrows in the GUI only show the commanded current
  direction. They are not a magnetic field solution.
