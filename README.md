# SuANN: data-driven simulator for magnetic microrobot control

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/DOI-10.1002%2Faisy.202501053-b31b1b.svg)](https://doi.org/10.1002/aisy.202501053)

SuANN is an open simulation environment for developing and testing navigation
and control algorithms for a magnetic microrobot. It does not use an analytical
motion model. Instead, its motion model is a **supervised artificial neural
network (SuANN) trained on real actuation data**: coil currents in, measured
microrobot displacement out. You can train and benchmark controllers, such as
reinforcement-learning (RL) policies, without continuous access to the
magnetic hardware.

SuANN was introduced in:

> A. Salehi, B. Zhu, H. Liu, T. Yu. **Adaptive Autonomy in Microrobot Motion Control via Deep Reinforcement Learning and Path Planning Synergy.** *Advanced Intelligent Systems*, 2026, e202501053. [doi:10.1002/aisy.202501053](https://doi.org/10.1002/aisy.202501053)

In that study, RL agents trained only inside SuANN were deployed directly on the
physical system. They matched or beat an agent trained on the hardware. Physical
training time fell from about 35 h to about 7 h. Combined with A* path planning,
the best agent (TQC) navigated mazes, capillary-like channels, dynamic obstacles
and moving targets.

![SuANN simulator: A* navigation through the maze preset](docs/preview.png)

---

## Features

- **Learned motion engine.** `(Ix, Iy) → (Δx, Δy)` from a network trained on
  50k real control steps of a 280 µm rolling magnetic microrobot.
- **Gymnasium environment** `SuANN/Microrobot-v0`. It uses the observation,
  action and reward of the paper and works with Stable-Baselines3, sb3-contrib
  and any other Gymnasium-compatible library.
- **Benchmarking metrics** from the paper: success rate, mean reward and length,
  trajectory RMSE and STD.
- **A\* path planner with a waypoint follower.** Any controller can follow its
  waypoints (the paper's global-local scheme).
- **Obstacle presets** (maze, capillary, random) and custom circle and rectangle
  obstacles.
- **Desktop GUI.** Drive the robot manually, watch A* + pursuit, or load a
  trained RL policy and watch it navigate. You can add obstacles while it runs.

## Installation

Requires Python 3.9 or newer. A CPU-only PyTorch is enough.

```bash
git clone https://github.com/amarsalehi/SuANN.git
cd SuANN
pip install -e ".[all]"          # simulator + GUI + RL examples + tests
```

Minimal installs: `pip install -e .` (engine and Gymnasium env only),
`pip install -e ".[gui]"` (adds PyQt5), `pip install -e ".[rl]"` (adds
Stable-Baselines3 and sb3-contrib). To avoid downloading the CUDA build of
PyTorch, first run `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

The trained model `suann/models/model_ANN_3.ckpt` (0.4 MB) comes with the package.

## Quick start

### 1. The GUI

```bash
suann-gui                         # or: python -m suann.gui, or: python microrobot_simulator.py
suann-gui --policy runs/tqc_seed0/model.zip     # start with a trained RL policy loaded
```

| Mode | What happens |
|---|---|
| **Manual drive** | Set `(Ix, Iy)` with the sliders, drag the joystick pad, or use arrow keys / WASD. |
| **A\* + pursuit** | Click to place a target. A* plans around obstacles and a pursuit law follows the waypoints. |
| **RL policy + A\*** | Load a policy (`.zip`). It drives the robot from waypoint to waypoint. |

Left-click places a target. With *Click scene to add* checked, left-click adds
an obstacle and Ctrl-click removes one. Scroll to zoom; right-drag or
Shift-drag to pan. The coil glyphs and field arrows only show the commanded
current direction. The motion itself comes from the network.

### 2. The motion model in Python

```python
from suann import SuANNEngine

engine = SuANNEngine()                    # loads the bundled checkpoint
dx, dy = engine.displacement(1.0, 0.0)   # -> (+13.3, -1.3) px in one step
batch = engine.displacement_batch([[0, 1], [0.7, 0.7]])   # vectorized
```

### 3. The Gymnasium environment

```python
import gymnasium as gym
import suann                               # registers SuANN/Microrobot-v0

env = gym.make("SuANN/Microrobot-v0")      # options: obstacles="maze", noise_std=0.5, ...
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

### 4. Train and benchmark an RL controller

```bash
python examples/train_sb3.py --algo tqc --timesteps 115000    # also: sac td3 ddpg ppo a2c crossq trpo ars
python examples/evaluate.py --policy runs/tqc_seed0/model.zip  # paper metrics over 40 episodes
python examples/evaluate.py --baseline pursuit                 # non-learned reference
python examples/navigate_astar.py --policy runs/tqc_seed0/model.zip --obstacles maze
```

`examples/quickstart.py` runs the whole API in a few seconds with no RL library.

## The environment

The formulation follows Section 2.5 of the paper.

| | |
|---|---|
| **Action** | `(Ix, Iy) ∈ [-1, 1]²`, the normalized currents of the two orthogonal coil pairs |
| **Observation** (12) | the current and 4 previous step displacements `(Δx, Δy)` (÷ 15 px), plus the vector to the target `(tx − x, ty − y)` (÷ 600 px) |
| **Reward** | `R = −0.0075·dₑ − 0.01·dₚ + 0.01·Δd − 0.003·t + 0.001`, where `dₑ` is the distance to the target, `dₚ` the distance to the straight start–target line, `Δd` the progress this step and `t` the step index; **+80** on reaching the target, **−1** when a wall or obstacle blocks a move |
| **Start / target** | start at (300, 300); a random free target each episode (or fixed with `target=` / `reset(options={"target": ...})`) |
| **Termination** | distance < `reached_radius` (default **10 px**; the paper's evaluation used 6 px); truncation after 300 steps |
| **Workspace** | 600 × 600 px = 16 × 16 mm (1 px ≈ 26.7 µm); legal area x ∈ [50, 527], y ∈ [65, 546] |

Constructor options: `obstacles` (`None`, `"maze"`, `"capillary"`, `"random"`
or a list of `Obstacle`), `target`, `start`, `reached_radius`, `max_steps`,
`reward_kwargs` (to override any weight), `noise_std` (Gaussian displacement
noise for robustness tests), `collide_obstacles` and `model_path`. For A*
waypoint following, `env.unwrapped.set_target(waypoint)` moves the goal in the
middle of an episode (see `examples/navigate_astar.py`).

### Note on reproducing the paper

This environment is a clean reimplementation of the paper's training setup
built around the released SuANN model. Training with
`examples/train_sb3.py` uses Stable-Baselines3 defaults, with batch size 256
and a 150k replay buffer as reported in the paper. The exact hyperparameters of
Table S1 (Supporting Information) are not reproduced. Absolute numbers can
therefore differ from those in the paper. Relative comparisons between
algorithms are what the environment is meant for.

## How SuANN was built

1. **Physical training.** A SAC agent was trained directly on the magnetic
   actuation system, with optical tracking, in an obstacle-free workspace.
2. **Dataset.** Commanded currents `(Ix, Iy)` and measured displacements
   `(Δx, Δy)` from the first 50k steps, which cover the full action space,
   were logged.
3. **Supervised model.** An MLP was trained to map currents to displacements.
   This is SuANN.
4. **Simulated RL.** Nine DRL algorithms were trained inside SuANN. TQC was
   the best and was deployed on hardware with A* for autonomous navigation.

Architecture, normalization constants, data provenance and limitations are
documented in the **[model card](docs/MODEL_CARD.md)**. The training data are
available from the corresponding author on reasonable request.

## Repository layout

```
suann/
  engine.py      SuANN network and SuANNEngine (currents -> displacement)
  env.py         Gymnasium environment SuANN/Microrobot-v0
  world.py       workspace constants, obstacles, presets, collision rule
  planner.py     A* planner, WaypointFollower, pursuit law
  metrics.py     trajectory RMSE / STD and policy evaluation (paper Eq. 5-7)
  policy.py      loader for Stable-Baselines3 / sb3-contrib models
  gui.py         PyQt5 desktop simulator
  models/model_ANN_3.ckpt
examples/        quickstart, training, evaluation, A* + RL navigation
tests/           pytest suite (python -m pytest)
docs/            model card, screenshot
microrobot_simulator.py   launcher kept for backward compatibility
```

## Limitations

- The model describes one specific system: this microrobot, coil setup, fluid
  and surface. A different system needs new data and retraining.
- Motion is 2-D and planar. Fluid flow, slopes and 3-D motion are not modeled.
- The network is deterministic and memoryless. Use `noise_std` to stress-test
  controllers.
- Obstacles are geometric. Contacts are modeled as blocked moves, not learned.

## Citation

If you use SuANN, please cite the paper. GitHub's **"Cite this repository"**
button uses [`CITATION.cff`](CITATION.cff).

```bibtex
@article{salehi2026adaptive,
  title   = {Adaptive Autonomy in Microrobot Motion Control via Deep Reinforcement Learning and Path Planning Synergy},
  author  = {Salehi, Amar and Zhu, Bairong and Liu, Haoyu and Yu, Tingting},
  journal = {Advanced Intelligent Systems},
  year    = {2026},
  pages   = {e202501053},
  doi     = {10.1002/aisy.202501053}
}
```

## License and acknowledgements

Released under the [MIT License](LICENSE). Developed at the Shien-Ming Wu
School of Intelligent Engineering, South China University of Technology. The
underlying research was funded by the National Natural Science Foundation of
China (52405474), the Fundamental Research Funds for the Central Universities
(2024ZYGXZR076) and the Guangdong Regional Joint Youth Foundation
(2022A1515110906).

Questions and bug reports: please open an [issue](https://github.com/amarsalehi/SuANN/issues).
