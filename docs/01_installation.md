# 01 Installation

Everything runs through one command, `hacs`, from the code folder (`Submission/code`, or a checkout of
[github.com/Ozzey/Safe-Maxing](https://github.com/Ozzey/Safe-Maxing)):

```bash
cd Submission/code
python3 -m hacs --help          # the two areas
python3 -m hacs sim --help      # simulation commands
python3 -m hacs real --help     # real-robot commands
```

`hacs` itself needs only the Python standard library (3.10 or newer). To get a `hacs` command on your `PATH` instead,
run `pip install -e .` in `Submission/code`; the rest of this guide writes `hacs` for either form. Each command runs in
the interpreter it needs: `hacs` re-executes itself there with the right `PYTHONPATH` and environment variables
([code/hacs/config.py](../code/hacs/config.py)). The interpreters are:

| Kind | Used by | Interpreter (setting in `configs/config.env`) |
|---|---|---|
| `host` | launchers, `reproduce`, `smoke`, `fetch-models`, `build-shield`, `real setup/server/side/start` | the Python that runs `hacs` |
| `sim` | `hacs sim eval`, scene builders, checks | the simulation venv (`HACS_SIM_VENV` or `HACS_SIM_PYTHON`) |
| `train` | `hacs sim train-dp`, `hacs real train-dp` | the same venv, with the robomimic fork on the path |
| `isaac` | the Isaac Lab simulator process (started for you) | Isaac Lab's Python (`HACS_ISAAC_PYTHON`), run from `HACS_ISAACLAB_DIR` |
| `real` | `hacs real page/eval/check/...` | the robot PC's venv (`HACS_REAL_PYTHON`, default `.venv-real`) |
| `baku` | the BAKU policy server, BAKU training | BAKU's venv (`HACS_BAKU_PYTHON`, default `.venv-baku`) |
| `bridge` | the camera bridge (ROS 2 is sourced first) | `HACS_BRIDGE_PYTHON`, default the `real` one |

## 1. Machine settings

```bash
cp configs/config.env.example configs/config.env
```

Edit `configs/config.env`: one `KEY=VALUE` per line, every key documented in the example. A variable set in the
environment wins over the file, and an empty value means "unset". You only need the keys of the parts you run.
Relative paths given to `hacs sim` commands are taken from the code folder. Results go to `code/results/` unless
`HACS_RESULTS` says otherwise.

## 2. Simulation

Hardware used for the reported runs: one NVIDIA RTX 5000 Ada per evaluation, 12 CPU cores, 50 GB RAM, Linux. A CUDA
GPU is needed for the policy and for cuRobo.

### 2.1 The simulation venv (`HACS_SIM_VENV`)

A Python 3.11 venv with:

- PyTorch 2.7 (CUDA 12.8), NumPy, SciPy, h5py, diffusers, PyBullet, Pillow, imageio, PyYAML;
- cuRobo 0.9.0 ([NVlabs/curobo](https://github.com/NVlabs/curobo)), installed into this venv;
- the PACS shield module `safety_shield_py`, built in step 2.4.

`g++` with OpenMP must be on the machine: HERMES compiles its C++ kernels on first use
([code/hermes/native.py](../code/hermes/native.py)).

This package has no pinned requirements file for the simulation venv; the versions above are the ones the reported
runs used (paper, Table XIV).

```bash
python3.11 -m venv ~/venvs/hacs-sim
~/venvs/hacs-sim/bin/pip install torch==2.7.* --index-url https://download.pytorch.org/whl/cu128
~/venvs/hacs-sim/bin/pip install numpy scipy h5py diffusers pybullet pillow imageio pyyaml
~/venvs/hacs-sim/bin/pip install -e <curobo checkout>        # cuRobo 0.9.0, see its own install guide
```

Then, in `configs/config.env`: `HACS_SIM_VENV=~/venvs/hacs-sim`.

### 2.2 CALVIN

CALVIN's environment D with its `task_D_D` dataset ([mees/calvin](https://github.com/mees/calvin)). The environment is
built from the dataset's recorded configuration, and every episode starts from a recorded state, so the dataset is
needed for evaluation, not only for training.

```
HACS_CALVIN_DIR=<calvin checkout>          # with calvin_env/ and dataset/task_D_D/
HACS_CALVIN_DEPS=<folder of extra packages> # gym 0.26, hydra-core, omegaconf, gitpython (put on the path for CALVIN only)
```

### 2.3 robomimic (PACS fork)

The diffusion policy is robomimic's, as forked for PACS (arXiv 2511.06385), at commit `66f4c809`:

```
HACS_ROBOMIMIC_DIR=<robomimic checkout>
```

### 2.4 PACS's shield (only for the PACS baseline)

```
HACS_SHIELD_DIR=<empty folder to clone into>
```

```bash
python3 -m hacs sim build-shield
```

This clones [sara-shield-pacs](https://github.com/JulianBalletshofer/sara-shield-pacs) at `f6449368` (GPL-3), applies
the three patches in [code/hacs/sim/assets/](../code/hacs/sim/assets), and pip-installs it into the simulation venv as
`safety_shield_py`. It needs git, a C++17 compiler, CMake and Eigen3 (`EIGEN3_INCLUDE_DIR`, default
`/usr/include/eigen3`). The patches:

- replace the Ruckig Pro waypoint planner with the free Ruckig;
- let a link carry more than one capsule;
- make the obstacle's speed and acceleration bounds settable.

### 2.5 Isaac Lab (only for the Isaac Lab benchmark)

Isaac Lab 2.3.2 on Isaac Sim 5.1, installed as its own documentation describes (its own Python or conda environment):

```
HACS_ISAACLAB_DIR=<IsaacLab checkout>
HACS_ISAAC_PYTHON=<Isaac Lab's python>
HACS_ISAAC_KIT_ROOT=<writable folder>       # optional: Isaac Sim's data, cache and logs
HACS_ISAAC_START_S=900                      # optional: seconds to wait for the simulator to start
```

The simulator runs in its own process, started by the evaluation. Check that it starts and exits cleanly on this
machine:

```bash
python3 -m hacs sim check isaac-start
python3 -m hacs sim check isaac can_tray    # about 3 minutes: arm model, gripper, controller, obstacle, detour
```

### 2.6 Cluster use

Set `HACS_REQUIRE_SLURM=1` to make simulation commands refuse to run outside a Slurm allocation (for example on a login
node). Isaac Sim needs about 2,450 open files; `hacs` raises the limit itself, or runs the simulator as an extra step of
the same allocation.

### 2.7 Checkpoints and a first run

Download the evaluated policies ([02 Checkpoints](02_checkpoints.md)), then run the smoke test. It runs 2 scenes of
one task per benchmark with the three methods and both obstacle kinds, then Isaac Lab's environment checks (about 15
minutes):

```bash
python3 -m hacs sim smoke
```

It prints the rows written and the scratch folder to delete afterwards.

## 3. Real robot PC

See [07 Real FR3: setup](07_real_setup.md). In short, on Ubuntu 22.04 with ROS 2 Humble, libfranka 0.20, the RealSense
ROS driver and an NVIDIA GPU:

```bash
python3 -m hacs real setup      # .venv-real (requirements/real.txt + cuRobo), .venv-baku (requirements/baku.txt),
                                # the torque server build, an import check
```
