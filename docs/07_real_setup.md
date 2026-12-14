# 07 Real Franka FR3: setup

How the robot cell is set up and how one session runs. The two methods are in [08 Policy alone](08_real_policy_alone.md)
and [09 HACS](09_real_hacs.md).

> **Safety.** `hacs real server --real` and `hacs real start` move a real robot. Run them only as the operator, at the
> enable / emergency-stop device, with the workspace clear. Ctrl-C stops and holds the arm before control ends.
> `hacs real stop` is a protective stop from any terminal, and `hacs real clear-fault` acknowledges a fault.

## Hardware and software

| Part | What was used | Settings |
|---|---|---|
| Robot | Franka Research 3 + Franka Hand, FCI | IP in [server/fr3_hacs.yaml](../code/server/fr3_hacs.yaml) (`robot.ip`) and [configs/cell/arm_motion.conf](../code/configs/cell/arm_motion.conf) |
| Cameras | 2 × Intel RealSense D435i, 640×480 at 30 fps, depth aligned to colour | `cam_1` wrist, `cam_2` static; serials in [configs/cell/cameras.yaml](../code/configs/cell/cameras.yaml) |
| Robot PC | Ubuntu 22.04 (6.8 low-latency kernel), ROS 2 Humble, libfranka 0.20.4 (from ROS Humble), the `realsense2_camera` ROS driver, an NVIDIA GPU | user in the `realtime` group |
| Tracking PC (optional) | any GPU machine reachable by ssh, for EdgeTAM | `HACS_TRACKER_HOST`, `HACS_TRACKER_PYTHON`, `HACS_TRACKER_HF_HOME` |

The cell's own calibration is in [code/configs/cell/](../code/configs/cell):

| File | What it holds |
|---|---|
| `camera_calibration.json` | base → static camera and hand → wrist camera transforms |
| `table_plane.json` | the table plane; re-pick it on the page by clicking three or more corners |
| `arm_motion.conf` | the motion profile of the teleoperation the demonstrations were recorded with: speed caps, workspace box, home joints |
| `cameras.yaml` | the RealSense launch settings |

Replace these with your own cell's values.

## One-time setup on the robot PC

In `configs/config.env` ([01 Installation](01_installation.md#1-machine-settings)):

```
HACS_CUROBO_DIR=<cuRobo 0.9.0 checkout>     # the arm's URDF and collision spheres; the cuRobo planner
HACS_ROBOMIMIC_DIR=<robomimic, PACS fork>   # only for the diffusion policies
HACS_ROS_SETUP=/opt/ros/humble/setup.bash
HACS_TELEOP_DIR=<franka_teleop workspace>   # only for HACS + cuRobo (09)
HACS_MODELS_SOURCE=<weights folder>         # see 02 Checkpoints
```

Then:

```bash
cd Submission/code
python3 -m hacs real setup
```

`hacs real setup` does the following:

- creates `.venv-real` from [requirements/real.txt](../code/requirements/real.txt) and installs cuRobo into it;
- creates `.venv-baku` from [requirements/baku.txt](../code/requirements/baku.txt). OpenCV is not in that freeze:
  install a version that works with NumPy 1.26;
- builds the torque server (`server/`: CMake, Eigen3, yaml-cpp, libfranka from ROS Humble);
- checks that everything imports.

Next, fetch the policies ([02 Checkpoints](02_checkpoints.md#real-robot-weights)).

Deployment runs offline (`HF_HUB_OFFLINE=1`), so put the EdgeTAM model into the model cache (`HACS_HF_HOME`, default
`code/data/real/models/hf`) once, on the PC that runs the tracker:

```bash
HF_HOME=code/data/real/models/hf hf download yonigozlan/EdgeTAM-hf
```

## Checks without the robot

```bash
python3 -m hacs real check arm-model <exported demonstration folder>   # our arm model vs the robot's recorded O_T_EE
python3 -m hacs real check policies <exported demonstration folder>    # BAKU / diffusion policy inputs and outputs
python3 -m hacs real check server                                      # torque-server link and HERMES detours, mock robot
python3 -m hacs real check hermes                                      # HERMES vs cuRobo on detour problems from recorded episodes
python3 -m hacs real server --mock                                     # the torque server with a simulated arm
python3 -m hacs real server --check-connection                         # read-only: the robot answers, its pose matches the model
```

The torque server's own tests:

```bash
cmake -S code/server -B code/server/build -DCMAKE_BUILD_TYPE=Release
cmake --build code/server/build -j
ctest --test-dir code/server/build
```

## A session

`hacs real start` starts everything from the robot PC and stops everything on Ctrl-C:

```bash
python3 -m hacs real start --mode hacs                        # HACS + HERMES; EdgeTAM on HACS_TRACKER_HOST, else here
python3 -m hacs real start --mode hacs --tracker local        # ... EdgeTAM on this PC
python3 -m hacs real start --mode hacs --planner curobo       # HACS + cuRobo, through the teleoperation program
python3 -m hacs real start --mode alone                       # the policy alone, no obstacle: no tracker, no planner
```

What it starts:

| Process | Command | Port |
|---|---|---|
| torque server, 1 kHz joint impedance + dynamics (HERMES variant and the policy alone) | `hacs real server` | UDP 47011 |
| or the teleoperation program (cuRobo variant) | `gamepad_teleop --input policy` | UDP 47820 |
| cameras (RealSense ROS 2 driver) | `bridge/cameras.launch.py` | ROS 2 topics |
| bridge: frames, depth, calibration, the tracked obstacle | `bridge/bridge.py` | socket 127.0.0.1:47930, page http://localhost:8790 |
| EdgeTAM, here or on the tracking PC (ssh) | `bridge/tracker_server.py` | 47912 |
| deployment page: environment, method, planner, policy | `hacs real page` | http://localhost:8800 |
| BAKU, in its own venv | `hacs real _baku-server` | |

The pieces can also be started by hand: `hacs real server [--real|--mock]`, `hacs real side [--tracker ...]
[--arm server|teleop]`, then `hacs real page`.

### The deployment page (http://localhost:8800)

| Panel | What it does |
|---|---|
| Checklist | whether the bridge, the torque server, both cameras, the tracker, the policy, the planner and the obstacle are up |
| Setup | task, policy (`data/real/dp/*/*/models` or `data/real/baku/*/snapshot`), method (`native` or `hacs`), preview (no motion), moving obstacle, run name. **Load** loads the policy and warms up. |
| Cameras | the static view with EdgeTAM's mask, the plan (green clear, red in conflict), a running detour (cyan) and the obstacle; a click selects the obstacle or a table corner |
| 3D | the arm's collision spheres, the obstacle as HACS models it, its estimated velocity, the table, the plan and the detour |
| Now | who drives the arm (homing / policy / detour / hold / guard stop), a 20 s timeline, detours, holds, clearance, timing |
| Obstacle | the camera's obstacle (clicked on the static view), or none |
| Episode | note, **Start** (home, then the episode), **End**, **Home** |
| Results | the sheet of episodes, newest first. Outcome (success / failed / not countable), obstacle and note can be edited. |
| Trials | a campaign of counted trials per task and method ([08](08_real_policy_alone.md#trial-campaigns)) |

### Perception

The operator clicks the obstacle in the static camera view. EdgeTAM tracks its mask, and the aligned depth gives
surface points in the robot base frame. The largest connected group is kept on a 2 cm voxel grid, and runs of voxels
become capsules: the shapes HACS checks and plans around. The obstacle's centre goes through the same IMM filter as in
simulation. If there is no new measurement for 0.3 s, the last capsules are grown by the speed bound; after 1 s, every
command is a hold until tracking resumes.

## Outputs

| Path (code folder) | What it holds |
|---|---|
| `results/real/<run>/meta.json` | task, policy, method, the spec and the cell's settings of the run |
| `results/real/<run>/episode_<k>.json` | one episode: outcome, time, the smallest clearance, detours, holds, the trace |
| `results/real/episodes.csv` | the page's sheet: one row per episode |
| `results/real/logs/` | torque-server telemetry, bridge and page logs |

The submission's `logs/real/<method>/` folders hold these files: each holds an `episodes.csv`, plus the run folders
with `meta.json` and the `episode_<k>.json` files. See [11 Results and logs](11_results_and_logs.md).
