# 05 Simulation: PACS

PACS (Römer et al., *From demonstrations to safe deployment: path-consistent safety filtering for diffusion policies*,
ICRA 2026; arXiv 2511.06385) is the safety-filter baseline. It keeps the geometric path of the policy's action chunk
and only changes the speed along it. A reachability-based shield brakes the arm to a stop when the obstacle comes too
close. We use its SSM shield (speed and separation monitoring).

## What runs

[code/hacs/core/baselines.py](../code/hacs/core/baselines.py) `PACS`, written from PACS's released code (their
human-robot-gym branch, robomimic fork and `sara-shield-pacs`). Every 200 ms:

1. The plan's 2 actions become 2 joint waypoints: inverse kinematics chained from the measured joints, clipped to the
   joint limits.
2. The shield builds a trajectory through the waypoints. PACS uses Ruckig Pro here; this package uses the free Ruckig
   (`free_waypoints.patch`).
3. Every 2 ms the shield steps: from the reachable sets of the arm and of the obstacle, it either keeps the verified
   path or brakes along it.
4. A joint-space law tracks the result: τ = M(q)(k<sub>p</sub>(q<sub>d</sub> − q) + k<sub>d</sub>(q̇<sub>d</sub> − q̇) + q̈<sub>d</sub>) + bias,
   with k<sub>p</sub> = 1000 and critical damping.

The gripper is the environment's own.

## Prerequisite: the shield

PACS needs `safety_shield_py` in the simulation venv:

```bash
cd Submission/code
python3 -m hacs sim build-shield                         # needs HACS_SHIELD_DIR, git, a C++17 compiler, CMake, Eigen3
python3 -m hacs sim check shield-model calvin_turn_on_led --task calvin_turn_on_led   # the shield's capsules vs our arm
```

See [01 Installation](01_installation.md#24-pacss-shield-only-for-the-pacs-baseline) for the patches.

## Run it

```bash
python3 -m hacs sim reproduce calvin --method pacs
python3 -m hacs sim reproduce isaac  --method pacs
python3 -m hacs sim reproduce calvin --method pacs --tasks turn_on_led --sets static moving   # a subset
```

`reproduce` sets PACS's faster normal limits: `shield_joint_speed=2.0`, `shield_normal_acc=5.0`,
`shield_normal_jerk=200.0` (rad/s, rad/s², rad/s³). It also gives PACS longer time caps, because it moves slower:

| Set | CALVIN | Isaac Lab |
|---|---|---|
| none | 45 s | 45 s |
| static | 45 s | 30 s |
| moving | 30 s | 30 s |

To run it by hand with the same limits:

```bash
python3 -m hacs sim eval calvin_turn_on_led --task calvin_turn_on_led --method pacs --policy calvin_dp \
        --seed0 scene --seconds 45 --envs 11 --out results/sim/pacs_test \
        --set shield_joint_speed=2.0 --set shield_normal_acc=5.0 --set shield_normal_jerk=200.0
```

## Expected results

From `logs/sim/pacs/`:

| Scene set | Success % | Contact or robot hits % |
|---|---|---|
| CALVIN, static | 2.9 | 4.2 |
| CALVIN, moving | 42.2 | 0.2 |
| Isaac Lab, static | 0.0 | 0.0 |
| Isaac Lab, moving | 73.8 | 0.2 |

A persistent obstacle stops PACS in front of it: changing only the timing cannot carry the arm past it. A moving ball
crosses the path and leaves, so PACS waits and resumes.
