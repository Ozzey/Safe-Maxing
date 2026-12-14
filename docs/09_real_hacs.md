# 09 Real FR3: HACS (HERMES and cuRobo)

HACS on the robot works as in simulation: the same method class ([code/hacs/core/method.py](../code/hacs/core/method.py)),
the same planners, and the same decision every 200 ms. Only the environment changes
([code/hacs/real/environment.py](../code/hacs/real/environment.py)). Set up the cell first
([07 Real setup](07_real_setup.md)). The tasks and policies are those of [08](08_real_policy_alone.md).

## The two variants

| | HACS + HERMES (default) | HACS + cuRobo |
|---|---|---|
| `--planner` | `hermes` | `curobo` |
| Arm command path (`--arm`) | `server`: the 1 kHz torque server (`sm_franka_server`) | `teleop`: the teleoperation program (`gamepad_teleop --input policy`) |
| How a detour runs | HERMES's controller decides every 0.1 s on the server's joint reference | the timed joint path is sent once, whole, and played at 1 kHz |
| Extra requirement | none | `HACS_TELEOP_DIR`: a built colcon workspace of the `franka_teleop` ROS 2 package |

The torque server can only run HERMES's controller, so `--planner curobo` needs `--arm teleop`. That is the default
for cuRobo.

Real-robot settings, the `real_*` entries of [code/hacs/core/spec.py](../code/hacs/core/spec.py):

- episodes up to 60 s, ended after 20 s without hand progress;
- detour goal `joint_first`: the plan's joint configurations first, then hand poses;
- HERMES with a disturbance bound `d_max=0.1` and a 1 s planning budget;
- braking at 5 rad/s² and 400 rad/s³;
- the guard checks the running motion every 20 ms.

## HACS + HERMES

```bash
cd Submission/code
python3 -m hacs real start --mode hacs                    # torque server, cameras, bridge, EdgeTAM, the page
```

If no torque server is running, `start` starts one with `HACS_SERVER_MODE` (default `--real`). To start it yourself at
the enable device first:

```bash
python3 -m hacs real server --real                        # terminal 1: holds the arm until an episode starts
python3 -m hacs real start --mode hacs                    # terminal 2: finds the running server
```

On the page:

1. In Setup, choose the task, its policy and method `hacs`, then press **Load**. HERMES is built when the page starts,
   which takes about 30 s.
2. Place the obstacle and click it in the static view (EdgeTAM tracks it from then on).
3. **Start**. While the episode runs, the camera view shows the plan (green clear, red in conflict), any detour (cyan),
   and who drives the arm.

From the terminal (the robot side running):

```bash
python3 -m hacs real eval --task real_turn_on_the_stove --policy real_baku_stove_40k --method hacs \
        --planner hermes --episodes 10 --name stove_hacs_hermes
```

## HACS + cuRobo

```bash
python3 -m hacs real curobo-server                        # optional, own terminal: cuRobo built once and kept warm
python3 -m hacs real start --mode hacs --planner curobo   # the teleoperation program instead of the torque server
```

Without `curobo-server`, the page builds its own cuRobo, which takes 30–60 s. Restart `curobo-server` after a new camera
calibration: its arm model carries the wrist camera's spheres. From the terminal:

```bash
python3 -m hacs real eval --task real_open_the_microwave --policy real_baku_microwave_40k --method hacs \
        --planner curobo --episodes 10 --name microwave_hacs_curobo
```

The teleoperation program's motion settings (`<HACS_TELEOP_DIR>/config/teleop.conf`) must agree with the cell's
`arm_motion.conf`; `hacs real start` warns when they don't.

## Moving obstacle

In Setup, tick *moving obstacle*. It sets the guard's speed margin (`guard_margin="speed"`) and the moving bounds, as
on the simulation's moving sets.

## Recorded results

Table V of the paper:

| Variant | Base + obstacle: SR | Base + obstacle: HR | + HACS: SR | + HACS: HR |
|---|---|---|---|---|
| Planner (cuRobo) | 66.7 (16/24) | 100.0 (24/24) | 95.5 (21/22) | 0.0 (0/22) |
| Symbolic (HERMES) | 100.0 (32/32) | 100.0 (32/32) | 94.9 (37/39) | 2.6 (1/39) |

The episodes are in `logs/real/hacs_hermes/` and `logs/real/hacs_curobo/`. On the robot, success and hits
are labelled by the operator, by hand, at the end of each episode. The symbolic row, with `logs/real/policy_only/`, is recomputed by
`python3 docs/tools/summarize_logs.py`.
