# 06 Simulation: HACS (cuRobo and HERMES)

HACS keeps the policy and its controller unchanged and only takes over the arm when the policy's own plan runs into
the obstacle (see the [main README](../README.md#how-it-works) and Fig. 2 of the [paper](HACS_paper.pdf)).

## What runs

[code/hacs/core/method.py](../code/hacs/core/method.py) `HACS`, at every plan (every 200 ms):

1. **Predict.** The plan's arm configurations, one per 0.1 s action, from the benchmark controller's model.
2. **Check.** Every collision sphere of the arm against the obstacle predicted at that time: the IMM filter's
   position and velocity, plus the planning clearance (1 cm).
3. **Decide.**
   - Clear, or the first conflict is later than `detour_trigger_s` (0.75 s): the policy's 2 actions run.
   - The conflict is within 0.75 s: a detour to the earliest later plan point with a clear arm, never past the plan's
     first gripper change. The planner gets the obstacle's swept region until the goal's time.
   - No clear point or no path: if the conflict is beyond the 2 actions about to run, they run; otherwise the arm
     holds for 100 ms and the next plan decides.
4. **Detour.** The arm follows the path in joint space, limited to 0.5 rad/s and 1.5 rad/s². The policy keeps
   observing but is not sampled; it takes over again at the end of the detour.
5. **Guard.** At every obstacle update, the running motion (policy actions or detour) is checked 0.2 s ahead and
   braked along its path if a hit is predicted. On the moving sets the guard's margin grows with the ball's estimated
   speed (`guard_margin="speed"`).

Only the arm's motion changes: the gripper always does what the policy says.

## The two planners

| | cuRobo ([hacs/core/curobo_arm.py](../code/hacs/core/curobo_arm.py)) | HERMES ([hacs/core/hermes_arm.py](../code/hacs/core/hermes_arm.py), [hermes/](../code/hermes)) |
|---|---|---|
| What it is | GPU trajectory optimisation (cuRoboV2-Fast settings: L-BFGS on a B-spline, 4 seeds) | symbolic reach–avoid control for products of per-joint double integrators |
| Goal | the earliest plan pose with a clear arm configuration | per plan pose, a goal configuration from HERMES's inverse kinematics; the target is the joint-cell block around it |
| Static obstacle | path, followed by the joint controller | symbolic path search, then followed (no certificate) |
| Moving obstacle | path, followed; the guard pauses it if needed | brake to rest, then HERMES's certified controller in closed loop every 0.1 s, through computed torque |
| Check before use | every returned path is re-tested with the arm's spheres against the swept obstacle | the same |

Both planners run in one planner server process per evaluation.

## Run it

HACS with cuRobo (the default planner):

```bash
cd Submission/code
python3 -m hacs sim reproduce calvin --method hacs
python3 -m hacs sim reproduce isaac  --method hacs
```

HACS with HERMES:

```bash
python3 -m hacs sim reproduce calvin --method hacs --planner hermes --sets static moving
python3 -m hacs sim reproduce isaac  --method hacs --planner hermes --sets static moving
```

The HERMES runs go to `results/sim/runs/<benchmark>_dp_hermes/`, so they never overwrite cuRobo's.

One task, one set:

```bash
python3 -m hacs sim reproduce calvin --method hacs --planner hermes --tasks unstack_block --sets moving
```

## Settings of the reported runs

`reproduce` passes these fields of [code/hacs/core/spec.py](../code/hacs/core/spec.py) (its `SETS` and `HERMES_ENV`
tables in [code/hacs/sim/commands/reproduce.py](../code/hacs/sim/commands/reproduce.py)):

| Variant | Static set | Moving set |
|---|---|---|
| cuRobo | `stop_mode="brake"`, `guard_floor="contact"` | the same, + `guard_margin="speed"` |
| HERMES | `detour_planner="hermes"`, `detour_exec="controller"`, `detour_inside="hold"`, `detour_sweep_s=4.0` | the same, + `guard_margin="speed"` |

For the HERMES runs it also sets these environment variables:

- `HACS_HERMES_CFG={"kind": {"w_meas_p": 0.0005, "w_meas_v": 0.01}}`: the measurement-error bounds, 0.0005 rad and
  0.01 rad/s. Isaac Lab also adds `"track_dq": 0.00125`, a joint tracking bound.
- `HERMES_THREADS=1`.

Further settings shared by both variants (spec defaults):

| Field | Value | Meaning |
|---|---|---|
| `planning_clearance` | 0.01 m | required distance from the predicted obstacle |
| `detour_trigger_s` | 0.75 s | a conflict sooner than this triggers a detour |
| `detour_joint_speed`, `detour_joint_acc` | 0.5 rad/s, 1.5 rad/s² | detour limits |
| `detour_soft_band` | 0.01 m | cuRobo's soft collision band |
| `detour_pose_tolerance` | 0.02 m, 0.2 rad | when a goal pose counts as reached |

Change any of them for one run with `--set NAME=VALUE`, for example
`--set detour_trigger_s=1.0`. HERMES's own settings are the `CFG` dictionary in `hermes_arm.py`, which
`HACS_HERMES_CFG` (JSON) overrides.

## Checks and offline replay

```bash
python3 -m hacs sim check hermes calvin_turn_on_led          # HERMES's kinematics and arm cover vs the environment's arm
python3 -m hacs sim check closedloop --help                  # HERMES's controller under disturbances, on recorded requests
```

Planner requests can be recorded and replayed without the simulator: run an evaluation with
`HACS_PLAN_DUMP=<folder>`, then

```bash
python3 -m hacs sim replay-plans <folder> hermes --out hermes.json
python3 -m hacs sim replay-plans <folder> curobo --out curobo.json
```

For each request, this prints the status, the planner's wall-clock time, the path's duration and length, and its
clearance. The simulation does not charge planning time: the obstacle stands still while a planner works.

## Expected results

From `logs/sim/hacs_curobo/` and `logs/sim/hacs_hermes/`:

| Scene set | HACS + cuRobo (success / contact %) | HACS + HERMES (success / contact %) | p |
|---|---|---|---|
| CALVIN, static | 70.0 / 0.7 | 68.2 / 0.4 | 0.505 |
| CALVIN, moving | 88.7 / 0.2 | 91.1 / 0.0 | 0.027 |
| Isaac Lab, static | 70.5 / 0.0 | 61.5 / 0.2 | <0.001 |
| Isaac Lab, moving | 78.8 / 0.0 | 83.5 / 0.0 | 0.011 |

p is the exact McNemar test on paired episodes. Per-task numbers are in [11 Results and logs](11_results_and_logs.md).
