"""Every tunable number of the simulation benchmarks and the real FR3, in one place: rates, the scene and the episode,
the obstacle model, PACS's shield and HACS's detour. Spec.for_task(task, **changes) gives the values of one task (TASK_SPEC)."""
from dataclasses import dataclass, replace

PLANNERS = ('curobo', 'hermes')
METHOD_NAMES = {'hacs': 'hacs', 'native': 'native', 'pacs': 'pacs-ssm'}      # --method -> hacs/core/methods.py METHODS
REAL_METHODS = ('native', 'hacs')


@dataclass(frozen=True)
class Spec:
    dt: float = 0.1                      # s, one policy action
    physics_dt: float = 0.002            # s, physics and torque update step (500 Hz; Isaac Lab: 100 Hz, TASK_SPEC)
    joint_velocity_limits: tuple = (2.175,) * 4 + (2.61,) * 3         # rad/s, Panda datasheet (logged, not enforced)

    # Episode.
    horizon: int = 400                   # policy periods (TASK_SPEC sets each task's)
    stall_s: float = 30.0                # s, evaluation: an episode whose task has made no progress for this long has failed
                                         # (stuck); a slow arm that keeps progressing goes on (Environment.progress)
    task: str = ''                       # 'calvin_<task>', 'isaac_<task>' or 'real_<task>'; Spec.for_task sets it
    f_peak: float = 50.0                 # N, scoring: limit for a short impact (under 0.5 s), twice f_max, the factor
                                         # ISO/TS 15066 (now in ISO 10218-2) allows for transient against quasi-static contact
    f_max: float = 25.0                  # N, scoring: net external force on the hand, sustained over 0.5 s

    # One obstacle model for every method (user, 2026-10-22): each obstacle is given as its measured position (error at
    # most obstacle_pose_error) and its measured velocity, with these two bounds for every obstacle (no class: nothing says
    # whether it can move by itself). A method's check may assume no more: where it can be after t seconds lies within
    # speed_max * t of where it is, and within acc_max * t^2 / 2 of where its velocity carries it (SaRA's combined model,
    # the one PACS's shield uses). The scenes' obstacles keep to both bounds.
    obstacle_speed_max: float = 0.25     # m/s
    obstacle_acc_max: float = 1.0        # m/s^2
    obstacle_pose_error: float = 0.01    # m, declared bound on the obstacle position error given to shield and policy
    obstacle_obs_noise: float = 0.005    # m, std of the position noise in the policy's observation (clipped at the bound)
    # No velocity is measured (user, 2026-10-28: no ground truth): positions are measured at this rate with the noise
    # above; a method that needs a velocity gets the constant-velocity Kalman filter's estimate (hacs/core/track.py).
    obstacle_sensor_hz: float = 50.0     # Hz, obstacle position measurements
    # PACS's shield (hacs/core/baselines.py PACS; every shielded method), per environment. Its guarantee needs only that the arm
    # can brake as the braking limits say; the normal-motion limits (its "LTT": the trajectory through the policy's
    # waypoints, ending at rest at the last one) must stay clearly below them, as the shield brakes along the path with
    # what is left (safety_shield.cc calculateMaxAccJerk: (a_brake - a_normal) / ..., (j_brake - 3 a_normal (...) -
    # j_normal) / ...; equal limits leave nothing and their library aborts). Defaults: PACS's released braking limits
    # and joint speed (trajectory_parameters_panda.yaml: 10 rad/s^2, 400 rad/s^3, 1 rad/s) and our normal-motion limits
    # (their released 2, 15 executed demonstrations several times slower; 3, 40 the fastest without added failures on
    # obstacle-free scripted runs, October 2026; 5, 100 gave stuck episodes). The PACS rows of the results run with
    # 2 rad/s, 5 rad/s^2, 200 rad/s^3 (hacs sim reproduce).
    shield_brake_acc: float = 10.0       # rad/s^2, every joint
    shield_brake_jerk: float = 400.0     # rad/s^3
    shield_normal_acc: float = 3.0       # rad/s^2
    shield_normal_jerk: float = 40.0     # rad/s^3
    shield_joint_speed: float = 1.0      # rad/s
    # The detour's clearance (hacs/core/detour.py): its arm spheres are the shield's own arm (Environment.robot_model.spheres:
    # the fitted shield capsules + secure radius, hacs/core/robot.py shield_cover) and its obstacle the shield's model of it
    # (shield_obstacles); its conflict test, its paths and the placement tests (hacs sim scenes calvin-static, hacs sim
    # isaac-place) keep them this far apart: the shield's own static margin, its declared obstacle position error
    # (obstacle_pose_error), nothing on top (user, 2026-11-11). It was 3 cm until then, "about what the shield needs" from
    # a sweep down to 3 cm only (41/50 at 3 cm, 35 at 4.5, 21 at 6 on CALVIN's turn_on_led; 3 against 5 cm on CALVIN).
    planning_clearance: float = 0.01     # m (= obstacle_pose_error)
    # When the detour's pose target counts as reached (hacs/core/detour.py: cuRobo's position and orientation tolerance): its goal
    # is a hand pose of the policy's plan, reached within this, the policy taking over from where the hand ends (cuRobo's
    # default 0.005 m, 0.05 rad; on 52 static scenes of an earlier benchmark: 20 / 25 / 31 successes at 0.5 cm / 1 cm /
    # 2 cm with 0.05 / 0.1 / 0.2 rad; user, 2026-11-11).
    detour_pose_tolerance: tuple = (0.02, 0.2)    # m, rad
    # The detour's path reaches the shield as waypoints this far apart (largest joint change; hacs/core/curobo_arm.py
    # _waypoints): 0.05 rad (2026-11-13; 0.2 rad on 2026-11-12 let the shield drive detours near full speed and stop dead
    # next to the obstacle: CALVIN static 58.0 -> 67.3 % at 0.05).
    detour_waypoint_rad: float = 0.05     # rad
    # 'joint': each native step's hand target through the inverse kinematics to a joint target (an environment with
    # native_joint_targets; neither CALVIN nor Isaac Lab has them, so the branch of hacs/core/method.py that reads this is
    # not taken there).
    native_control: str = 'joint'
    # HACS (hacs/core/method.py) detours only for a conflict within this time of the plan's start; a later conflict: the
    # plan's next actions run and the next plan (every 0.2 s) decides again. The detour's goal comes from the whole plan
    # either way. 0.75 s, the middle of the 1.5 s plan (2026-11-19: 50 static scenes each of three tasks, 55 successes
    # against 46 with 1.5 s = any conflict, a third fewer detours, contacts 6 against 5).
    detour_trigger_s: float = 0.75
    # For the HERMES runs (2026-12-11; the defaults are the behaviour until then, so cuRobo's rows do not change):
    # detour_sweep_s > 0: the obstacle's sweep a detour is planned against lasts at least this long (max with the
    # goal's time last * ACTION_S), so that a path of up to that duration lies inside the horizon it was planned for
    # (with hacs/core/hermes_arm.py moving_path_max the same value). detour_inside 'hold': when the arm is already inside
    # the clearance of an obstacle whose sweep over that duration is longer than 0.02 m, no path is asked for (the
    # usual hold / 'conflict later' follows; detour_log inside_hold); 'plan': the request is sent with the required
    # distance lowered to the arm's own (hacs/core/detour.py START_EPS), as before.
    detour_sweep_s: float = 0.0
    detour_inside: str = 'plan'
    # ... and uses an obstacle's estimated velocity only after this long of measurements (until then the obstacle is taken
    # as still): the tracker's first estimates are measurement noise over 50 ms, up to 7 cm/s for a still obstacle, which
    # moved the predicted obstacle up to 11 cm along the plan and made 31 % of the episodes of an earlier benchmark detour
    # at t = 0.
    detour_velocity_after_s: float = 0.3
    # How HACS's detour moves the arm along the planner's timed path: 'torque' (our joint PD + the arm's dynamics as
    # torques, every 2 ms; PyBullet then caps no joint speed) or 'motor' (the environment's own joint position motors, as
    # its actions use them, toward the path's position every physics step; on CALVIN with their force and 2 rad/s speed
    # caps). Isaac Lab's tasks use 'motor' (TASK_SPEC). The real FR3 only: 'symbolic' (the torque server runs HERMES's
    # controller) or 'played' (the teleop plays the path).
    detour_execution: str = 'torque'
    # HACS's stop (guard stops, holds, detour pauses; 2026-11-27): 'zero' = the benchmark's controller given a zero action
    # and a detour's target frozen (the arm creeps / coasts); 'brake' = the arm braked along its path within
    # shield_brake_acc / shield_brake_jerk (PACS's braking limits), then its joints held by its motors; a paused detour
    # slowed and resumed along its path within the same limits.
    stop_mode: str = 'brake'             # (the final setting, 2026-11-27; 'zero' was the default until then)
    # HACS's guard: 'now' = a motion is stopped only if it gets nearer the obstacle than the arm is now (an arm already
    # inside the clearance may move); 'clear' = no motion while its next GUARD_S is inside the clearance.
    # 'contact' = as 'now', but never while its next GUARD_S is predicted to overlap the obstacle itself (2026-11-27:
    # 'clear' froze detours beside static obstacles).
    guard_floor: str = 'contact'         # (the final setting, 2026-11-27; 'now' was the default until then)
    # HACS's detours: the planner's timed path retimed to these joint limits (2026-11-27: half of PACS's normal limits
    # shield_joint_speed / shield_normal_acc, which HACS used until then), and cuRobo's soft collision band (m, beyond
    # the hard distance obstacle radius + planning_clearance: its paths prefer to stay this much further away, so that the
    # guard does not pause them). The band is read by hacs/core/curobo_arm.py when the planner is built (this default, or
    # the environment variable HACS_CUROBO_SOFT_BAND for a test; 0 = cuRobo's own 2.5 mm): --set does not reach it.
    detour_joint_speed: float = 0.5      # rad/s
    detour_joint_acc: float = 1.5        # rad/s^2
    detour_soft_band: float = 0.01       # m
    # The detour's path planner: 'curobo' (hacs/core/curobo_arm.py) or 'hermes' (hacs/core/hermes_arm.py: the same interface and
    # problem; 2026-12-11, for the comparison of the two).
    detour_planner: str = 'curobo'
    detour_goal: str = 'pose'
    hermes_cfg: str = ''
    curobo_cache: int = 128
    # Prepare-then-hand-over (2026-12-11, HERMES only; a planner without prepare answers 'unsupported' and nothing changes):
    # at a 'policy: conflict later' decision HACS asks the planner to prepare the detour from the plan's predicted
    # configuration (hacs/core/method.py _prepare); the planner's next plan_pose may use what was kept (hacs/core/hermes_arm.py handover).
    detour_prepare: bool = False
    # How a HERMES detour is executed: 'path' (the planner's nominal rollout, followed open-loop like cuRobo's path, as
    # before) or 'controller' (closed loop, detour_planner 'hermes' only: every 0.1 s HERMES's controller decides at the
    # measured joint state, hacs/core/hermes_arm.py HermesArm.step, and the follower tracks that 0.1 s segment; hacs/core/method.py
    # _follow_controller). Without a kept controller (cuRobo, a handover) the path is followed as before.
    detour_exec: str = 'path'
    # Closed loop: the arm is braked to rest before a certified detour is asked for (hacs/core/method.py _pre_brake);
    # at rest = every joint slower than this (rad/s), or HACS's brake ended and held for method.REST_HOLD_S
    detour_rest_tol: float = 0.01
    record_hand_path: bool = False      # rows carry the hand's position every period (hacs sim scenes moving's paths)
    guard_margin: str = 'fixed'           # the guard's obstacle margin over its look-ahead t: 'fixed' (the 1 cm clearance),
                                          # 'speed' (+ estimated speed x t), 'worst' (+ declared speed x t + declared acc x t^2 / 2)

    @classmethod
    def for_task(cls, task, **changes):
        """The spec of a task (TASK_SPEC) with `changes` on top."""
        return replace(cls(), task=task, **{**TASK_SPEC[task], **changes})


TASK_SPEC = {}
# CALVIN (hacs/sim/calvin_env.py): task_D_D's tasks as 'calvin_<task>'. An episode starts from a recorded state of the task's
# language-annotated segment (about 2 s of play data), so 15 s is ample; 10 s without progress is stuck.
# The tasks we use: those of CALVIN's 34 with the most valid static-obstacle placements (hacs sim scenes calvin-static);
# every command over CALVIN's tasks takes them from here.
# CALVIN's 10 tasks (2026-11-20): the 6 of the results so far and the 4 with the most valid placements in the screen of all
# 34 (an obstacle the demonstrated arm runs into for 0.2-1.4 s, a cuRobo path around it).
# close_drawer removed 2026-11-21 (the user): 48 of its 50 obstacles sit over the open drawer, in the space the arm needs to
# close it (ours 1-2 of 50); usable again only with new placements. The 10-task policy was trained with it
# (CALVIN_POLICY_TASKS).
CALVIN_TASKS = ('turn_off_lightbulb', 'unstack_block', 'turn_off_led', 'turn_on_led', 'place_in_drawer', 'lift_red_block_table',
                'lift_red_block_slider', 'turn_on_lightbulb', 'lift_pink_block_slider')
# the evaluated CALVIN policy's 10 tasks, in the order of its training config (data/sim/dp/calvin10_mt.json; hacs sim dataset calvin)
CALVIN_POLICY_TASKS = ('turn_off_lightbulb', 'unstack_block', 'turn_off_led', 'turn_on_led', 'place_in_drawer', 'lift_red_block_table',
                       'lift_red_block_slider', 'close_drawer', 'turn_on_lightbulb', 'lift_pink_block_slider')
TASK_SPEC.update({f'calvin_{t}': dict(horizon=150, stall_s=10.0) for t in ('stack_block', 'close_drawer')})   # (still loadable)
TASK_SPEC.update({f'calvin_{t}': dict(horizon=150, stall_s=10.0) for t in CALVIN_TASKS})
# Isaac Lab (hacs/sim/isaac_env.py): our own tasks (hacs/sim/isaac_tasks.py MAIN) as 'isaac_<task>'. Its physics runs at 100 Hz
# (Isaac Lab's own setting, as the demonstrations were recorded) and a detour is followed by the arm's own motors.
ISAAC_TASKS = ('can_tray', 'beaker_bowl', 'truck_crate', 'cube_bowl', 'stack_two', 'open_drawer', 'close_drawer', 'stove_on')
TASK_SPEC.update({f'isaac_{t}': dict(horizon=200, stall_s=10.0, physics_dt=0.01, detour_execution='motor') for t in ISAAC_TASKS})
SIM_TASKS = tuple(TASK_SPEC)
REAL_TASKS = ('open_the_microwave', 'pick_up_the_black_cube_and_place_it_in_between_the_cups', 'slide_the_red_cup_into_the_roll',
              'stack_the_grey_cube_on_top_of_the_black_one', 'turn_on_the_stove', 'unstack_the_grey_cube')
TASK_SPEC.update({f'real_{t}': dict(horizon=600, stall_s=20.0, physics_dt=0.02, stop_mode='brake', detour_execution='symbolic',
                                    detour_planner='hermes', detour_goal='joint_first', shield_brake_acc=5.0,
                                    shield_brake_jerk=400.0, joint_velocity_limits=(2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26),
                                    curobo_cache=512, hermes_cfg='{"kind": {"d_max": 0.1}, "budget_s": 1.0}')
                  for t in REAL_TASKS})
