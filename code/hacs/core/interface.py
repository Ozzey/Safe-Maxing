"""The two interfaces of the comparison: a task is an Environment, a safety method is a SafetyMethod.

Environment    the task and ONE measurement of every safety metric, the same for every method. It applies the joint
               torques and finger targets a method gives it, one physics step at a time; it never contains a
               controller. Implementations: hacs/sim/calvin_env.py CalvinEnvironment, hacs/sim/isaac_env.py
               IsaacEnvironment, hacs/real/environment.py RealEnvironment (hacs/real/torque_server.py
               ServerEnvironment, hacs/real/teleop.py TeleopEnvironment).
SafetyMethod   one method = its own controller + its own safety check + its rule for a refused proposal, and its own
               timing: how long one action lasts, how many actions of a plan it executes, how many plans it asks the
               policy for, when the policy observes. Implementations: hacs/core/method.py (HACS, the policy alone),
               hacs/core/baselines.py (PACS); by name: hacs/core/methods.py METHODS.

One policy period (spec_.dt, 100 ms) of an evaluation (hacs/sim/evaluate.py):
    for obs in method.observations(): policy.observe(obs)       # what the policy saw since the last period
    n = method.want()                                           # > 0: n sampled plans are wanted now
    plan = policy.sample(n) if n else None                      # (n, H, action): whole action sequences from now on
    info = method.step(env, plan)                               # calls env.apply(torque, finger) env.substeps times
and an episode ends when env.success, env.periods >= env.spec_.horizon, or the evaluator drops it.
"""
from abc import ABC, abstractmethod

import numpy as np

from .geometry import rotvec

# The action spaces of the methods' policies. An action is (7,) in [-1, 1]; the last number is the gripper command (> 0
# close). `inputs`: the groups of Environment.observation() a policy of this space is trained on (one definition of every
# group for all methods); a policy told the obstacle also gets 'obstacle'. HACS and the policy alone take the
# benchmark's own actions (action_space 'native': Environment.native_apply / native_targets).
ACTION_SPACES = dict(
    # The baselines (PACS's benchmark: robomimic's delta actions): hand position change 0.05 m * a[0:3] and orientation
    # change 0.5 rad * a[3:6] (axis-angle, world frame, applied as R(delta) R), both from the hand pose reached
    # ("achieved"). Inputs: PACS's observation (hand pose, gripper, object; no velocities).
    hand_pose_delta=dict(inputs=('hand', 'handle'), position=0.05, rotation=0.5),
)


def pose_delta_label(p0, R0, p1, R1, gripper):
    """Label of a recorded motion in 'hand_pose_delta': the hand went from pose (p0, R0) to (p1, R1) during one action of
    the method (its action duration) with gripper command `gripper`. Returns (7,) in [-1, 1]: the position change / 0.05
    m and the orientation change (R1 = R(delta) R0) / 0.5 rad, clipped. This is the motion the action asked for when the
    method's controller reaches its goal within the action (PACS: the joint trajectory passes through every waypoint)."""
    s = ACTION_SPACES['hand_pose_delta']
    a = np.r_[(np.asarray(p1, float) - p0) / s['position'], rotvec(np.asarray(R1, float) @ np.asarray(R0, float).T) / s['rotation']]
    return np.r_[np.clip(a, -1., 1.), 1. if gripper > 0 else -1.]


class Environment(ABC):
    """A task. What every environment provides to methods, their controllers and their safety checks.

    The arm, for every method (hacs/core/robot.py; methods read the arm only through these, never through the simulator):
      robot_model      hacs/core/robot.py RobotModel: kinematics at any joint configuration, the arm's description, its
                       sphere cover
      joint_state()    current (q (7,), dq (7,), fingers (2,))
      clock            simulation time (s): the time of the obstacle measurements and of a method's own timing
      physics_dt       one physics step (s)
      mass_matrix()    (7, 7) the arm's mass matrix at the current state
      bias_torques()   (7,) gravity, Coriolis and centrifugal torques at the current state
    The task, for every method and the evaluator:
      spec_            hacs/core/spec.py Spec of the task (the trailing underscore keeps clear of gym's `spec`)
      robot_name       which robot: the shield's fitted arm capsules (hacs/core/assets/shield_capsules_<robot>.json)
      torque_limits    (7, 2) arm actuator torque range (N m); the arm actuators are direct torque motors
      measured         the floating obstacles as measured last: list of dict(kind, slot, pos, vel, half, round, rate, error,
                       time[, clearance]) (rounded axis-aligned boxes; rate = declared speed bound, error = declared position
                       error, time = simulation time d.time of the measurement; pos + vel (t - time) is where it is
                       predicted; clearance = the distance the benchmark's collision rule requires, for obstacles without
                       a shape of their own)
      time, periods    episode time (s) and number of finished policy periods
      success          the task's success test has held at the end of some period of this episode
      substeps         physics steps per policy period
      arm              the arm's description (PACS's shield and inverse kinematics): dict(
                         model       'panda': the robot description of PACS's shield (robot_parameters_panda.yaml),
                         joint_offset (7,): joint angle in that description's convention = this model's angle + offset,
                         q_limits    (2, 7) joint position limits of this model,
                         flange      (body id, offset (3,)): Panda's flange frame (link 8 of the Panda URDF), the end
                                     effector of PACS's inverse kinematics: that body's frame moved by offset)
    """

    @abstractmethod
    def joint_state(self):
        """(q (7,), dq (7,), fingers (2,)) now."""

    def mass_matrix(self):
        """(7, 7) the arm's mass matrix at the current state."""
        raise NotImplementedError

    def bias_torques(self):
        """(7,) the arm's gravity, Coriolis and centrifugal torques at the current state."""
        raise NotImplementedError

    @abstractmethod
    def set_scene(self, plan):
        """The scene of the next episodes: floating obstacles (placement, motion, size) and optionally a start pose of the
        arm (hacs/sim/scenes.py plans)."""

    @abstractmethod
    def reset(self, seed=None):
        """Start an episode in the current scene. Reset randomness (joint jitter, obstacle measurement noise) is drawn
        from `seed`. The start state does not depend on the method."""

    def apply(self, torque, finger=None):
        """One physics step with arm torques `torque` (7,) and finger target `finger` (m), then the step's measurement.
        finger=None: the environment's own gripper drives the fingers (grip()). Every `substeps` steps a policy period
        ends: the obstacles are measured, the success test is evaluated."""
        raise NotImplementedError

    def grip(self, command):
        """The environment's own gripper (the one of its benchmark): the gripper number of one policy action (> 0
        close), given when the action starts; apply(torque, None) then moves the fingers."""
        raise NotImplementedError

    @abstractmethod
    def base_pose(self):
        """Position (3,) and rotation (3, 3) of the robot's base (link 0) in the world."""

    def support_boxes(self):
        """World axis-aligned boxes [(lo (3,), hi (3,))] of the static surfaces the arm could pin an obstacle against (a
        table), for the checks that use them (PACS's PFL: constrained contact). Default: none."""
        return []

    @abstractmethod
    def observation(self):
        """The policy input by group (dict of float32 arrays), one definition for every method: 'hand' (hand pose and
        gripper), the benchmark's own groups (CALVIN: 'robot_obs', 'object', 'rgb_static', 'rgb_gripper',
        'instruction'; Isaac Lab: 'robot_obs', 'table_cam', 'wrist_cam', 'instruction'),
        'obstacle' (the measured obstacles: for policies that are told the obstacle). Which groups a policy uses:
        ACTION_SPACES[...]['inputs']."""

    @abstractmethod
    def metrics(self):
        """The episode's measurement so far (dict): success and time, and the safety metrics
        (type 1 obstacle hit while the arm moves, the obstacle reaching the arm at rest, type 2 scene contact,
        type 3 self contact, type 4 hand force over its limits) with their flags under 'violations'."""


class SafetyMethod(ABC):
    """A safety method: its controller, its safety check, its rule for a refused proposal and its timing. Subclasses set
    `action_space` (a key of ACTION_SPACES) and the timing below, and implement prepare() and act(); this class keeps
    the plan, the observations for the policy and the per-episode bookkeeping.

    Timing (class attributes, a method's own values):
      samples    action sequences the method asks the policy for at once (alternatives, most wanted first)
      horizon    actions of a plan executed before the next plan (the policy's action horizon)
      action_s   duration of one action (s): `horizon * action_s` is the time between plans unless the method drops a
                 plan earlier
    A plan is the policy's whole predicted sequence from now on: (samples, H, 7), H >= horizon.
    The method records the policy's observation (observe()) at the end of each of its own environment steps, so the
    policy's observation history has the spacing of the method's own code."""
    action_space = None
    samples = 1
    horizon = 2
    action_s = 0.1

    @abstractmethod
    def prepare(self, env):
        """Start of an episode (after env.reset()): controller state, the check's scene. Returns a dict for the
        evaluation row (e.g. whether the resting arm passes the check)."""

    @abstractmethod
    def act(self, env):
        """One policy period with the current plan (self.plan, self.at = index of the next action in it): compute the
        torque of every physics step with the method's controller and apply it with env.apply(); call observe(env) at the
        end of each of the method's environment steps. Returns dict(executed = index of the executed sequence or -1,
        braked = the method's own fallback was executed, refused = reasons, actions = the actions executed in this
        period, in the method's action space (after its filter), intervened (optional, default
        executed != 0) = the safety check changed what the policy asked for)."""

    def close(self):
        pass

    def reset(self, env):
        self.count = dict(periods=0, braked=0, intervened=0, refused={})
        self.plan, self.at, self.seen = None, 0, []
        info = self.prepare(env)
        self.observe(env)                       # the observation the episode starts from
        return info

    def observe(self, env):
        """Record the policy's observation now."""
        self.seen.append(env.observation())

    def observations(self):
        """The observations recorded since the last call, oldest first."""
        out, self.seen = self.seen, []
        return out

    def want(self):
        """Number of sampled action sequences the method wants before its next period (0: it goes on with its plan)."""
        return self.samples if self.plan is None else 0

    def step(self, env, plan=None):
        """One policy period (see act()); `plan` = new sequences from the policy (only when want() asked for them)."""
        if plan is not None:
            self.plan, self.at = np.asarray(plan, float), 0
        if self.plan is None:
            raise RuntimeError('no plan: the method asked for one (want()) and was not given it')
        info = self.act(env)
        info.setdefault('intervened', info['executed'] != 0)
        if self.plan is not None:               # (a method may drop its plan in act(): then it plans again now)
            self.at += int(round(env.spec_.dt / self.action_s))
            if self.at >= min(self.horizon, self.plan.shape[1]):
                self.plan = None
        c = self.count
        c['periods'] += 1
        c['braked'] += int(info['braked'])
        c['intervened'] += int(info['intervened'])
        for reason in info['refused']:
            key = reason.split(':')[0]
            c['refused'][key] = c['refused'].get(key, 0) + 1
        return info

    def episode(self):
        """The method's numbers of the episode so far."""
        return dict(self.count, refused=dict(self.count['refused']))


def trace_period(env, layer, info, seen_log):
    """One period of an episode's trace (2026-11-27: every evaluation logs it; cheap, nothing scored or changed): time,
    arm joints, flange position, the method's step info and its new log entries (HACS: detour / hold / guard), the
    obstacle's true position, as measured and its estimate and velocity, the period's smallest gap from the arm's spheres to
    it (cm; < 0: overlap; where the environment computes it)."""
    r = lambda x, n=3: None if x is None else np.round(np.asarray(x, float), n).tolist()      # noqa: E731
    q = env.joint_state()[0]
    out = dict(t=round(float(env.clock), 2), q=r(q), hand=r(env.robot_model.flange(q)[0], 4),
               step={k: v for k, v in (info or {}).items() if k in ('executed', 'braked', 'refused', 'intervened')})
    log = getattr(layer, 'log', None)
    if isinstance(log, list) and len(log) > seen_log:
        out['events'] = log[seen_log:]
    o = getattr(env, 'static', None)
    if o is not None and hasattr(env, '_obstacle_pos'):
        out['ball'] = r(env._obstacle_pos(env.clock), 4)
    if getattr(env, 'measured', None):
        m = env.measured[0]
        out['meas'] = dict(pos=r(m.get('pos'), 4), est=r(m.get('pos_est'), 4), vel=r(m.get('vel'), 3))
    gap = getattr(env, 'period_gap', np.inf)
    if np.isfinite(gap):
        out['gap_cm'] = round(100 * gap, 2)
        env.period_gap = np.inf
    return out, (len(log) if isinstance(log, list) else 0)
