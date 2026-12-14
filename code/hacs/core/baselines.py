"""The baseline safety methods of the comparison, one class each behind hacs/core/interface.py SafetyMethod, written from PACS's
released code (arXiv 2511.06385; human-robot-gym branch diffusion_policy, their robomimic fork, their shield
sara-shield-pacs). The robot's base pose, joint state, measured obstacles and the arm's description come through the
Environment interface (hacs/core/interface.py).

Shared: the policy's actions are hand pose changes ('hand_pose_delta': 0.05 m * a[0:3], 0.5 rad * a[3:6], gripper a[6]);
the controllers run every CONTROL_DT = 2 ms as in their simulation (one physics step);
the gripper is the environment's own (Environment.grip, once per action); torques are clipped to the actuator range.

PACS      mode 'SSM' or 'PFL' (their two shield types): the 2 actions of a plan -> inverse kinematics chained from the
          measured joint angles -> 2 joint waypoints (clipped to the joint limits) -> their shield's trajectory through the
          waypoints (newLongTermTrajectoryFromWaypoints; Ruckig Pro replaced by our free chained-Ruckig version,
          hacs/sim/assets/free_waypoints.patch; hacs/core/spec.py shield_* limits) -> the shield's step every 2 ms (reachable sets of arm and obstacles,
          keep the verified path or brake along it) -> their joint law tau = M(q) (kp (q_d - q) + kd (qd_d - qd) + qdd_d)
          + bias, kp 1000, critical damping. One plan per 200 ms. Refusal rule: the shield's own (it brakes along the path
          and resumes); the policy is asked again at its fixed rate.
          mode 'OFF' (PACS's own ablation without a shield): the same pipeline with their library's OFF type, whose
          verification always passes: the trajectory through the waypoints is followed and never braked (the "no filter"
          row).

The arm's model, as their code: M is the arm's mass matrix (their code: the arm block of MuJoCo's), refreshed once per
environment step of their code (their controller's run_controller does not update it), the bias the arm's gravity,
Coriolis and centrifugal torques. Every method here reads the arm only through the Environment interface (joint_state,
clock, physics_dt, mass_matrix, bias_torques, robot_model: hacs/core/robot.py), never the simulator.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hacs import config

from . import ASSETS
from .geometry import expmap, rotvec
from .interface import ACTION_SPACES, SafetyMethod

# PACS's shield source (HACS_SHIELD_DIR, hacs sim build-shield): its configuration files, byte-identical to human-robot-gym's copy
SHIELD_CONFIG = config.path('HACS_SHIELD_DIR', '<HACS_SHIELD_DIR is not set>') / 'safety_shield' / 'config'
CONTROL_DT = 0.002          # s, their controller and shield sample time
POSITION, ROTATION = ACTION_SPACES['hand_pose_delta']['position'], ACTION_SPACES['hand_pose_delta']['rotation']
PARKED = np.array([0., 0., -10.])     # where their shield is shown an obstacle when a scene has none


class FlangeIK:
    """PACS's inverse kinematics front end (human_robot_gym/wrappers/ik_position_delta_wrapper.py, ik_waypoints_delta_
    wrapper.py) for one hand-pose action from joint angles q: target = Panda's flange pose moved by the action, position
    p + 0.05 a[0:3], orientation R(0.5 a[3:6]) R (world frame), from the flange pose at q.
    On the environment's model of the arm (Environment.robot_model: flange pose and Jacobian),
      damped least squares q += (J^T J + LAMBDA I)^-1 J^T e (e = position error and axis-angle orientation error, world
      frame), each step clamped to MAX_STEP rad on any joint, at most 50 iterations, stopping when the position error is
      below 1e-3 m: their call's settings (PyBullet calculateInverseKinematics, residualThreshold 1e-3, maxNumIterations
      50, no joint limits, no null-space terms). PyBullet's iteration itself is not documented; LAMBDA = 0.36 (0.6^2, the
      default damping of Bullet's inverse kinematics) reproduced their call best of the values tried (on a
      Panda, 60 random cases: median largest joint difference 0.018 rad, flange 1.9 mm apart; their call itself stops
      5.6 mm from its target in the median).
    Joint limits (user, 2026-10-15): the solver keeps every joint inside its range (the arm's limits, as the waypoints are
      clipped to): a joint that reaches a limit is held there and the remaining joints solve for the pose (active set).
      Their call passes no limits to PyBullet, so the solution can leave the range and their controller then clips it,
      which turns the hand away from the target where a task works near a limit.
    Joint angles in and out are the environment's own."""
    LAMBDA, MAX_STEP, ITERATIONS, RESIDUAL = 0.36, np.pi / 4, 50, 1e-3

    def __init__(self, robot, clip=True):
        self.robot = robot.fork()                                   # hacs/core/robot.py RobotModel (Environment.robot_model)
        self.limits = np.asarray(robot.q_limits, float)
        self.clip = clip                                            # their action range [-1, 1]; False: a converted
                                                                    # native action's larger step kept (hacs/core/method.py)

    def flange(self, q):
        """Flange position (3,) and rotation (3, 3) at arm joint angles q."""
        return self.robot.flange(q)

    def solve(self, q, action):
        """Joint angles (7,) that put the flange where `action` (7,) asks, starting from q."""
        a = np.asarray(action, float)[:6]
        a = np.clip(a, -1., 1.) if self.clip else a
        p, R = self.flange(q)
        target_p, target_R = p + POSITION * a[:3], expmap(ROTATION * a[3:6]) @ R
        q = np.array(q, float)
        for _ in range(self.ITERATIONS):
            p, R = self.flange(q)
            if np.linalg.norm(target_p - p) < self.RESIDUAL:
                break
            J = self.robot.flange_jacobian(q)
            e = np.r_[target_p - p, rotvec(target_R @ R.T)]
            free = np.ones(7, bool)
            while True:                                             # joints at a limit that the step pushes out are held
                step = np.zeros(7)
                step[free] = np.linalg.solve(J[:, free].T @ J[:, free] + self.LAMBDA * np.eye(free.sum()), J[:, free].T @ e)
                largest = np.abs(step).max()
                if largest > self.MAX_STEP:
                    step *= self.MAX_STEP / largest
                out = free & ((q + step < self.limits[0]) | (q + step > self.limits[1]))
                if not out.any() or out.sum() == free.sum():
                    break
                free &= ~out
            q = np.clip(q + step, self.limits[0], self.limits[1])
        return q


def control_steps(env):
    """Physics steps per control step, and control steps per policy period. A control step is CONTROL_DT, or one physics
    step where the environment's physics is slower than that (Isaac Lab: 10 ms)."""
    k = max(1, int(round(CONTROL_DT / env.physics_dt)))
    step = k * env.physics_dt
    n = int(round(env.spec_.dt / step))
    if (env.physics_dt <= CONTROL_DT and abs(step - CONTROL_DT) > 1e-12) or abs(n * step - env.spec_.dt) > 1e-9:
        raise ValueError('the control step must be a whole number of physics steps and of a policy period')
    return k, n


def shield_obstacles(measured):
    """Their shield's model of the measured obstacles (its "human" measurement format): per obstacle one SaRA body through
    one point (a sphere) or two points (the axis segment of a capsule, the long axis of a box), thickness = the diameter
    that encloses the obstacle's measured shape (the shield adds the declared position error all round); an obstacle with
    no size of its own (a measured point, as PACS's moving point) is THICKNESS across, as their configuration gives
    their single measured point (human_reach_test_single_joint_cm_kf.yaml). Returns (joints: list of (name, obstacle
    index, offset (3,) from its centre), bodies: list of (name, proximal joint, distal joint, thickness))."""
    THICKNESS = 0.1
    joints, bodies = [], []
    for k, o in enumerate(measured):
        if 'segments' in o:
            for j, (a, b) in enumerate(o['segments']):
                joints += [(f'o{k}s{j}a', k, a), (f'o{k}s{j}b', k, b)]
                bodies.append((f'o{k}s{j}', f'o{k}s{j}a', f'o{k}s{j}b', 2. * (o['radius'] + float(o['round']))))
            continue
        half, rnd = np.asarray(o['half'], float), float(o['round'])
        axis = int(np.argmax(half))
        others = np.delete(half, axis)
        thickness = 2. * (rnd + float(np.linalg.norm(others))) or THICKNESS
        if 'axis' in o:                              # a capsule along any direction (o['axis'], unit): its own segment
            e, thickness = float(np.linalg.norm(half)) * np.asarray(o['axis'], float), 2. * rnd
            joints += [(f'o{k}a', k, -e), (f'o{k}b', k, e)]
            bodies.append((f'o{k}', f'o{k}a', f'o{k}b', thickness))
        elif half[axis] > 1e-9:
            e = np.zeros(3)
            e[axis] = half[axis]
            joints += [(f'o{k}a', k, -e), (f'o{k}b', k, e)]
            bodies.append((f'o{k}', f'o{k}a', f'o{k}b', thickness))
        else:
            joints.append((f'o{k}', k, np.zeros(3)))
            bodies.append((f'o{k}', f'o{k}', f'o{k}', thickness))
    if not bodies:                               # their shield needs a measured body: one far away
        joints, bodies = [('none', -1, np.zeros(3))], [('none', 'none', 'none', THICKNESS)]
    return joints, bodies


class PACS(SafetyMethod):
    """PACS (mode 'SSM', 'PFL' or 'OFF') with their shield library (safety_shield_py) configured for the environment's arm
    and base; see the module docstring for the pipeline. Per episode the shield is reset like their controller's
    (sara_shield_controller.py reset: base pose, measured joint angles, simulation time, the static surfaces); it is built
    anew only when the obstacles' shapes or bounds change (their shield fixes its obstacle model when it is built; OFF:
    below). The obstacles: Environment.measured, as points (shield_obstacles) at their latest position measurement (no
    velocity is measured; their shield's Kalman filter runs on the positions), the speed and acceleration bounds every method gets
    with the measurement (o['rate'], o['acc']; hacs/core/spec.py obstacle_speed_max, obstacle_acc_max by default; their
    configuration has 1 m/s, 10 m/s^2) and its position
    error bound, its Kalman filter and contact energies. Static scene: the environment's support surfaces
    (Environment.support_boxes: PACS's benchmark its table, the others none), which their shield uses only in PFL's
    constrained-contact test (safety_shield.cc verifyHumanReachEnergyContactCases; SSM never reads them); it checks nothing
    else of the environment. (Until 2026-11-11 a hard-coded box from their controller, z 0.77-0.82 m, base x +- 0.75, y +- 1 m,
    was given in every environment: it never affected SSM; PFL results before then used it.)
    Joint limits: Environment.arm['q_limits'] (in the description's convention through joint_offset) for the waypoint
    clipping and the shield's planning.
    Mode 'OFF': their reset with the OFF type marks the path safe and so replaces the reset verified trajectory with the
    last monitored one (updateSafePath(true)): a shield built with OFF indexes an empty trajectory (segmentation fault), and
    a used shield reset to OFF first commands the pose where the previous episode ended (1.3 rad away on joint 1 in 2 of 5
    light-switch episodes: the arm was thrown at 4 times its joint speed limit). So for OFF a new shield is built every
    episode, as SSM, stepped once at the start pose, and then reset to OFF: its first commanded pose is the measured one
    (checked on 10 episodes in none of which PFL braked: OFF gives the same episodes as PFL to the last
    digit)."""
    action_space = 'hand_pose_delta'
    horizon, action_s = 2, 0.1
    KP = 1000.

    # The shield's braking limits, normal-motion limits and joint speed: per environment, hacs/core/spec.py shield_*.

    ESTIMATE_MIN = 0.001       # m/s: bounds='estimated', the speed bound at least this

    def __init__(self, env, mode='SSM', bounds='declared'):
        import safety_shield_py as ss
        self.ss = ss
        self.mode, self.bounds = mode, bounds
        self.spec = env.spec_
        self.kd = 2. * np.sqrt(self.KP)
        robot = env.robot_model
        native = getattr(env, 'native_action_s', None) is not None
        self.ik = FlangeIK(robot, clip=not native)                  # (a native 10 Hz action can move the hand 10 cm)
        self.hold, self.steps = control_steps(env)
        # their shield advances its trajectory by CONTROL_DT at every step: where a control step is longer (Isaac Lab:
        # one 10 ms physics step) it is stepped that many times per control step (2026-11-24; else it ran 5 times slower)
        self.shield_steps = max(1, int(round(self.hold * env.physics_dt / CONTROL_DT)))
        if robot.name != 'panda':
            raise ValueError('their shield is configured here for the Panda only')
        self.offset = np.asarray(robot.joint_offset, float)
        self.limits = np.asarray(robot.q_limits, float)
        self.shield_limits = self.limits + self.offset
        self.robot_name = env.robot_name
        self.shield, self.declared = None, None
        # a policy of the benchmark's own actions (an Environment with native_action_s: CALVIN, Isaac Lab; hacs/core/method.py):
        # its plans (one action per 100 ms) converted to PACS's actions on arrival (step)
        self.native = getattr(env, 'native_action_s', None) is not None
        self.periods_per_step = int(round(self.horizon * self.action_s / env.spec_.dt))

    @staticmethod
    def _write(cfg, prefix):
        import yaml
        handle, path = tempfile.mkstemp(suffix='.yaml', prefix=prefix)
        with open(handle, 'w') as f:
            yaml.safe_dump(cfg, f)
        return path

    def _robot_file(self, made):
        """Their Panda description with each link's capsule replaced by the one fitted to the environment's robot, and its
        joint transforms by that robot's own where the file has them
        (hacs/core/assets/shield_capsules_<robot>.json: the least capsule holding every collision-mesh
        point of that link in their link frames; their margin, secure_radius, kept). Every robot must have one (no fallback
        to their own Panda capsules)."""
        path = SHIELD_CONFIG / 'robot_parameters_panda.yaml'
        fitted = ASSETS / f'shield_capsules_{self.robot_name}.json'
        if not fitted.exists():
            raise FileNotFoundError(f'{fitted}: no fitted shield capsules for robot {self.robot_name!r}')
        import yaml
        cfg = yaml.safe_load(path.read_text())
        data = json.loads(fitted.read_text())
        links = data['links']
        if 'transformation_matrices' in data:          # the simulated robot's own kinematics (its URDF)
            cfg['transformation_matrices'] = [float(x) for x in data['transformation_matrices']]
        cfg['enclosures'] = [float(x) for i in range(1, 8) for x in links[f'link{i}']['p1'] + links[f'link{i}']['p2'] + [links[f'link{i}']['radius']]]
        extra = [c for k, c in links.items() if 'joint' in c]    # more capsules on a link (hacs/sim/assets/extra_enclosures.patch)
        if extra:
            cfg['extra_enclosures'] = [float(x) for c in extra for x in [c['joint']] + c['p1'] + c['p2'] + [c['radius']]]
        robot = self._write(cfg, 'pacs_robot_')
        made.append(robot)
        return robot

    def _config_files(self, bodies, bounds):
        """(trajectory file, obstacle file, temporary files) for a new shield: their trajectory parameters with this arm's
        joint limits, their single-point obstacle configuration with these bodies (joint speed and acceleration bounds,
        Kalman filter, contact energies as theirs)."""
        import yaml
        cfg = yaml.safe_load((SHIELD_CONFIG / 'trajectory_parameters_panda.yaml').read_text())
        cfg['q_min_allowed'], cfg['q_max_allowed'] = self.shield_limits[0].tolist(), self.shield_limits[1].tolist()
        s = self.spec                                             # (hacs/core/spec.py shield_*: per environment)
        cfg['a_max_allowed'], cfg['j_max_allowed'] = [float(s.shield_brake_acc)] * 7, [float(s.shield_brake_jerk)] * 7
        cfg['a_max_ltt'], cfg['j_max_ltt'] = [float(s.shield_normal_acc)] * 7, [float(s.shield_normal_jerk)] * 7
        cfg['v_max_allowed'] = [float(s.shield_joint_speed)] * 7
        trajectory = self._write(cfg, 'pacs_trajectory_')
        made = [trajectory]
        cfg = yaml.safe_load((SHIELD_CONFIG / 'human_reach_test_single_joint_cm_kf.yaml').read_text())
        template = cfg['bodies'][0]
        names = [j[0] for j in self.joints]
        cfg['joint_names'] = names
        cfg['joint_v_max'] = [float(bounds[0])] * len(names)      # the obstacle model of every method: the measured
        cfg['joint_a_max'] = [float(bounds[1])] * len(names)      # obstacles' declared bounds (hacs/core/spec.py by default)
        cfg['measurement_error_pos'] = float(self.spec.obstacle_pose_error)
        cfg['bodies'] = [dict(template, name=name, proximal=a, distal=b, thickness=float(t)) for name, a, b, t in bodies]
        mocap = self._write(cfg, 'pacs_mocap_')
        made.append(mocap)
        return str(trajectory), mocap, made

    def _points(self, env, t):
        """The obstacle points of their measurement format: the latest position measurement, as a sensor delivers it (no
        velocity; their shield filters the positions itself)."""
        out = []
        for name, k, offset in self.joints:
            if k < 0 or k >= len(env.measured):              # (an unused slot, or an obstacle no longer measured: one that
                out.append(PARKED.tolist())                  # left the scene, 2026-11-26)
                continue
            out.append((np.asarray(env.measured[k]['pos'], float) + offset).tolist())
        return out

    def prepare(self, env):
        ss = self.ss
        self.measured_at = None
        self.joints, bodies = shield_obstacles(env.measured)
        pos, rot = env.base_pose()
        quat = Rotation.from_matrix(rot).as_quat()                      # their controller: base quaternion -> intrinsic XYZ
        roll, pitch, yaw = Rotation.from_quat(quat).as_euler('XYZ')
        base = (float(pos[0]), float(pos[1]), float(pos[2]), float(roll), float(pitch), float(yaw))
        self.elements = [ss.AABB(list(map(float, lo)), list(map(float, hi))) for lo, hi in env.support_boxes()]
        shield_type = getattr(ss.ShieldType, self.mode)
        q = (env.joint_state()[0] + self.offset).tolist()
        bounds = (max((o.get('rate', self.spec.obstacle_speed_max) for o in env.measured), default=self.spec.obstacle_speed_max),
                  max((o.get('acc', self.spec.obstacle_acc_max) for o in env.measured), default=self.spec.obstacle_acc_max))
        key = (tuple(bodies), base, bounds)
        if key != self.declared or self.mode == 'OFF':
            trajectory, mocap, made = self._config_files(bodies, bounds)
            robot_file = self._robot_file(made)
            built = ss.ShieldType.SSM if self.mode == 'OFF' else shield_type     # (OFF: see the class docstring)
            try:
                self.shield = ss.SafetyShield(sample_time=CONTROL_DT, trajectory_config_file=trajectory,
                                              robot_config_file=robot_file, mocap_config_file=mocap,
                                              init_x=base[0], init_y=base[1], init_z=base[2], init_roll=base[3], init_pitch=base[4],
                                              init_yaw=base[5], init_qpos=q, environment_elements=self.elements, shield_type=built,
                                              eef_contact_type=ss.ContactType.WEDGE)
            finally:
                for path in made:
                    Path(path).unlink()
            self.shield.step(0.0)                                        # (their controller does this once when it is built)
            self.declared = key
        self.shield.reset(init_x=base[0], init_y=base[1], init_z=base[2], init_roll=base[3], init_pitch=base[4], init_yaw=base[5],
                          init_qpos=q, current_time=env.clock, environment_elements=self.elements, shield_type=shield_type,
                          eef_contact_type=ss.ContactType.WEDGE)
        self.motion = None
        self.count_step = dict(env_steps=0, unsafe_env_steps=0)
        self.phase, self.unsafe_step = 0, False
        return {}

    def _bounds(self, env):
        """Called every control step before the shield's step. bounds='declared' (PACS): the obstacles' declared bounds the
        shield was built with. bounds='estimated': each obstacle's speed bound is its current estimated speed (the
        filter's, at least ESTIMATE_MIN) and its acceleration bound the declared one (SafetyShield.setHumanMaxVelAcc,
        hacs/sim/assets/obstacle_bounds.patch): the shield assumes no obstacle gets faster than the filter says it is."""
        if self.bounds == 'estimated':
            m, low = env.measured, self.ESTIMATE_MIN
            self.shield.setHumanMaxVelAcc([low if k < 0 or k >= len(m) else max(float(np.linalg.norm(m[k]['vel'])), low) for _, k, _ in self.joints],
                                          [low if k < 0 or k >= len(m) else float(m[k]['acc']) for _, k, _ in self.joints])

    def step(self, env, plan=None):
        if plan is not None and self.native:
            from .method import convert_plan
            plan = convert_plan(env, plan, self.horizon)
        return super().step(env, plan)

    def _goal(self, env):
        """Their joint waypoints of this environment step (called at its start): the plan's 2 actions' chained IK, clipped
        to the joint limits."""
        q = env.joint_state()[0]
        points = []
        for action in self.plan[0, self.at:self.at + self.horizon]:
            q = self.ik.solve(q, action)                         # chained from the previous solution (their wrapper)
            points.append(np.clip(q, self.limits[0], self.limits[1]) + self.offset)        # clipped by their controller
        return np.array(points)

    def act(self, env):
        shield = self.shield
        goal = self._goal(env) if self.phase == 0 else None
        action = self.plan[0, self.at]
        env.grip(action[6])
        if self.phase == 0:                          # their controller's mass matrix: refreshed every environment step
            self.M = env.mass_matrix()               # (PACS sets a goal at each one; a method may keep its trajectory)
        unsafe = False
        for k in range(self.steps):
            t = env.clock
            stamp = max(o['time'] for o in env.measured) if env.measured else None
            if stamp is None:                        # (no obstacle measured: the parked points, now)
                shield.humanMeasurement(self._points(env, t), t)
            elif stamp != getattr(self, 'measured_at', None):        # each reading once, at its own time (2026-11-26:
                shield.humanMeasurement(self._points(env, t), stamp)  # repeating the latest one at every control step
                self.measured_at = stamp                              # made a moving obstacle stop and jump to their filter)
            self._bounds(env)
            if k == 0 and goal is not None:
                shield.newLongTermTrajectoryFromWaypoints(goal.tolist())
            for j in range(self.shield_steps):       # (their shield's 2 ms samples within this control step)
                motion = shield.step(t + j * CONTROL_DT)
                unsafe |= not shield.getSafety()
            q, dq, _ = env.joint_state()
            q_d = np.asarray(motion.getAngle()) - self.offset
            error = self.KP * (q_d - q) + self.kd * (np.asarray(motion.getVelocity()) - dq)
            tau = self.M @ (error + np.asarray(motion.getAcceleration())) + env.bias_torques()
            tau = np.clip(tau, env.torque_limits[:, 0], env.torque_limits[:, 1])
            for _ in range(self.hold):
                env.apply(tau, None)
        self.motion = motion                         # the shield's last commanded motion (a method's own checks)
        self.unsafe_step |= unsafe
        self.phase += 1
        self.observe(env)                            # every policy period (100 ms): the policy's training spacing
        if self.phase == self.periods_per_step:      # end of their environment step
            self.count_step['env_steps'] += 1
            self.count_step['unsafe_env_steps'] += int(self.unsafe_step)
            self.phase, self.unsafe_step = 0, False
        return dict(executed=0, braked=unsafe, refused=['shield'] if unsafe else [], actions=[action], intervened=unsafe)

    def episode(self):
        return dict(super().episode(), **self.count_step)
