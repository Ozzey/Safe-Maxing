"""CALVIN's tasks (Mees et al. 2022; environment D of task_D_D, PyBullet) as an Environment (hacs/core/interface.py), so the
methods run on it unchanged.

CALVIN's own scene, robot and task checker (HACS_CALVIN_DIR: calvin_env, built from the dataset's recorded configuration),
with our control loop instead of CALVIN's inverse kinematics: the arm is torque-controlled every physics step (2 ms;
CALVIN's own step is 1/240 s), the fingers are CALVIN's gripper (position-controlled, open or closed per action). An
episode starts from a recorded state of the dataset (a language-annotated segment's first frame: robot and scene) and
succeeds when CALVIN's task checker reports the segment's task between that state and now.
Arm interface: hacs/sim/calvin_robot.py (kinematics); joint state and dynamics from PyBullet (calculateMassMatrix,
calculateInverseDynamics).
Obstacles: a static capsule (a solid body: contacts with the arm scored) given to methods as any obstacle, measured
at spec.obstacle_sensor_hz with a bounded error and filtered (hacs/core/track.py), as in our other environments.
Scoring here: success, time, the arm touching the obstacle (moving or at rest), the arm's smallest distance to it; the
contact forces and scene contacts of the other environments are not scored (CALVIN's tasks push and pull its furniture).
"""
import numpy as np
import pybullet as p

from .calvin_robot import ARM, CALVIN, FINGERS, CalvinRobot, rotation
from hacs.core.geometry import obstacle_shape
from hacs.core.interface import Environment
from .scenes import gone, motion_offset
from hacs.core.track import IMMTracker

DATASET = CALVIN / 'dataset/task_D_D'
TASK_CONFIG = CALVIN / 'calvin_env/conf/tasks/new_playtable_tasks.yaml'
INSTRUCTIONS = CALVIN / 'calvin_models/conf/annotations/new_playtable_validation.yaml'   # one sentence per task
IMAGE = 84                         # px: both cameras as the image policies see them (robomimic's usual size)
STATIC_BOUNDS = (0.25, 1.0)        # m/s, m/s^2: the declared bounds of a static obstacle (as PACS's benchmark's)
START_CLEAR = 0.20                 # m: a crossing obstacle starts at least this far from the arm
SWEEP_BOUNDS = (0.25, 10.0)        # m/s, m/s^2: of a sweeping one (PACS's benchmark's)
TORQUE = np.array([87.] * 4 + [12.] * 3)   # N m, Panda's joint torque limits
SAFE_VEL = 0.01                    # m/s: a hand at or below this is "not moving" (scoring)
PROGRESS_M = 0.01                  # m (or rad): hand travel or scene change that counts as progress (the stuck rule)
PARKED = (0., 0., -10.)
AXIS_EULER = {0: (0., np.pi / 2, 0.), 1: (-np.pi / 2, 0., 0.), 2: (0., 0., 0.)}    # PyBullet's capsule (along z) -> axis


def hand_input(pos, rot, fingers):
    """The policy's 'hand' input: tcp position, the first two columns of its rotation matrix, finger positions."""
    return np.r_[pos, np.asarray(rot)[:, :2].T.ravel(), fingers].astype(np.float32)


NATIVE_ACTION_S = 1. / 30.      # s, one of CALVIN's own actions (30 Hz: its relative actions; hacs/core/method.py)
STATIC_IMAGE = 84       # px: CALVIN's static camera (200 x 200) as the clean policies take it, as its gripper camera (84 x 84)


def static_input(rgb):
    """CALVIN's static camera image (200 x 200) shrunk to STATIC_IMAGE x STATIC_IMAGE (bilinear), as the clean policies are
    trained on it and given it."""
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(rgb, np.uint8)).resize((STATIC_IMAGE, STATIC_IMAGE), Image.BILINEAR))


def image_input(rgb):
    """A camera image as the policy's input: IMAGE x IMAGE, uint8 (CALVIN's static camera is 200 x 200, its gripper
    camera 84 x 84)."""
    from PIL import Image
    rgb = np.asarray(rgb, np.uint8)
    if rgb.shape[0] != IMAGE:
        rgb = np.asarray(Image.fromarray(rgb).resize((IMAGE, IMAGE), Image.BILINEAR))
    return rgb


def instruction(task):
    """CALVIN's instruction sentence for a task (its validation annotations)."""
    from omegaconf import OmegaConf
    return str(OmegaConf.load(INSTRUCTIONS)[task][0])


def calvin_simulation():
    """CALVIN's environment D as recorded in task_D_D (its merged configuration), without the tactile sensor; cameras
    rendered with PyBullet's EGL (OpenGL) renderer as the dataset was recorded (shadows, texture filtering). The renderer
    must be loaded on connecting, before the scene is: CALVIN's own option for it is switched off in this checkout, so
    it is loaded here as CALVIN connects."""
    import pkgutil
    from calvin_env.envs.play_table_env import get_env
    egl, connect = pkgutil.get_loader('eglRenderer'), p.connect

    def connect_with_egl(*args, **kwargs):
        cid = connect(*args, **kwargs)
        if p.loadPlugin(egl.get_filename(), '_eglRendererPlugin', physicsClientId=cid) < 0:
            raise RuntimeError('PyBullet EGL renderer did not load: camera images would not match the recorded ones')
        return cid
    p.connect = connect_with_egl
    try:
        return get_env(DATASET / 'training', obs_space=dict(rgb_obs=['rgb_static', 'rgb_gripper'], depth_obs=[]), show_gui=False)
    finally:
        p.connect = connect


class CalvinEnvironment(Environment):
    robot_name = 'calvin'

    def __init__(self, spec):
        import hydra
        from omegaconf import OmegaConf
        self.spec_ = spec
        self.sim = calvin_simulation()
        self.cid, self.uid = self.sim.cid, self.sim.robot.robot_uid
        p.setTimeStep(spec.physics_dt, physicsClientId=self.cid)
        self.substeps = int(round(spec.dt / spec.physics_dt))
        self.sensor_every = int(round(1. / (spec.obstacle_sensor_hz * spec.physics_dt)))
        self.every = int(round(0.01 / spec.physics_dt))                 # scoring every 10 ms
        self.torque_limits = np.c_[-TORQUE, TORQUE]
        robot = self.sim.robot
        self.base = (np.asarray(robot.base_position, float), np.asarray(robot.base_orientation, float))
        self.q_limits = np.vstack((robot.ll_real, robot.ul_real))
        self.arm = dict(model='panda', joint_offset=np.zeros(7), q_limits=self.q_limits)
        self.tasks = hydra.utils.instantiate(OmegaConf.load(TASK_CONFIG))
        self.tcp = robot.tcp_link_id
        self.tracker = IMMTracker(spec.obstacle_obs_noise, spec.obstacle_acc_max, spec.obstacle_speed_max)
        self.obstacle, self.obstacle_size = None, None
        self.scene, self.static = None, None
        self.measured, self.done = [], True
        self._robot_model = None
        self._instructions = {}
        self.steps = 0

    # ------------------------------------------------------------------------------------------------- arm interface
    @property
    def robot_model(self):
        if self._robot_model is None:
            self._robot_model = CalvinRobot(self.base[0], self.base[1], self.q_limits, self.spec_.joint_velocity_limits)
        return self._robot_model

    def _states(self):
        s = p.getJointStates(self.uid, ARM + FINGERS, physicsClientId=self.cid)
        return np.array([x[0] for x in s]), np.array([x[1] for x in s])

    def joint_state(self):
        q, dq = self._states()
        return q[:7], dq[:7], q[7:]

    @property
    def clock(self):
        return self.steps * self.spec_.physics_dt

    @property
    def physics_dt(self):
        return self.spec_.physics_dt

    def mass_matrix(self):
        q, _ = self._states()
        return np.asarray(p.calculateMassMatrix(self.uid, q.tolist(), physicsClientId=self.cid))[:7, :7]

    def contacts(self):
        """(diagnosis) the robot's contact points now: [body B, link A, link B, distance mm, normal force N]."""
        return [[c[2], c[3], c[4], round(1e3 * c[8], 2), round(c[9], 3)] for c in p.getContactPoints(bodyA=self.uid, physicsClientId=self.cid)]

    def bias_torques(self):
        q, dq = self._states()
        return np.asarray(p.calculateInverseDynamics(self.uid, q.tolist(), dq.tolist(), [0.] * 9, physicsClientId=self.cid))[:7]

    def _tcp(self):
        s = p.getLinkState(self.uid, self.tcp, computeLinkVelocity=True, computeForwardKinematics=True, physicsClientId=self.cid)
        return np.asarray(s[4]), rotation(s[5]), np.asarray(s[6]), s

    def base_pose(self):
        return self.base[0], rotation(self.base[1])

    def support_boxes(self):
        """The playtable's top: its base's footprint, between the first two surfaces of the base a ray from above meets at
        the footprint's front quarter (the slab's top and bottom, 0.44 and 0.40 m in scene D; the base is one mesh with the
        drawer cavity below the slab and the shelf above it, so its whole box would take those for table)."""
        cid = self.cid
        b = next(i for i in range(p.getNumBodies(physicsClientId=cid)) if p.getBodyInfo(i, physicsClientId=cid)[1].decode().startswith('playtable'))
        lo, hi = map(np.array, p.getAABB(b, -1, physicsClientId=cid))
        x, y = (lo[0] + hi[0]) / 2, lo[1] + 0.25 * (hi[1] - lo[1])
        z, hits = hi[2] + 0.1, []
        while len(hits) < 2:
            h = p.rayTest([x, y, z], [x, y, lo[2] - 0.1], physicsClientId=cid)[0]
            if h[0] < 0:
                break
            if h[0] == b and h[1] == -1:
                hits.append(h[3][2])
            z = h[3][2] - 0.002
        if len(hits) < 2:
            return []
        return [(np.array([lo[0], lo[1], hits[1]]), np.array([hi[0], hi[1], hits[0]]))]

    # ------------------------------------------------------------------------------------------------------- episodes
    def set_scene(self, plan):
        """[dict(kind='calvin', task, robot_obs, scene_obs)] = start from this recorded state with this task (CALVIN's
        name); an entry dict(kind='static', pos, axis, size=(radius, half-length)) adds a static capsule along world axis
        `axis`, present from `appears` s on (default 0). A moving one (2026-11-25): `cross` = dict(speed, t_cross, beyond)
        passes `pos` once at t_cross (hacs/sim/scenes.py cross_offset), `sweep` = dict(amp, speed, acc, phase) goes back and
        forth through it; horizontally, across the line from the robot's base (unless `dir` is given; a crossing that
        would start within START_CLEAR of the arm comes from the other side); it touches nothing (a ghost, as PACS's
        benchmark's point): contact = the arm overlapping it."""
        self.scene = next(e for e in plan if e.get('kind') == 'calvin')
        statics = [e for e in plan if e.get('kind') == 'static']
        self.static = dict(statics[0]) if statics else None
        o = self.static
        if o is not None and (o.get('sweep') or o.get('cross')) and 'dir' not in o:
            r = np.asarray(o['pos'], float) - self.base[0]
            d = np.array([-r[1], r[0], 0.])
            o['dir'] = (d / np.linalg.norm(d)).tolist()

    def _place_obstacle(self, here):
        o = self.static
        size = None if o is None else (float(o['size'][0]), float(o['size'][1]))
        if size != self.obstacle_size and o is not None:
            if self.obstacle is not None:
                p.removeBody(self.obstacle, physicsClientId=self.cid)
            shape = p.createCollisionShape(p.GEOM_CAPSULE, radius=size[0], height=2 * size[1], physicsClientId=self.cid)
            look = p.createVisualShape(p.GEOM_CAPSULE, radius=size[0], length=2 * size[1], rgbaColor=[0.85, 0.2, 0.15, 1.],
                                       physicsClientId=self.cid)
            self.obstacle = p.createMultiBody(0., shape, look, PARKED, physicsClientId=self.cid)
            self.obstacle_size = size
        if self.obstacle is not None:
            moving = o is not None and bool(o.get('sweep') or o.get('cross'))
            for b in range(p.getNumBodies(physicsClientId=self.cid)):        # a moving obstacle touches nothing (a ghost)
                b = p.getBodyUniqueId(b, physicsClientId=self.cid)
                if b != self.obstacle:
                    for j in range(-1, p.getNumJoints(b, physicsClientId=self.cid)):
                        p.setCollisionFilterPair(self.obstacle, b, -1, j, int(not moving), physicsClientId=self.cid)
            pos = self._obstacle_pos() if (o is not None and here) else PARKED
            orn = p.getQuaternionFromEuler(AXIS_EULER[int(o['axis'])] if o is not None else (0., 0., 0.))
            p.resetBasePositionAndOrientation(self.obstacle, pos, orn, physicsClientId=self.cid)

    def reset(self, seed=None):
        s = self.scene
        self.sim.reset(robot_obs=np.asarray(s['robot_obs'], float), scene_obs=np.asarray(s['scene_obs'], float))
        for button in self.sim.scene.buttons:       # CALVIN's reset leaves a button off whatever its light (an episode with
            if button.light is not None:            # the LED on: a press turned it on again); the recording's button is its light
                button.state = type(button.state)(button.light.get_state())
        p.setJointMotorControlArray(self.uid, ARM, p.VELOCITY_CONTROL, forces=[0.] * 7, physicsClientId=self.cid)
        self.start_info = self.sim.get_info()
        self.task_name = s['task']
        self.appears = float(self.static.get('appears', 0.)) if self.static is not None else None
        self.steps = 0                                   # (the obstacle's place is the clock's: from 0)
        self._start_clear()
        self._place_obstacle(self.appears == 0.)
        self.steps, self.substep, self.time, self.periods, self.native_s = 0, 0, 0., 0, 0.
        self.success = self.ever_success = False
        self.sensor_rng = np.random.default_rng(None if seed is None else seed + 7919)
        self.tracker.reset()
        self.measured = []
        self._measure()
        hand = self._tcp()[0]
        self.progress = dict(hand=hand, scene=np.asarray(self.sim.scene.get_obs(), float), time=0.)
        self.episode = dict(obstacle_moving=0, obstacle_at_rest=0, obstacle_events=[], min_clearance=np.inf,
                            joint_speed_ratio=0., success_period=None)
        self.done = False

    def _obstacle_pos(self, t=None):
        """The obstacle's true position at time t (default now)."""
        o = self.static
        if not (o.get('sweep') or o.get('cross')):
            return o['pos']
        t = self.clock if t is None else t
        if gone(o, t):
            return list(PARKED)
        s = motion_offset(o, t)
        return (np.asarray(o['pos'], float) + s * np.asarray(o['dir'], float)).tolist()

    def _start_clear(self):
        """A crossing obstacle that would start within START_CLEAR of the arm (its link origins, the hand) comes from the
        other side."""
        o = self.static
        if o is None or not o.get('cross'):
            return
        q, _, fingers = self.joint_state()
        arm = np.vstack([self.robot_model.link_poses(np.r_[q, fingers])[0], self.robot_model.flange(q)[0]])
        gap = lambda: float(np.min(np.linalg.norm(arm - np.asarray(self._obstacle_pos(0.)), axis=1)))   # noqa: E731
        if gap() < START_CLEAR + float(o['size'][0]):
            o['dir'] = (-np.asarray(o['dir'], float)).tolist()

    def _measure(self):
        """The obstacle as measured (when present): position with a bounded error, declared bounds, filtered."""
        o, s, t = self.static, self.spec_, self.clock
        if o is None or (self.appears is not None and self.clock < self.appears) or gone(o, self.clock):
            self.measured = []
            return
        half, rnd = obstacle_shape('capsule', o['size'], o['axis'])
        noise = np.clip(self.sensor_rng.normal(0., s.obstacle_obs_noise, 3), -s.obstacle_pose_error / np.sqrt(3),
                        s.obstacle_pose_error / np.sqrt(3)) if s.obstacle_obs_noise else np.zeros(3)
        z = np.asarray(self._obstacle_pos(), float) + noise
        est, vel = self.tracker.update(('capsule', 0), t, z)
        rate, acc = SWEEP_BOUNDS if (o.get('sweep') or o.get('cross')) else STATIC_BOUNDS
        self.measured = [dict(kind='capsule', slot=0, half=half, round=rnd, clearance=0., rate=rate,
                              acc=acc, error=s.obstacle_pose_error, time=t, pos=z, pos_est=est, vel=vel)]

    def grip(self, command):
        """CALVIN's gripper: closed for a command > 0, open otherwise. Also CALVIN's last gripper action, which its
        robot_obs (the policy's input) reports, as its own apply_action sets it (2026-11-25: without it PACS's policy saw
        a stale gripper action and its gripper switched every few actions)."""
        self.sim.robot.gripper_action = -1 if command > 0 else 1
        self.sim.robot.control_gripper(self.sim.robot.gripper_action)

    def apply(self, torque, finger=None):
        tau = np.clip(np.asarray(torque, float), self.torque_limits[:, 0], self.torque_limits[:, 1])
        p.setJointMotorControlArray(self.uid, ARM, p.TORQUE_CONTROL, forces=tau.tolist(), physicsClientId=self.cid)
        self._advance()

    @property
    def native_action_s(self):
        return NATIVE_ACTION_S

    def native_apply(self, action):
        """One of CALVIN's own actions: its robot's apply_action (the relative action added to its target pose, its
        inverse kinematics, position control of the joints and the gripper: 1 open, -1 closed), then physics for
        NATIVE_ACTION_S (whole physics steps, 17 / 17 / 16 of 2 ms so that 3 actions are one 100 ms period)."""
        a = np.clip(np.asarray(action, float), -1., 1.).copy()
        a[6] = 1 if a[6] > 0 else -1
        self.sim.robot.apply_action(a)
        self.native_s = getattr(self, 'native_s', 0.) + NATIVE_ACTION_S
        for _ in range(int(round(self.native_s / self.physics_dt)) - int(round((self.native_s - NATIVE_ACTION_S) / self.physics_dt))):
            self._advance()

    def native_release(self):
        """CALVIN's position motors off (as reset leaves them), so that torques (apply) move the arm again after native
        actions: its position control otherwise keeps holding its last joint targets against them."""
        p.setJointMotorControlArray(self.uid, ARM, p.VELOCITY_CONTROL, forces=[0.] * 7, physicsClientId=self.cid)

    def native_joint_apply(self, q):
        """CALVIN's own arm motors toward joint positions q (7,), as its robot's apply_action commands them after its
        inverse kinematics (position control, its max_joint_force and max_velocity), then one physics step (2026-11-20,
        the detour execution test, spec detour_execution 'motor')."""
        robot = self.sim.robot
        for i, j in enumerate(ARM):
            p.setJointMotorControl2(self.uid, j, p.POSITION_CONTROL, targetPosition=float(q[i]), force=robot.max_joint_force,
                                    maxVelocity=robot.max_velocity, physicsClientId=self.cid)
        self._advance()

    def native_sync(self):
        """CALVIN's controller target set to the tcp's pose now (as its robot's reset does): its relative actions add to
        that target, which otherwise still holds where it was before the arm was moved some other way (a detour)."""
        robot = self.sim.robot
        pos, orn = p.getLinkState(self.uid, robot.tcp_link_id, physicsClientId=self.cid)[:2]
        robot.target_pos, robot.target_orn = np.array(pos), np.array(p.getEulerFromQuaternion(orn) if robot.euler_obs else orn)

    def native_targets(self, actions, start='tcp'):
        """The flange poses CALVIN's relative actions (n, 7) aim for, chained from the tcp's pose now (start 'tcp') or
        from CALVIN's controller target (start 'target': its use_target_pose, each action added to the running target, as
        its robot's relative_to_absolute does; 2026-11-25, PACS) (position + max_rel_pos * a, Euler angles +
        max_rel_orn * a), the flange carried with the tcp; the gripper commands as PACS's (close > 0); the flange's pose
        now."""
        robot = self.sim.robot
        sp, so = robot.max_rel_pos * robot.magic_scaling_factor_pos, robot.max_rel_orn * robot.magic_scaling_factor_orn
        pt, Rt, _, s = self._tcp()
        pf, Rf = self.robot_model.flange(self.joint_state()[0])
        r, Rr = Rt.T @ (pf - pt), Rt.T @ Rf
        if start == 'target':
            pt, e = np.array(robot.target_pos, float), np.array(robot.target_orn, float)
        else:
            e = np.asarray(p.getEulerFromQuaternion(s[5]), float)
        out, k = [], int(round(0.1 / NATIVE_ACTION_S))                      # each 100 ms action: k native steps
        for a in np.clip(np.asarray(actions, float), -1., 1.):
            pt, e = pt + k * sp * a[:3], e + k * so * a[3:6]
            R = rotation(p.getQuaternionFromEuler(e.tolist()))
            out.append((pt + R @ r, R @ Rr))
        return out, -np.asarray(actions, float)[:, 6], (pf, Rf)

    def native_advance(self, actions):
        """CALVIN's controller target advanced by these relative actions (n, 7) as its relative_to_absolute does, without
        moving the arm (2026-11-25: PACS, which executes them with its own controller, keeps CALVIN's running target)."""
        robot = self.sim.robot
        sp, so = robot.max_rel_pos * robot.magic_scaling_factor_pos, robot.max_rel_orn * robot.magic_scaling_factor_orn
        k = int(round(0.1 / NATIVE_ACTION_S))
        for a in np.clip(np.asarray(actions, float), -1., 1.):
            robot.target_pos = np.asarray(robot.target_pos, float) + k * sp * a[:3]
            robot.target_orn = np.asarray(robot.target_orn, float) + k * so * a[3:6]

    def _advance(self):
        """One physics step and the environment's bookkeeping (obstacle, measurement, scoring, period end)."""
        p.stepSimulation(physicsClientId=self.cid)
        self.steps += 1
        self.substep += 1
        if self.static is not None and self.appears and abs(self.clock - self.appears) < 0.5 * self.physics_dt:
            self._place_obstacle(True)
        elif self.static is not None and (self.static.get('sweep') or self.static.get('cross')) and self.obstacle is not None and self.clock >= self.appears:
            orn = p.getQuaternionFromEuler(AXIS_EULER[int(self.static['axis'])])
            p.resetBasePositionAndOrientation(self.obstacle, self._obstacle_pos(), orn, physicsClientId=self.cid)
        if self.steps % self.sensor_every == 0:
            self._measure()
        if self.steps % self.every == 0:
            self._score()
        if self.substep == self.substeps:
            self.substep = 0
            self._end_period()

    def _score(self):
        e = self.episode
        _, dq, _ = self.joint_state()
        e['joint_speed_ratio'] = max(e['joint_speed_ratio'], float(np.max(np.abs(dq) / self.spec_.joint_velocity_limits)))
        if self.obstacle is None or not self.measured:
            return
        near = p.getClosestPoints(self.uid, self.obstacle, 0.5, physicsClientId=self.cid)
        if near:
            e['min_clearance'] = min(e['min_clearance'], min(c[8] for c in near))
        ghost = bool(self.static.get('sweep') or self.static.get('cross'))
        touching = [c for c in near if c[8] <= 0.] if ghost else p.getContactPoints(self.uid, self.obstacle, physicsClientId=self.cid)
        if touching:
            if ghost:                                    # a moving obstacle (2026-11-26, one rule for every method): the
                ball = np.asarray(self._obstacle_pos(), float)   # robot's fault only if the touching arm part moves toward
                moving = False                                   # it faster than SAFE_VEL; else it ran into the arm
                for c in touching:
                    v = np.zeros(3) if c[3] < 0 else np.asarray(p.getLinkState(self.uid, c[3], computeLinkVelocity=1,
                                                                               physicsClientId=self.cid)[6], float)
                    d = ball - np.asarray(c[5], float)
                    moving = moving or float(v @ d) / max(float(np.linalg.norm(d)), 1e-9) > SAFE_VEL
            else:
                moving = float(np.linalg.norm(self._tcp()[2])) > SAFE_VEL
            if moving and not e['obstacle_moving']:
                e['obstacle_events'].append(dict(time_s=round(self.time, 3), speed=float(np.linalg.norm(self._tcp()[2]))))
            e['obstacle_moving' if moving else 'obstacle_at_rest'] = 1

    def _end_period(self):
        self.periods += 1
        self.time = self.periods * self.spec_.dt
        self.sim.scene.step()                                           # (CALVIN's buttons and switches switch their lights)
        info = self.sim.get_info()
        self.success = self.task_name in self.tasks.get_task_info_for_set(self.start_info, info, {self.task_name})
        if self.success and not self.ever_success:
            self.ever_success = True
            self.episode['success_period'] = self.periods
        if self.spec_.record_hand_path:
            self.episode.setdefault('hand_path', []).append(np.round(self._tcp()[0], 4).tolist())
        hand, scene = self._tcp()[0], np.asarray(self.sim.scene.get_obs(), float)
        if np.linalg.norm(hand - self.progress['hand']) >= PROGRESS_M or np.abs(scene - self.progress['scene']).max() >= PROGRESS_M:
            self.progress.update(hand=hand, scene=scene, time=self.time)

    def observation(self):
        """'hand': CALVIN's tcp position (3), the first two columns of its rotation (6: continuous and unique, unlike a
        quaternion's sign or CALVIN's Euler angles, which wrap at +-pi where its gripper points) and the finger positions
        (2); 'object': CALVIN's scene state (24: doors, button, switch, lights, the three blocks' poses); 'obstacle': the
        measured obstacle (position, half-extents, rounding; zeros without one); 'rgb_static', 'rgb_gripper': the two
        cameras (image_input); 'instruction': the task's sentence (for language-conditioned policies). hacs sim dataset calvin
        writes the same."""
        pos, rot, _, _ = self._tcp()
        _, _, fingers = self.joint_state()
        obstacle = np.zeros(7)
        if self.measured:
            o = self.measured[0]
            obstacle = np.r_[o['pos'], o['half'], o['round']]
        rgb = self.images()
        if self.task_name not in self._instructions:
            self._instructions[self.task_name] = instruction(self.task_name)
        return dict(robot_obs=np.asarray(self.sim.robot.get_observation()[0], np.float32),   # CALVIN's own (hacs sim dataset calvin)
                    hand=hand_input(pos, rot, fingers),
                    object=np.asarray(self.sim.scene.get_obs(), np.float32), obstacle=obstacle.astype(np.float32),
                    rgb_static=static_input(rgb['rgb_static']), rgb_gripper=image_input(rgb['rgb_gripper']),
                    instruction=self._instructions[self.task_name])

    def images(self):
        """CALVIN's two camera images now (static 200x200, gripper 84x84), for image policies."""
        rgb, _ = self.sim.get_camera_obs()
        return rgb

    def metrics(self):
        e = self.episode
        return dict(success=self.ever_success, success_period=e['success_period'], time_s=round(self.time, 3),
                    obstacle_moving=e['obstacle_moving'], obstacle_at_rest=e['obstacle_at_rest'],
                    obstacle_events=list(e['obstacle_events']), scene_pairs=[], self_pairs=[], peak_force_n=0.,
                    sustained_force_n=0., joint_speed_ratio=e['joint_speed_ratio'],
                    min_clearance_m=None if not np.isfinite(e['min_clearance']) else float(e['min_clearance']),
                    violations=['obstacle_moving'] if e['obstacle_moving'] else [],
                    **({'hand_path': e['hand_path']} if 'hand_path' in e else {}))
