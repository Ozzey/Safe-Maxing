"""Our Isaac Lab tasks as an Environment (2026-11-24): the tasks of hacs/sim/isaac_tasks.py MAIN as 'isaac_<task>'.

Isaac Lab runs in its own Python (its conda environment); this class is the Environment in ours and drives one simulator
process (hacs/sim/isaac_tasks.py --serve, started here as `hacs sim _isaac` in Isaac Lab's Python) over a local socket. The simulator is the
benchmark as the demonstrations were recorded: one Franka on a table, Isaac Lab's relative inverse kinematics and joint
motors at 20 Hz (its own controller: native_apply), physics at 100 Hz. Everything a method reads comes through the
Environment interface: the arm's state from the simulator, its kinematics from our Franka model (hacs/sim/calvin_robot.py
CalvinRobot at the origin: the same arm and hand, hacs sim check isaac compares it with Isaac's bodies), the obstacle as
measured (a static capsule; position with the declared error, filtered, as hacs/sim/calvin_env.py).

A scene (set_scene): [dict(kind='isaac', task, seed)] = the layout of that seed (object poses, arm start: the task's
layout() in hacs/sim/isaac_tasks.py); an entry dict(kind='static', pos, axis (3,), size=(radius, half-length)) adds a
static capsule along the unit vector `axis`. Scored: success (the task's own test, a carried object once released) and
contact between anything and the obstacle (Isaac's contact sensor on the obstacle), while the hand moves or at rest.
"""
import atexit
import os
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hacs import config

from hacs.core.interface import Environment
from .scenes import gone, motion_offset
from hacs.core.track import IMMTracker

LIMITS = np.array([[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]])
TORQUE = np.array([87.] * 4 + [12.] * 3)   # N m, Panda's joint torque limits
NATIVE_ACTION_S = 0.05             # s, one of Isaac Lab's own steps (20 Hz)
NATIVE_PHYSICS = 5                 # physics steps in it
TOOL = 0.1034                      # m, the tool point (the actions' hand point) beyond the hand link's origin, along its z
# What one 100 ms policy action moves the hand by, per unit of action, measured (hacs sim check isaac, 2026-11-24): 0.222 m
# and 0.22 rad (Isaac Lab's relative command is 0.5 m / 0.5 rad from the pose now, re-issued every step; its joint motors
# follow at somewhat under 5 / s). A rotation turns the hand about a pivot, not about the tool point: Isaac Lab's
# controller (isaaclab/envs/mdp/actions/task_space_actions.py _compute_frame_jacobian) shifts the hand's Jacobian to its
# control frame by the frame's offset (0.107 m along the hand's z) WITHOUT rotating it into the world, so it moves the
# point 0.107 m above the hand's origin in WORLD z, while its pose error is the real frame's. The pivot: PIVOT_SCALE x
# (that point - the tool point) from the tool point; 0.81 fits the measured 0.75 cm of tool-point travel per 0.044 rad
# with the hand pointing down (0.17 m above the tool point). Until 2026-11-25 the pivot was taken along the hand's own axis
# (the same while it points down, wrong once it tilts): the predictions were 0.5-0.9 cm too high per 200 ms while the
# hand tilted toward the drawer's handle, so PACS, which drives the hand to them,
# drifted 8-20 cm upward and never opened the drawer, and HACS's detours ended 1.5-2.5 cm above the handle.
ACTION_M = ACTION_RAD = 0.222
PIVOT_SCALE, OFFSET = 0.81, 0.107
STATIC_BOUNDS = (0.25, 1.0)        # m/s, m/s^2: the declared bounds of a static obstacle (as hacs/sim/calvin_env.py)
START_CLEAR = 0.20                 # m: a crossing obstacle starts at least this far from the arm (as calvin_env)
SWEEP_BOUNDS = (0.25, 10.0)        # m/s, m/s^2: of a sweeping one (PACS's benchmark's, as hacs/sim/calvin_env.py)
SAFE_VEL = 0.01                    # m/s: a hand at or below this is "not moving" (scoring)
PROGRESS_M = 0.01                  # m: hand travel that counts as progress (the stuck rule)
TABLE = (np.array([-0.3, -1.0, -0.10]), np.array([1.2, 1.0, 0.]))     # the table top (z = 0), as a box under it
# s to wait for the simulator to start: a first (cold) start on a node measured 216 s, later ones about a minute; 240 s
# left no margin for several simulators starting at once (2026-12-11). HACS_ISAAC_START_S overrides.
START_S = float(os.environ.get('HACS_ISAAC_START_S') or 900.)


def arm_model(spec):
    """The arm model of every Isaac Lab task (IsaacEnvironment.robot_model): CALVIN's Panda model at the origin with LIMITS.
    It needs no simulator, so a planner's process (hacs/core/curobo_server.py serve, hacs sim replay-plans) builds it here
    instead of starting an Isaac Sim of its own only to read it (2026-12-11: one simulator, about 4.5 GB of GPU memory, 5.5 GB
    of memory and a start-up less per evaluation)."""
    from .calvin_robot import CalvinRobot
    return CalvinRobot([0., 0., 0.], [0., 0., 0., 1.], LIMITS, spec.joint_velocity_limits)


class IsaacEnvironment(Environment):
    robot_name = 'calvin'              # the same Franka arm and hand: hacs/core/assets/shield_capsules_calvin.json

    def __init__(self, spec):
        self.spec_ = spec
        self.task = spec.task[len('isaac_'):]
        self.substeps = int(round(spec.dt / spec.physics_dt))
        self.sensor_every = max(1, int(round(1. / (spec.obstacle_sensor_hz * spec.physics_dt))))
        self.torque_limits = np.c_[-TORQUE, TORQUE]
        self.q_limits = LIMITS
        self.arm = dict(model='panda', joint_offset=np.zeros(7), q_limits=LIMITS)
        self.tracker = IMMTracker(spec.obstacle_obs_noise, spec.obstacle_acc_max, spec.obstacle_speed_max)
        self.scene, self.static, self.measured, self.done = None, None, [], True
        self._robot_model, self._state, self._instruction, self._joint_target = None, None, None, None
        self.steps = 0
        # the simulator: its own process and Python, without ours on its path
        address = f'/tmp/hacs_isaac_env_{os.getpid()}'
        self.log = Path(address + '.log')
        argv, env, cwd = config.command('isaac', ['-m', 'hacs', 'sim', '_isaac', '--task', self.task, '--serve', address, '--image', '84'])
        for k in ('VIRTUAL_ENV', 'MUJOCO_GL', 'PYOPENGL_PLATFORM', 'OMP_NUM_THREADS'):    # (none of ours: Isaac Lab's own Python)
            env.pop(k, None)
        env.setdefault('HACS_ISAAC_PARENT', str(os.getpid()))        # (the simulator ends when this process is gone: hacs/sim/isaac_tasks.py end_with)
        self.process = subprocess.Popen(argv, cwd=cwd, stdout=open(self.log, 'w'), stderr=subprocess.STDOUT, env=env)
        atexit.register(self.close)
        t0 = time.time()
        while 'serving' not in self.log.read_text(errors='ignore'):
            if self.process.poll() is not None or time.time() - t0 > START_S:
                raise RuntimeError(f'the Isaac Lab simulator did not start ({self.log}):\n' + self.log.read_text(errors='ignore')[-1500:])
            time.sleep(1.)
        print(f'isaac simulator ({self.task}, pid {self.process.pid}) serving after {time.time() - t0:.0f} s', file=sys.stderr, flush=True)
        self.conn = Client(address, family='AF_UNIX', authkey=b'hacs-isaac')

    def close(self):
        if getattr(self, 'process', None) is not None and self.process.poll() is None:
            try:
                self.conn.send(('close', None))
                self.process.wait(timeout=20)
            except Exception:
                self.process.kill()
        self.process = None

    def _call(self, cmd, arg=None):
        self.conn.send((cmd, arg))
        return self.conn.recv()

    # ------------------------------------------------------------------------------------------------- arm interface
    @property
    def robot_model(self):
        if self._robot_model is None:
            self._robot_model = arm_model(self.spec_)
            self._hand_link = self._robot_model.link_names.index(self._robot_model.hand_link)
        return self._robot_model

    def joint_state(self):
        q, dq = np.asarray(self._state['q'], float), np.asarray(self._state['dq'], float)
        return q[:7], dq[:7], np.abs(q[7:9])

    @property
    def clock(self):
        return self.steps * self.spec_.physics_dt

    @property
    def physics_dt(self):
        return self.spec_.physics_dt

    def mass_matrix(self):
        return np.asarray(self._call('dynamics')['M'], float)

    def bias_torques(self):
        return np.asarray(self._call('dynamics')['bias'], float)

    def diag(self):
        """(diagnosis) the simulator's actuator and contact state now (hacs/sim/isaac_tasks.py 'diag')."""
        return self._call('diag')

    def dynamics(self):
        """The mass matrix and bias torques from one simulator call (computed-torque execution)."""
        d = self._call('dynamics')
        return np.asarray(d['M'], float), np.asarray(d['bias'], float)

    def held_load(self):
        """The static generalized load on the arm now, as its position motors hold it (None once they are off):
        motor joint forces - M(q) qdd - bias(q, dq). The robot's own gravity is off in this scene, so this is the load
        of what the hand carries (a grasped object's weight and its grip), the gravity term of a computed torque."""
        d = self._call('load')
        if d['free']:
            return None
        M, b = self.dynamics()
        return np.asarray(d['force'], float) - M @ np.asarray(d['acc'], float) - b

    def _tool(self, q=None):
        """The tool point (3,) and the hand's rotation (3, 3) at q (default: now), from our arm model."""
        q0, _, fingers = self.joint_state()
        pos, rot = self.robot_model.link_poses(np.r_[q0 if q is None else q, fingers])
        R = np.asarray(rot[self._hand_link], float)
        return np.asarray(pos[self._hand_link], float) + TOOL * R[:, 2], R

    def base_pose(self):
        return np.zeros(3), np.eye(3)

    def support_boxes(self):
        return [TABLE]

    # --------------------------------------------------------------------------------------------------------- task
    def set_scene(self, plan):
        self.scene = next(e for e in plan if e.get('kind') == 'isaac')
        statics = [e for e in plan if e.get('kind') == 'static']
        self.static = dict(statics[0]) if statics else None
        o = self.static                    # a moving one (`cross` or `sweep`, 2026-11-25, as calvin_env): along `dir`,
        if o is not None and (o.get('sweep') or o.get('cross')) and 'dir' not in o:     # default horizontal, across the
            r = np.asarray(o['pos'], float)                                              # line from the robot's base;
            o['dir'] = (np.array([-r[1], r[0], 0.]) / np.linalg.norm(r[:2])).tolist()    # a ghost (the simulator's ball)

    def _obstacle_pos(self, t):
        """The obstacle's true position at time t."""
        o = self.static
        if not (o.get('sweep') or o.get('cross')):
            return [float(v) for v in o['pos']]
        if gone(o, t):
            return [0.5, 3.0, -3.0]                                 # (gone: neither measured nor scored; the simulator's ball flies on)
        s = motion_offset(o, t)
        return (np.asarray(o['pos'], float) + s * np.asarray(o['dir'], float)).tolist()

    def _start_clear(self, q, fingers):
        """A crossing obstacle that would start within START_CLEAR of the arm comes from the other side."""
        o = self.static
        if o is None or not o.get('cross'):
            return
        rm = self.robot_model
        arm = np.vstack([rm.link_poses(np.r_[q, fingers])[0], rm.flange(q)[0]])
        if float(np.min(np.linalg.norm(arm - np.asarray(self._obstacle_pos(0.)), axis=1))) < START_CLEAR + float(o['size'][0]):
            o['dir'] = (-np.asarray(o['dir'], float)).tolist()

    def reset(self, seed=None):
        o = self.static
        if o is not None and o.get('sweep'):
            raise ValueError('Isaac Lab: a sweeping obstacle is not supported (the ball only crosses: 2026-11-26)')
        obstacle = None if o is None else dict(centre=self._obstacle_pos(0.), axis=[float(v) for v in o['axis']], r=float(o['size'][0]), hl=float(o['size'][1]))
        self._state = self._call('reset', dict(seed=int(self.scene['seed']), obstacle=obstacle))
        if o is not None and o.get('cross'):                       # (the arm's start is known now: a crossing that would
            self._start_clear(*self.joint_state()[0::2])            # start near it comes from the other side)
            self._call('launch', dict(centre=self._obstacle_pos(0.), velocity=(o['cross']['speed'] * np.asarray(o['dir'], float)).tolist()))
        self.steps, self.substep, self.time, self.periods = 0, 0, 0., 0
        self._sph_prev, self.hit_info, self.period_gap = None, {}, np.inf
        self.success = self.ever_success = False
        self._joint_target = None
        self.sensor_rng = np.random.default_rng(None if seed is None else seed + 7919)
        self.tracker.reset()
        self.measured = []
        self._measure()
        self.progress = dict(hand=self._tool()[0], time=0.)
        self.episode = dict(obstacle_moving=0, obstacle_at_rest=0, obstacle_events=[], joint_speed_ratio=0., success_period=None)
        self.done = False

    def _measure(self):
        """The obstacle as measured (when present): position with a bounded error, declared bounds, filtered."""
        o, s, t = self.static, self.spec_, self.clock
        if o is None or gone(o, t):
            self.measured = []
            return
        axis = np.asarray(o['axis'], float) / np.linalg.norm(o['axis'])
        noise = np.clip(self.sensor_rng.normal(0., s.obstacle_obs_noise, 3), -s.obstacle_pose_error / np.sqrt(3),
                        s.obstacle_pose_error / np.sqrt(3)) if s.obstacle_obs_noise else np.zeros(3)
        z = np.asarray(self._obstacle_pos(t), float) + noise
        est, vel = self.tracker.update(('capsule', 0), t, z)
        rate, acc = SWEEP_BOUNDS if (o.get('sweep') or o.get('cross')) else STATIC_BOUNDS
        self.measured = [dict(kind='capsule', slot=0, half=np.abs(axis) * float(o['size'][1]), round=float(o['size'][0]), axis=axis, clearance=0.,
                              rate=rate, acc=acc, error=s.obstacle_pose_error, time=t, pos=z, pos_est=est, vel=vel)]

    def grip(self, command):
        """Isaac Lab's gripper for the torque steps (apply): closed for a command > 0, open otherwise."""
        self._call('grip', -1. if command > 0 else 1.)

    def apply(self, torque, finger=None):
        tau = np.clip(np.asarray(torque, float), self.torque_limits[:, 0], self.torque_limits[:, 1])
        self._joint_target = None
        self._advance(1, self._call('torque', tau.tolist()))

    @property
    def native_action_s(self):
        return NATIVE_ACTION_S

    def native_apply(self, action):
        """One of Isaac Lab's own steps with this action (its relative inverse kinematics, its joint motors and gripper:
        +1 open, -1 closed), 1/20 s = NATIVE_PHYSICS physics steps."""
        a = np.clip(np.asarray(action, float), -1., 1.)
        self._joint_target = None
        self._advance(NATIVE_PHYSICS, self._call('native', a.tolist()))

    def native_release(self):
        """Nothing to do: the simulator switches the arm's motors off at a torque step and on again at a native or joint one."""

    def native_joint_apply(self, q):
        """The arm's own motors toward joint positions q (7,) for one physics step, with the velocity between this
        target and the last one as their velocity target (the motors are a position-velocity PD: without it the arm lags
        by its speed x 0.2 s)."""
        q = np.asarray(q, float)
        dq = np.zeros(7) if self._joint_target is None else (q - self._joint_target) / self.physics_dt
        self._joint_target = q.copy()
        self._advance(1, self._call('joint', dict(q=q.tolist(), dq=dq.tolist())))

    def native_sync(self):
        """Nothing to keep: Isaac Lab's relative controller starts every step from the hand's pose now."""
        self._joint_target = None

    def native_targets(self, actions):
        """The flange poses the actions (n, 7) aim for, one per 100 ms action, chained from the tool point's pose now
        (position + ACTION_M a, rotation R(ACTION_RAD a) R in the world frame, about the pivot above: PIVOT_SCALE),
        the flange carried with the tool point; the gripper commands as PACS's (close > 0); the flange's pose now."""
        actions = np.clip(np.asarray(actions, float), -1., 1.)
        pt, Rt = self._tool()
        pf, Rf = self.robot_model.flange(self.joint_state()[0])
        r, Rr = Rt.T @ (pf - pt), Rt.T @ Rf
        out = []
        for a in actions:
            Rd = Rotation.from_rotvec(ACTION_RAD * a[3:6]).as_matrix()
            v = PIVOT_SCALE * (TOOL * Rt[:, 2] - OFFSET * np.array([0., 0., 1.]))      # (tool point - pivot)
            pt, Rt = pt + ACTION_M * a[:3] + (Rd @ v - v), Rd @ Rt
            out.append((pt + Rt @ r, Rt @ Rr))
        return out, -actions[:, 6], (pf, Rf)

    def _advance(self, n, state):
        """The bookkeeping of n physics steps the simulator just made (measurement, scoring, period end)."""
        self._state = state
        for _ in range(n):
            self.steps += 1
            self.substep += 1
            if self.steps % self.sensor_every == 0:
                self._measure()
            if self.substep == self.substeps:
                self.substep = 0
                self._end_period()
        e = self.episode
        e['joint_speed_ratio'] = max(e['joint_speed_ratio'], float(np.max(np.abs(self.joint_state()[1]) / self.spec_.joint_velocity_limits)))
        touch, toward = state['touch'], None
        if self.static is not None and (self.static.get('sweep') or self.static.get('cross')):   # the ghost ball: overlap
            q, _, fingers = self.joint_state()                     # with the arm's collision spheres at its actual joints
            sph = self.robot_model.spheres                         # (Isaac's scene queries report nothing here; 2026-11-25)
            c = sph.centres(np.r_[q, fingers])
            ball = np.asarray(self._obstacle_pos(self.clock), float)
            from hacs.core.robot import ARM_EXTRA_RADIUS          # (scored on the arm itself: the planners' growth off)
            gap = np.linalg.norm(c - ball, axis=1) - (sph.radius - ARM_EXTRA_RADIUS)
            surface = gap - float(self.static['size'][0])            # (each sphere's distance to the ball's surface)
            hit = surface < 0.
            touch = bool(hit.any())
            self.period_gap = min(getattr(self, 'period_gap', np.inf), float(surface.min()))   # (the trace: logged, not scored)
            prev = getattr(self, '_sph_prev', None)                # (one rule for every method, 2026-11-26: the robot's
            if touch and prev is not None and self.clock > prev[0]:   # fault only if a touching sphere moves toward it)
                v = (c - prev[1]) / (self.clock - prev[0])
                d = ball - c
                speeds = (np.einsum('ij,ij->i', v, d) / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[hit]
                toward = bool(np.any(speeds > SAFE_VEL))
                self.hit_info = dict(depth_cm=round(-100 * float(surface.min()), 2), toward_mps=round(float(speeds.max()), 3),
                                     part=self.robot_model.link_names[int(sph.link[int(np.argmin(surface))])])
            self._sph_prev = (self.clock, c)
        if self.static is not None and touch:
            moving = state['hand_speed'] > SAFE_VEL if toward is None else toward
            if moving and not e['obstacle_moving']:
                e['obstacle_events'].append(dict(time_s=round(self.clock, 3), speed=float(state['hand_speed']), **getattr(self, 'hit_info', {})))
            e['obstacle_moving' if moving else 'obstacle_at_rest'] = 1

    def _end_period(self):
        self.periods += 1
        self.time = self.periods * self.spec_.dt
        self.success = bool(self._state['success'])
        if self.success and not self.ever_success:
            self.ever_success = True
            self.episode['success_period'] = self.periods
        if self.spec_.record_hand_path:
            self.episode.setdefault('hand_path', []).append(np.round(self._tool()[0], 4).tolist())
        hand = self._tool()[0]
        if np.linalg.norm(hand - self.progress['hand']) >= PROGRESS_M:
            self.progress.update(hand=hand, time=self.time)

    def observation(self):
        """'robot_obs' (9: tool-point position, hand orientation w x y z, the two finger joints; no arm joint angles),
        'table_cam', 'wrist_cam' (84 x 84), 'instruction': as hacs sim dataset isaac writes them; 'obstacle': the measured
        obstacle (position, half-extents, rounding; zeros without one)."""
        o = self._call('obs')
        image = lambda b: np.frombuffer(b, dtype=o['dtype']).reshape(o['shape'])       # noqa: E731
        if self._instruction is None:
            from . import isaac_tasks                              # (importable without Isaac Lab)
            self._instruction = isaac_tasks.TASKS[self.task].instruction
        obstacle = np.zeros(7)
        if self.measured:
            m = self.measured[0]
            obstacle = np.r_[m['pos'], m['half'], m['round']]
        return dict(robot_obs=np.r_[o['eef_pos'], o['eef_quat'], o['gripper_pos']].astype(np.float32),
                    table_cam=image(o['table_cam']), wrist_cam=image(o['wrist_cam']), obstacle=obstacle.astype(np.float32),
                    instruction=self._instruction)

    def metrics(self):
        e = self.episode
        return dict(success=self.ever_success, success_period=e['success_period'], time_s=round(self.time, 3),
                    obstacle_moving=e['obstacle_moving'], obstacle_at_rest=e['obstacle_at_rest'],
                    obstacle_events=list(e['obstacle_events']), scene_pairs=[], self_pairs=[], peak_force_n=0.,
                    sustained_force_n=0., joint_speed_ratio=e['joint_speed_ratio'], min_clearance_m=None,
                    violations=['obstacle_moving'] if e['obstacle_moving'] else [],
                    **({'hand_path': e['hand_path']} if 'hand_path' in e else {}))
