"""The real FR3 as an Environment: the tasks of the teleoperated demonstrations as 'real_<task>'
(hacs/core/spec.py REAL_TASKS).

The cameras, the obstacle and the cell's settings come from the bridge (bridge/bridge.py on the robot PC, started by
`hacs real side`) over a local socket; the arm is driven and read through the 1 kHz torque server
(hacs/real/torque_server.py ServerEnvironment, detour_execution 'symbolic') or the teleop (hacs/real/teleop.py
TeleopEnvironment, 'played'), the subclasses that provide _read, _home, _command, hold, gripper, native_release,
native_sync and, the server's, _fk_check). The benchmark's own controller (native_apply) follows the arm-motion model
of the teleoperated demonstrations (hacs/real/motion_model.py: a TeleMoMa action as a target, current pose + action,
the hand driven at gain x error within the arm-motion settings' speed caps, workspace box and joint limits).

Timing (wall clock): native_apply returns NATIVE_ACTION_S (20 ms) after the previous command, so a 100 ms policy
action is 5 calls with the same action and HACS's guard checks between them. A policy action goes to the arm once per
policy step (as BAKU's own deployment sends it: the target = the hand + the action, kept for the step; the calls in
between send nothing). A stop or a hold is always sent at once. The time a policy samples or HACS plans is not paused:
the arm goes on toward the last target meanwhile.

The arm's model: hacs/real/arm.py RealFranka (the Franka URDF, the FR3's limits, the Franka collision spheres + the
wrist camera's). At every reset its TCP is compared with the robot's O_T_EE (REAL_FK_TOLERANCE_M).

The obstacle (2026-12-11): VOXEL_M voxels from the camera. Clicked on the bridge's page, EdgeTAM's mask + the static
camera's depth gives surface points (base frame, no table: the bridge); here their voxels, only the largest connected
group (stray mask-edge points dropped): what the camera sees, nothing guessed behind it (camera_voxels). The voxels'
runs along one axis are capsules of radius VOXEL_RADIUS that hold them whole (voxel_segments): the shapes HACS checks
and HERMES plans around; their centre goes through the obstacle filter (hacs/core/track.py IMMTracker), declared bounds
OBSTACLE_BOUNDS and error spec.obstacle_pose_error, at the camera frame's time. No new measurement for STALE_S (occluded,
tracker slow or lost): the last capsules are grown by the declared speed bound x its age and kept still; for
STALE_HOLD_S: every command is a hold (the arm stops) until measurements come back. Both are the environment's (logged),
not the method's.

Scored: success, and contact with the obstacle while the arm moves, as told by the operator
(hacs/real/commands/episodes.py: the robot has no contact sensor on the obstacle); logged: the smallest gap between the
arm's spheres and the measured box (min_clearance_m), the joint speed ratio, every hold and late command.
"""
import threading
import time
from multiprocessing.connection import Client

import numpy as np

from hacs import config

from hacs.core.interface import Environment
from hacs.core.track import IMMTracker

# the bridge's local socket (bridge/bridge.py); HACS_BRIDGE: another address (e.g. a test port)
_BRIDGE = config.get('HACS_BRIDGE', '127.0.0.1:47930')
BRIDGE = (_BRIDGE.rsplit(':', 1)[0], int(_BRIDGE.rsplit(':', 1)[1]))
AUTHKEY = b'franka-bridge'
NATIVE_ACTION_S = 0.02             # s, one command to the arm (HACS's guard runs between commands)
FRAME_S = 1. / 30                  # s, the camera stream's poll (the cameras' own rate)
FRAME_MAX_AGE_S = 0.5              # s: older camera frames in an observation are an error (a camera or the stream stopped)
POLICY_STEP_S = 0.1                # s, one policy action (10 Hz)
OBSTACLE_BOUNDS = (0.25, 1.0)      # m/s, m/s^2: declared for an obstacle moved by a person (as a static one in sim)
MOVING_BOUNDS = (0.25, 10.0)       # m/s, m/s^2: for a run with a moving obstacle (as the simulations' moving ones)
VOXEL_M = 0.02                     # m, the obstacle's voxels
VOXEL_RADIUS = VOXEL_M / np.sqrt(2.)   # m, a capsule along a run of voxels that holds them whole
STALE_S, STALE_HOLD_S = 0.3, 1.0   # s: no new obstacle measurement for this long: grown box / hold
REAL_FK_TOLERANCE_M = 0.002        # m: the model's TCP against the robot's O_T_EE at reset
PROGRESS_M = 0.01                  # m: hand travel that counts as progress (the stuck rule)
TABLE_SLAB_M = 0.10                # m: the table as boxes this wide along x (it is tilted: each one's top is its highest point)
TABLE_THICKNESS_M = 0.05


def quaternion(m):
    """(x, y, z, w) of a rotation matrix, exactly as the demonstrations were exported (the teleoperation recorder's
    quaternion: the sign comes from the branch taken)."""
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def camera_voxels(points):
    """A tracked obstacle's voxels (n, 3: centres) from its surface points (base frame): the largest connected group of
    the points' voxels (module docstring), or None."""
    from scipy import ndimage
    idx = np.unique(np.floor(np.asarray(points, float) / VOXEL_M).astype(np.int64), axis=0)
    if not len(idx):
        return None
    lo = idx.min(0)
    grid = np.zeros(idx.max(0) - lo + 1, bool)
    grid[tuple((idx - lo).T)] = True
    labels, _ = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    return (np.argwhere(labels == np.argmax(np.bincount(labels[grid]))) + lo + 0.5) * VOXEL_M


def box_voxels(half):
    """A box's voxels (n, 3: centres relative to its centre) covering it (the test obstacle of hacs real check hermes)."""
    n = np.maximum(np.ceil(2. * np.asarray(half, float) / VOXEL_M - 1e-9), 1).astype(int)
    return np.stack(np.meshgrid(*[(np.arange(k) - (k - 1) / 2.) * VOXEL_M for k in n], indexing='ij'), -1).reshape(-1, 3)


def voxel_segments(voxels):
    """The voxels' runs of neighbours along the axis with the fewest runs, as segments (m, 2, 3) from face to face: their
    capsules of radius VOXEL_RADIUS hold the voxels whole."""
    i = np.round((voxels - voxels.min(0)) / VOXEL_M).astype(np.int64)
    best = None
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        order = np.lexsort((i[:, ax], i[:, o[1]], i[:, o[0]]))
        j = i[order]
        start = np.r_[True, (np.diff(j[:, ax]) != 1) | np.any(np.diff(j[:, o], axis=0) != 0, axis=1)]
        if best is None or start.sum() < best[2].sum():
            best = (ax, order, start)
    ax, order, start = best
    first, last = np.flatnonzero(start), np.r_[np.flatnonzero(start)[1:], len(order)] - 1
    e = np.zeros(3)
    e[ax] = VOXEL_M / 2.
    return np.stack([voxels[order[first]] - e, voxels[order[last]] + e], 1)


class RealEnvironment(Environment):
    """The bridge's part of the real FR3 (module docstring): cameras, obstacle, table, the episode's bookkeeping; the
    arm's commands and state come from the subclass (hacs/real/torque_server.py ServerEnvironment)."""
    decide_async = True     # HACS tests a whole plan in a process of its own while its first actions run
                            # (hacs/core/method.py): time does not stop here while it computes

    def __init__(self, spec):
        self.spec_ = spec
        self.task = spec.task[len('real_'):]
        self.instruction = self.task.replace('_', ' ')
        try:
            self.conn = Client(BRIDGE, authkey=AUTHKEY)
        except OSError as error:
            raise RuntimeError('no robot bridge on %s:%d: start the robot side: hacs real side (%r)' % (*BRIDGE, error))
        self.info = self._call('info')
        self.T_base_cam = np.asarray(self.info['T_base_cam'], float)
        self.tracker = IMMTracker(spec.obstacle_obs_noise, spec.obstacle_acc_max, spec.obstacle_speed_max)
        self._robot_model, self._support = None, None
        self._motion_model_ = None            # the arm-motion model (motion_forecast), built once for the arm model
        self.scene, self.measured, self.done, self.label = None, [], True, {}
        self.workspace = np.array(self.info['workspace'], float).T          # (2, 3): lo, hi
        import json                                                          # the instructions' CLIP embeddings
        from pathlib import Path                                             # (hacs real lang-cache): no CLIP here
        cache = Path(__file__).parent / 'assets' / 'lang_emb_clip_vit_l14.json'
        self.lang_emb = ({t: np.asarray(v, np.float32) for t, v in json.loads(cache.read_text())['embeddings'].items()}
                         if cache.exists() else {})
        self.motion = True                    # False (hacs real eval --preview): every command is a brake (the arm
                                              # holds); the policy, the method and the clock run as usual
        self.cameras = self.info.get('cameras') or dict(static='cam_2', wrist='cam_1')
        self._frames, self._streaming, self._stream_error = None, True, None   # both cameras' newest whole frames and
                                                      # their stamp, kept by a thread
        threading.Thread(target=self._stream, daemon=True).start()    # (an observation never waits for them)
        self.obstacle_source = 0              # counted up by the page when the obstacle is set (camera click or none),
        self._source = 0                      # during an episode too: the last one's measurement and filter dropped
        self.bounds = MOVING_BOUNDS if spec.guard_margin != 'fixed' else OBSTACLE_BOUNDS
        self.t0 = time.time()
        self.recorder = None                  # an episode's recording (hacs/real/record.py; record_start / record_stop)

    def record_start(self, folder):
        """Everything of the episode from now on kept in `folder` (hacs/real/record.py)."""
        from .record import Recorder
        self.recorder = Recorder(self, folder)

    def record_stop(self):
        """The recording closed and written; what it kept (dict), {} without one."""
        r, self.recorder = self.recorder, None
        return r.close() if r is not None else {}

    def _stream(self):
        """Both cameras' newest whole frames, every FRAME_S, on a bridge connection of its own."""
        conn = Client(BRIDGE, authkey=AUTHKEY)
        due = time.time()
        try:
            while self._streaming:
                due = max(due + FRAME_S, time.time() - FRAME_S)            # (a fixed 30 Hz schedule: the cameras' rate)
                conn.send(('frames',))
                status, frames = conn.recv()
                if status == 'ok' and frames is not None:
                    self._frames = frames
                    r = self.recorder
                    if r is not None:
                        r.frame(frames, self.clock)
                time.sleep(max(0., due - time.time()))
        except (EOFError, OSError) as error:
            self._stream_error = error
        finally:
            conn.close()

    def close(self):
        """The camera stream stopped and the bridge connection closed."""
        self._streaming = False
        conn, self.conn = getattr(self, 'conn', None), None
        if conn is not None:
            conn.close()

    def _call(self, *request):
        self.conn.send(request)
        status, value = self.conn.recv()
        if status != 'ok':
            raise RuntimeError('robot bridge: %s' % value)
        return value

    # ------------------------------------------------------------------------------------------------- arm interface
    @property
    def robot_model(self):
        if self._robot_model is None:
            from .arm import RealFranka
            self._robot_model = RealFranka(self.info['T_ee_cam'])
        return self._robot_model

    def joint_state(self):
        s = self._state
        half = 0.5 * float(s['gripper_width'])
        return np.asarray(s['q'], float), np.asarray(s['dq'], float), np.array([half, half])

    def _ee(self):
        """The robot's O_T_EE now (4x4): the TCP of the actions and the policy's robot_obs."""
        return np.asarray(self._state['o_t_ee'], float)

    @property
    def clock(self):
        return time.time() - self.t0

    @property
    def physics_dt(self):
        return self.spec_.physics_dt

    def base_pose(self):
        return np.zeros(3), np.eye(3)

    def support_boxes(self):
        """The table (configs/cell/table_plane.json: its clicked corners) as boxes TABLE_SLAB_M wide along x, each topped
        at the table's highest point within it (the table is tilted a little), TABLE_THICKNESS_M thick."""
        if self._support is None:
            t = self.info['table']
            corners = np.asarray(t['clicked'], float) if t and len(t.get('clicked', [])) >= 3 else None
            if corners is None:
                self._support = []
                return []
            up = np.asarray(self.info['table_up'], float)
            origin = np.asarray(self.info['table_origin'], float)
            lo, hi = corners.min(0), corners.max(0)
            height = lambda x, y: origin[2] - ((x - origin[0]) * up[0] + (y - origin[1]) * up[1]) / up[2]   # noqa: E731
            boxes = []
            for x0 in np.arange(lo[0], hi[0], TABLE_SLAB_M):
                x1 = min(x0 + TABLE_SLAB_M, hi[0])
                top = max(height(x, y) for x in (x0, x1) for y in (lo[1], hi[1]))
                boxes.append((np.array([x0, lo[1], top - TABLE_THICKNESS_M]), np.array([x1, hi[1], top])))
            self._support = boxes
        return self._support

    # --------------------------------------------------------------------------------------------------------- task
    def set_scene(self, plan):
        """plan: [dict(kind='real', ...)]: what the operator set up (logged with the episode; the obstacle is physical)."""
        self.scene = list(plan or [])

    def _fk_check(self):
        """Whether reset compares the arm model's TCP with the robot's O_T_EE."""
        return True

    def reset(self, seed=None):
        """The arm to its home joints (the subclass's _home waits until it is there), then the episode's clock starts."""
        self._home()
        self._read()
        q = self.joint_state()[0]
        error = float(np.linalg.norm(self.robot_model.tcp(q)[:3, 3] - self._ee()[:3, 3]))
        if self._fk_check() and error > REAL_FK_TOLERANCE_M:
            raise RuntimeError('the arm model disagrees with the robot: TCP %.1f mm from O_T_EE (another end effector '
                               'configured on the robot?)' % (1000 * error))
        self.t0 = time.time()
        self._tick = 0.
        self._grip, self._sent = 1., None
        self.periods, self.time = 0, 0.
        self.success = self.ever_success = False
        self.tracker.reset()
        self.measured, self._last, self._seen = [], None, None
        self.period_gap = np.inf
        self.label = {}
        self.episode = dict(obstacle_moving=0, obstacle_at_rest=0, obstacle_events=[], joint_speed_ratio=0., success_period=None,
                            min_clearance_m=None, holds_stale=0, late_commands=0, late_ms_max=0., obstacle_age_ms_max=0.,
                            tracker=self.info.get('tracker'))
        self._measure()
        self.progress = dict(hand=self._ee()[:3, 3].copy(), time=0.)
        self.done = False

    def _measure(self):
        """The obstacle from the bridge's newest points (module docstring)."""
        t = self.clock
        if self._source != self.obstacle_source:                     # another obstacle set on the page: nothing of the
            self._source = self.obstacle_source                      # last one carried over (its capsules, staleness,
            self.tracker.reset()                                     # velocity estimate)
            self.measured, self._last, self._seen = [], None, None
        o = self._call('obstacle')
        if o['points'] is None:                                      # nothing selected: no obstacle
            self.measured, self._last, self._seen = [], None, None
            return
        if o['stamp'] != self._seen and len(o['points']):
            self._seen = o['stamp']
            voxels = camera_voxels(o['points'])
            if self.recorder is not None:
                self.recorder.measurement(t, float(o['stamp']), np.zeros((0, 3)) if voxels is None else voxels,
                                          np.full(3, np.nan) if voxels is None else voxels.mean(0))
            if voxels is not None:
                centre = voxels.mean(0)                              # (at the camera frame's time on this clock)
                self._last = self._obstacle(('box', 0), float(o['stamp']) - self.t0, centre, voxels - centre,
                                            voxel_segments(voxels) - centre)
        if self._last is None:
            self.measured = []
            return
        age = t - self._last['time']
        self.episode['obstacle_age_ms_max'] = max(self.episode['obstacle_age_ms_max'], round(1000 * age, 1))
        if age > STALE_S:                                            # grown by where it could have gone, kept still
            m = self._last
            self.measured = [dict(m, round=m['rate'] * age, vel=np.zeros(3), time=t)]
        else:
            self.measured = [self._last]
        self._gap()

    def _stale(self):
        return self._last is not None and self.clock - self._last['time'] > STALE_HOLD_S

    def _obstacle(self, key, when, pos, voxels, segments):
        """A measurement: voxels and capsule segments relative to pos (its centre), through the obstacle filter."""
        est, vel = self.tracker.update(key, when, pos)
        rate, acc = self.bounds
        return dict(kind='voxels', slot=0, voxels=voxels, segments=segments, radius=VOXEL_RADIUS, round=0., clearance=0.,
                    rate=rate, acc=acc, error=self.spec_.obstacle_pose_error, time=when, pos=pos,
                    pos_est=est, vel=vel)

    def _gap(self):
        """The smallest distance between the arm's spheres and the measured obstacle's capsules (logged)."""
        from hacs.core.detour import Geometry
        m = self.measured[0]
        q, _, fingers = self.joint_state()
        seg = m['segments']
        gap = Geometry(self).gap(q, fingers, (m['pos'] + seg[:, 0], m['pos'] + seg[:, 1],
                                              np.full(len(seg), m['radius'] + m['round'])), 0.)
        self.period_gap = min(self.period_gap, gap)
        e = self.episode
        e['min_clearance_m'] = gap if e['min_clearance_m'] is None else min(e['min_clearance_m'], gap)

    @property
    def native_action_s(self):
        return NATIVE_ACTION_S

    def native_apply(self, action):
        """One command of a policy action (7: TeleMoMa pose part, gripper +1 open / -1 closed, as the policy was trained:
        hacs real dataset): the arm's target = the hand's pose now + action."""
        a = np.clip(np.asarray(action, float), -1., 1.)
        self._grip = float(np.clip((a[6] + 1.) / 2., 0., 1.))   # (1 open / 0 closed, with the hysteresis 0.65 / 0.35
                                                                 # for an averaged gripper: BAKU's deploy)
        self._command(a[:6])

    def native_joint_apply(self, q):
        """One command of a braking stop (HACS's _stop, toward the arm configuration q (7,)): the reference braked by the
        torque server (hacs/real/torque_server.py)."""
        self._command(joint=np.asarray(q, float))

    def native_idle(self):
        """One NATIVE_ACTION_S without a command (a detour runs): the robot's state and the obstacle."""
        self._command(idle=True)

    def native_hold(self):
        """The arm stopped where it is now, at once, not paced: HACS sends it before a detour plan
        (hacs/core/method.py), so that the arm does not go on toward the target it has just found in conflict while
        HERMES plans."""
        self._command(joint=self.joint_state()[0], pace=False)

    def _motion_model(self):
        """The arm-motion model (hacs/real/motion_model.py MotionModel) of this arm and the bridge's settings."""
        if self._motion_model_ is None or self._motion_model_.robot is not self.robot_model:
            from .motion_model import MotionModel
            self._motion_model_ = MotionModel(self.robot_model, dict(self.info, workspace=self.workspace),
                                              tick=NATIVE_ACTION_S)
        return self._motion_model_

    def motion_forecast(self, actions, q=None, dq=None):
        """The joints every NATIVE_ACTION_S under the policy actions (n, 7), from the arm's joints now (or q, dq): the
        arm-motion model run forward (hacs/real/motion_model.py; 20 ms steps: 0.007 rad, 0.5 cm at the elbow p90 against
        18 recorded demonstrations over 1.5 s, ~30 ms for a 1.6 s plan)."""
        from .motion_model import forecast_plan
        if q is None:
            q, dq, _ = self.joint_state()
        return forecast_plan(self._motion_model(), q, dq, actions, self.spec_.dt)

    def native_joint_targets(self, actions):
        return self.motion_forecast(actions)

    def check_process(self, clearance, repeat):
        """A process for HACS's plan test (hacs/real/plan_check.py), started with this arm and its arm-motion model."""
        from .plan_check import Checker
        return Checker(self.info['T_ee_cam'], dict(self.info, workspace=self.workspace), NATIVE_ACTION_S, clearance, repeat)

    def native_targets(self, actions):
        """The flange poses after each action (n, 7) (the same forecast), the gripper commands (close > 0: -action) and
        the flange's pose now."""
        fine = self.motion_forecast(actions)
        per = len(fine) // len(actions)
        out = [self.robot_model.flange(fine[(j + 1) * per - 1]) for j in range(len(actions))]
        return out, -np.clip(np.asarray(actions, float)[:, 6], -1., 1.), self.robot_model.flange(self.joint_state()[0])

    def _advance(self):
        e = self.episode
        e['joint_speed_ratio'] = max(e['joint_speed_ratio'], float(np.max(np.abs(self.joint_state()[1]) / self.spec_.joint_velocity_limits)))
        while self.clock >= (self.periods + 1) * self.spec_.dt:
            self.periods += 1
            self.time = self.periods * self.spec_.dt
            hand = self._ee()[:3, 3]
            if np.linalg.norm(hand - self.progress['hand']) >= PROGRESS_M:
                self.progress.update(hand=hand.copy(), time=self.time)

    def set_label(self, success=None, contact=None):
        """The operator's judgement (hacs/real/commands/episodes.py): success; contact of the arm with the obstacle while
        it moved."""
        if success is not None and success and not self.ever_success:
            self.success = self.ever_success = True
            self.episode['success_period'] = self.periods
        if contact:
            self.episode['obstacle_moving'] = 1
            self.episode['obstacle_events'].append(dict(time_s=round(self.clock, 2), told='operator'))

    def observation(self):
        """'robot_obs' (9: the TCP's position, its quaternion w x y z, the two finger positions = half the opening) and
        'instruction' as the demonstrations' dataset (hacs real dataset); 'frames': both cameras' newest whole frames
        (RGB, by camera name; the stream thread's: no waiting), 'cameras': which is the static one and which the wrist
        one (each policy makes its own inputs from them: hacs/real/dp.py, hacs/real/baku.py); 'lang_emb': the
        instruction's cached CLIP embedding (hacs/real/assets/lang_emb_clip_vit_l14.json; left out for an instruction not
        in it: the policy then computes it); 'obstacle': the box around the measured voxels (position, half-extents,
        rounding; zeros without one)."""
        for _ in range(100):                                         # (only at the start: the stream's first frames)
            if self._frames is not None:
                break
            time.sleep(0.01)
        else:
            raise RuntimeError('no camera frames from the bridge')
        if self._stream_error is not None:
            raise RuntimeError('the camera stream stopped: %r' % self._stream_error)
        age = time.time() - self._frames['stamp']
        if age > FRAME_MAX_AGE_S:
            raise RuntimeError('camera frames %.1f s old (a camera stopped?)' % age)
        T = self._ee()
        x, y, z, w = quaternion(T[:3, :3])
        half = 0.5 * float(self._state['gripper_width'])
        obstacle = np.zeros(7)
        if self.measured:
            m = self.measured[0]
            lo, hi = m['voxels'].min(0) - VOXEL_M / 2, m['voxels'].max(0) + VOXEL_M / 2
            obstacle = np.r_[m['pos'] + (lo + hi) / 2, (hi - lo) / 2, m['round']]
        robot_obs = np.r_[T[:3, 3], w, x, y, z, half, half].astype(np.float32)
        if self.recorder is not None:
            self.recorder.observation(self.clock, self._frames['stamp'], robot_obs, obstacle)
        return dict(frames=self._frames['frames'], cameras=self.cameras, robot_obs=robot_obs,
                    obstacle=obstacle.astype(np.float32), instruction=self.instruction,
                    **({'lang_emb': self.lang_emb[self.instruction]} if self.instruction in self.lang_emb else {}))

    def metrics(self):
        e = self.episode
        return dict(success=self.ever_success, success_period=e['success_period'], time_s=round(self.time, 3),
                    obstacle_moving=e['obstacle_moving'], obstacle_at_rest=e['obstacle_at_rest'],
                    obstacle_events=list(e['obstacle_events']), scene_pairs=[], self_pairs=[], peak_force_n=0.,
                    sustained_force_n=0., joint_speed_ratio=e['joint_speed_ratio'], min_clearance_m=e['min_clearance_m'],
                    holds_stale=e['holds_stale'], late_commands=e['late_commands'], late_ms_max=e['late_ms_max'],
                    obstacle_age_ms_max=e['obstacle_age_ms_max'], tracker=e['tracker'], scene=self.scene,
                    violations=['obstacle_moving'] if e['obstacle_moving'] else [])


def make_environment(spec):
    """The Environment of spec.task: a task on the real FR3 ('real_<task>'), the arm through the torque server
    (spec detour_execution 'symbolic': hacs/real/torque_server.py ServerEnvironment) or the teleoperation software
    ('played': hacs/real/teleop.py TeleopEnvironment; variant), the cameras and the obstacle through the bridge."""
    if not spec.task.startswith('real_'):
        raise ValueError(f'{spec.task}: not a real task (real_<task>)')
    if spec.detour_execution == 'played':
        from .teleop import TeleopEnvironment
        return TeleopEnvironment(spec)
    if spec.detour_execution != 'symbolic':
        raise ValueError(f"detour_execution {spec.detour_execution!r}: 'symbolic' (the torque server) or 'played' "
                         "(the teleoperation software)")
    from .torque_server import ServerEnvironment
    return ServerEnvironment(spec)
