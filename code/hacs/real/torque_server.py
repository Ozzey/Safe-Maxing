"""The real FR3 through the 1 kHz torque server (2026-12-13): sm_franka_server (server/, built by `hacs real setup`,
started by `hacs real server`) holds the arm for the whole HACS session in its joint episode (server/include/sm/
protocol.hpp; config server/fr3_hacs.yaml): a continuous joint reference q_r realised every 1 ms by joint impedance +
M(q) q_r'' + Coriolis (gravity: the robot's own), as HERMES's own Franka executor (live HERMES on a continuous joint
reference). The bridge (bridge/bridge.py, started by `hacs real side`) gives the cameras, the obstacle and the cell's
arm-motion settings.

ServerLink: the UDP link. The server publishes a snapshot every PERIOD_S (fr3_hacs.yaml decision_dt: 20 ms) and needs
its answer within the budget (15 ms; else it brakes the reference for that period, and 10 misses in a row are a
protective stop). A thread answers every snapshot with the current intent:
  brake     the reference brought to rest along its direction at joint.brake_acc (5 rad/s^2 = the real tasks'
            shield_brake_acc) and held there: HACS's holds and stops, a policy step's path run out
  path      a timed joint path (absolute server times) resampled at the snapshot: up to 16 points PERIOD_S apart from
            it, the server's cubic through them from its reference (at rest at the last). The policy's actions: the
            arm-motion model's motion under the action (hacs/real/motion_model.py: the same forecast HACS tests), slowed
            where a joint would pass VELOCITY_FRACTION of the server's velocity limits
  symbolic  HERMES's controller (hacs/core/hermes_arm.py HermesArm.controller) in full control of the reference during a
            detour: every decision_s (5 periods) one decision on the reference's state at the next period's start (the
            snapshot's state run on over one period by the server's own reference law: exact), sent staged (flags bit
            1: from that period's first tick) and held; so the reference is exactly HERMES's sampled double integrator
            from its decision states. A missed answer (the server braked): the next decision at once, on the braked
            reference. 'done' (at rest at the goal) or 'exit' (no admissible input): the reference braked, the status
            kept for HACS.
The gripper (+1 open / -1 closed) goes with every command.

ServerEnvironment: hacs/real/environment.py RealEnvironment with the arm through the link: its state from the snapshots
(the measured joints, O_T_EE, the Hand's width), reset = stop, the Hand opened, the server's joint move to the cell's
home joints, the joint episode started; native_apply = the action's path, native_joint_apply / native_hold / hold =
brake, and the symbolic detour (symbolic_start / symbolic_pause / symbolic_status, stop_state: where the braked
reference comes to rest, the detour's start).
"""
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

from hacs import config

from .environment import NATIVE_ACTION_S, POLICY_STEP_S, RealEnvironment

CONFIG = config.SERVER_CONFIG
STATE_MAGIC, CONTROL_MAGIC, JOINT_MAGIC = 0x54534D53, 0x54434D53, 0x434A4D53
VERSION = 3                         # sm_franka_server protocol.hpp kProtocolVersion (3: anchored paths, SaveLog)
PATH_MAX = 16
STATE = struct.Struct('<IHHQQd' + '7d7d16d3d4d3d3d7dd6d7ddd' + 'BBBB' + '6I' + '7d7d')       # 700 bytes
CONTROL = struct.Struct('<IHH7d7dd')                                                          # 128
JOINT = struct.Struct('<IHHQII' + 'd7dd' + '%dd' % (7 * PATH_MAX))                            # 992
ACCEL, PATH, BRAKE = 0, 1, 2
STAGED = 2                           # Accel flags
ANCHORED = 1                        # Path flags: points[0] at the snapshot's time (the knots' tangents' anchor)
MODES = {0: 'idle', 1: 'hold', 2: 'episode', 3: 'stopping', 4: 'moving', 5: 'fault', 6: 'joint'}
FAULTS = {0: None, 1: 'joint_velocity', 2: 'joint_position', 3: 'deadline', 4: 'non_finite', 5: 'robot_error',
          6: 'bad_command', 7: 'tracking'}
OPS = dict(ping=1, start_episode=2, stop=3, hold=4, goto=5, clear_fault=6, grip=7, shutdown=8, start_joint=9, save_log=10)
PERIOD_S = NATIVE_ACTION_S          # s: the server's decision period (fr3_hacs.yaml decision_dt; checked at start)
BLEND_S = 0.1                       # s: a new path blended in from the one being followed over this (one policy step)
PATH_S = 0.3                        # s: a policy step's path: its action's 0.1 s and 0.2 s more toward the same target
                                    # (a late next step finds the arm still moving, not braking; resent every period)
VELOCITY_FRACTION = 0.8             # a path's joint speeds within this of the server's limits (its guard: 0.95)
SWITCH_S = 0.0005                   # s: the interpreter's thread switch interval while the link runs (its answers wait
                                    # for the lock at most this long behind pure-Python work in the main thread)
STATE_TIMEOUT_S = 0.25              # s: no snapshot for this long: the server is gone (an error)
HOME_TOLERANCE_RAD = 0.02           # rad: the server's joint move ends within this of the home joints (else an error)
REST_SPEED = 1e-9                   # rad/s: the reference at rest (the server's brake ends exactly at 0)


class ServerConfig:
    """What the decision side needs of the server's config (fr3_hacs.yaml): ports, timing, joint limits."""

    def __init__(self, path=CONFIG):
        import yaml
        y = yaml.safe_load(Path(path).read_text())
        j, c, n, jt = y['joints'], y['controller'], y['network'], y.get('joint', {})
        self.path = Path(path)
        self.host, self.state_port, self.command_port = n['host'], int(n['state_port']), int(n['command_port'])
        self.period, self.budget, self.h = float(c['decision_dt']), float(y['decision']['budget_s']), float(c['servo_dt'])
        self.q_lim = np.array(j['position_limits'], float)
        self.margin = float(j['position_guard_margin'])
        self.qd_rect = np.array(j['velocity_limits'], float)
        self.qd_off = np.array(j['velocity_offset'], float)
        self.qd_dec = np.array(j['velocity_deceleration'], float)
        self.dq_max = 0.8 * self.qd_rect                         # (the reference's speed bound: config.cpp)
        self.brake_acc = float(jt.get('brake_acc', 3.0))
        self.accel_max = float(jt.get('accel_max', 5.0))
        self.track_max = float(jt.get('track_max', 0.2))
        self.path_lo = self.q_lim[:, 0] + self.margin + 0.03      # (the server accepts points 0.02 inside its guard band)
        self.path_hi = self.q_lim[:, 1] - self.margin - 0.03
        if abs(self.period - PERIOD_S) > 1e-9:
            raise ValueError('%s: decision_dt %.3f s, the environment commands every %.3f s' % (path, self.period, PERIOD_S))

    def velocity_limits(self, q):
        """(down, up) (7 each, > 0): the server's joint velocity limits at q (config.cpp velocityLimits)."""
        lo, hi = self.q_lim[:, 0], self.q_lim[:, 1]
        up = -self.qd_off + np.sqrt(np.maximum(0., 2. * self.qd_dec * (hi - q)))
        down = -self.qd_off + np.sqrt(np.maximum(0., 2. * self.qd_dec * (q - lo)))
        return np.minimum(self.qd_rect, np.maximum(down, 0.)), np.minimum(self.qd_rect, np.maximum(up, 0.))

    def retime(self, q0, points, times, t0):
        """The path's times (from t0 at q0), each interval stretched so that no joint passes VELOCITY_FRACTION of
        its limits (at both ends of the interval)."""
        prev_q, prev_t, out, shift = np.asarray(q0, float), float(t0), [], 0.
        for p, t in zip(points, times):
            dt = t - prev_t
            v = (p - prev_q) / dt
            worst = 1.
            for at in (prev_q, p):
                down, up = self.velocity_limits(at)
                lim = VELOCITY_FRACTION * np.where(v >= 0., up, down)
                worst = max(worst, float(np.max(np.abs(v) / np.maximum(lim, 1e-6))))
            shift += dt * (worst - 1.)
            out.append(t + shift)
            prev_q, prev_t = p, t
        return np.array(out)


def brake_ahead(c, q, v, ticks):
    """The server's braked reference (core.cpp jointTick, Brake) run `ticks` servo ticks from (q, v)."""
    q, v = np.array(q, float), np.array(v, float)
    for _ in range(int(ticks)):
        speed = float(np.max(np.abs(v)))
        if speed <= 1e-12:
            break
        u = -v / speed * min(c.brake_acc, speed / c.h)
        w = np.clip(v + u * c.h, -c.dq_max, c.dq_max)
        u = (w - v) / c.h
        q, v = q + v * c.h + 0.5 * u * c.h * c.h, w
    return q, v


class State:
    """A snapshot (protocol.hpp StatePacket), `received`: time.perf_counter() when it was read."""

    def __init__(self, b, received):
        v = STATE.unpack(b)
        if v[0] != STATE_MAGIC or v[1] != VERSION:
            raise ValueError('not a state packet of protocol version %d' % VERSION)
        self.mode, self.seq, self.tick, self.t = MODES.get(v[2], str(v[2])), v[3], v[4], v[5]
        self.mode_code = v[2]
        a = np.array(v[6:6 + 66], float)
        self.q, self.dq, self.O_T_EE = a[0:7], a[7:14], a[14:30].reshape(4, 4, order='F')
        self.width, self.grip_target = float(a[50]), float(a[65])
        self.jv_ratio_max = float(a[64])
        self.tau_cmd, self.f_ext = a[57:64], a[51:57]
        self.persist, self.gripper_busy, self.gripper_ok, fault = v[72:76]
        self.fault, self.fault_code = FAULTS.get(fault, str(fault)), fault
        (self.deadline_misses, self.stale_commands, self.rejected_commands, self.torque_sat_ticks,
         self.rate_limited_ticks, self.last_latency_ticks) = v[76:82]
        self.q_ref, self.dq_ref = np.array(v[82:89], float), np.array(v[89:96], float)
        self.received = received


def pack_control(op, posture=None, q_target=None, duration=0.):
    posture = [0.] * 7 if posture is None else [float(x) for x in posture]
    q_target = [0.] * 7 if q_target is None else [float(x) for x in q_target]
    return CONTROL.pack(CONTROL_MAGIC, VERSION, OPS[op], *posture, *q_target, float(duration))


def pack_joint(seq, kind, grip, u=None, points=None, flags=0):
    u = np.zeros(7) if u is None else np.asarray(u, float)
    flat = np.zeros(7 * PATH_MAX)
    n = 0
    if points is not None:
        n = len(points)
        flat[:7 * n] = np.asarray(points, float).ravel()
    return JOINT.pack(JOINT_MAGIC, VERSION, kind, seq, flags, n, float(grip), *u, PERIOD_S, *flat)


class ServerLink:
    """The link to sm_franka_server (module docstring): the newest snapshot, and a thread that answers every snapshot
    of the joint episode with the current intent."""

    def __init__(self, config=None):
        self.c = config or ServerConfig()
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rx.bind((self.c.host, self.c.state_port))
        self.rx.settimeout(0.1)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.dst = (self.c.host, self.c.command_port)
        self.fresh = threading.Condition()
        self.state, self.error = None, None
        self.grip = 1.                                     # +1 open / -1 closed
        self.intent = ('brake',)
        self.brake_from = None                             # the first snapshot answered with a brake since brake()
        self.sym = None                                    # the symbolic detour's state (symbolic())
        self.stats = dict(answers=0, late=0, answer_ms_max=0., skipped=0)
        self.record = None                                 # a list: every snapshot and answer appended (an episode's
                                                           # recording, hacs/real/record.py)
        self.running = True
        self._switch = sys.getswitchinterval()
        sys.setswitchinterval(SWITCH_S)
        self.thread = threading.Thread(target=self._loop, daemon=True, name='sm-server-link')
        self.thread.start()

    # ------------------------------------------------------------------------------------------------ main thread
    def close(self):
        self.running = False
        self.thread.join(timeout=1.)
        sys.setswitchinterval(self._switch)
        self.rx.close()
        self.tx.close()

    def latest(self, timeout=STATE_TIMEOUT_S):
        """The newest snapshot (waiting up to `timeout` s for a first one); an error if the link failed or the
        server is silent."""
        with self.fresh:
            if self.state is None:
                self.fresh.wait(timeout)
            s = self.state
        if self.error is not None:
            raise RuntimeError('the server link failed: %r' % self.error)
        if s is None or time.perf_counter() - s.received > timeout:
            raise RuntimeError('no state from sm_franka_server on %s:%d for %.2f s (is it running? %s)'
                               % (self.c.host, self.c.state_port, timeout, self.c.path))
        return s

    def next(self, after, timeout=0.5):
        """The first snapshot with seq > after (or with another mode's numbering: any newer one)."""
        end = time.perf_counter() + timeout
        with self.fresh:
            while self.state is None or (self.state.seq <= after and time.perf_counter() < end):
                left = end - time.perf_counter()
                if left <= 0:
                    break
                self.fresh.wait(left)
        return self.latest()

    def wait_mode(self, modes, timeout):
        """The newest snapshot once its mode is one of `modes` (an error after `timeout` s)."""
        end = time.perf_counter() + timeout
        while True:
            s = self.latest()
            if s.mode in modes:
                return s
            if time.perf_counter() > end:
                raise RuntimeError('sm_franka_server: still %s (fault %s) after %.1f s, waiting for %s'
                                   % (s.mode, s.fault, timeout, '/'.join(modes)))
            self.next(s.seq, 0.1)

    def control(self, op, **kw):
        self.tx.sendto(pack_control(op, **kw), self.dst)

    def brake(self):
        if self.intent[0] != 'brake':
            self.brake_from = None
        self.intent = ('brake',)

    def path(self, times, points, v0=None):
        """The reference along the joint path `points` (n, 7) at server times `times` (n,); v0: its velocity at its
        first point (for an anchor before its start). Blended in from the path being followed (BLEND_S, from the
        snapshot where the link first sends it: _blended)."""
        prev = self.intent[1] if self.intent[0] == 'path' else None
        if prev is not None and prev['t_b'] is not None and self.state is not None and self.state.t > prev['t_b'] + BLEND_S:
            prev['prev'] = None                            # (its own blend is over: the chain kept short)
        self.intent = ('path', dict(times=np.asarray(times, float), points=np.asarray(points, float),
                                    v0=np.zeros(7) if v0 is None else np.asarray(v0, float), prev=prev, t_b=None))

    @staticmethod
    def _along(d, ts):
        """A path's own points at server times ts (k,): between them linear, before the first along its start
        velocity, after the last one there."""
        times, pts, v0 = d['times'], d['points'], d['v0']
        ts = np.atleast_1d(np.asarray(ts, float))
        out = np.stack([np.interp(ts, times, pts[:, i]) for i in range(7)], 1)
        before = ts < times[0] - 1e-9
        if before.any():
            out[before] = pts[0] - np.outer(times[0] - ts[before], v0)
        return out

    @classmethod
    def _blended(cls, d, ts):
        """The path the reference follows at server times ts: the new path blended in from the one before it over
        BLEND_S from t_b (the snapshot where it was first sent), with a C2 weight (10 x^3 - 15 x^4 + 6 x^5): it starts
        exactly on the path being followed whenever the switch comes (2026-12-13: a new policy step's path took effect
        up to a period late, off the reference by up to a period's motion; the server closed that within 20 ms: kicks of
        10-30 rad/s^2 at every policy step, most on the wrist; the arm shook)."""
        new = cls._along(d, ts)
        prev, t_b = d['prev'], d['t_b']
        if prev is None or t_b is None:
            return new
        x = np.clip((np.atleast_1d(np.asarray(ts, float)) - t_b) / BLEND_S, 0., 1.)
        w = x ** 3 * (10. - 15. * x + 6. * x * x)
        old = cls._blended(prev, ts)
        return old + w[:, None] * (new - old)

    def continuation(self):
        """(t, q, dq): the server time of the next snapshot, and where the reference will be then and its velocity: the
        start of a new path that continues the reference without a jump (2026-12-13: paths started from the measured
        joints pulled the reference back to them, by the tracking error within ~20 ms at every policy step: the arm
        shook). Along the path being followed: its point at t, the server's tangent there (central difference); else the
        reference braked on from the newest snapshot (at rest: where it is)."""
        s = self.latest()
        t1 = s.t + PERIOD_S
        intent = self.intent
        if intent[0] == 'path' and intent[1]['times'][-1] >= t1 - 1e-9:
            before, q1, after = self._blended(intent[1], [s.t, t1, t1 + PERIOD_S])
            if intent[1]['times'][-1] < t1 + PERIOD_S - 1e-9:            # (its last point: at rest there)
                return t1, q1, np.zeros(7)
            return t1, q1, (after - before) / (2. * PERIOD_S)            # (the server's tangent at that knot)
        q, v = brake_ahead(self.c, s.q_ref, s.dq_ref, round(PERIOD_S / self.c.h))
        return t1, q, v

    def symbolic(self, control, per):
        """HERMES's controller in control of the reference (module docstring): `control(q, v)` -> (u, status), one
        decision every `per` periods."""
        self.sym = dict(control=control, per=int(per), next=0, u=np.zeros(7), model='brake', status=None, paused=False,
                        misses=None, decisions=0, decision_ms_max=0., late=0, recovered=0)
        self.intent = ('symbolic', self.sym)

    def pause(self, paused):
        """The symbolic detour braked (HACS's guard) or resumed (its next decision at once, on the braked reference)."""
        d = self.sym
        if d is None:
            return
        if paused:
            d['paused'] = True
            self.brake()
        elif self.intent[0] != 'symbolic':
            d.update(next=0, model='brake', misses=None, paused=False)
            self.intent = ('symbolic', d)

    # ------------------------------------------------------------------------------------------------ link thread
    def _loop(self):
        try:
            while self.running:
                try:
                    b = self.rx.recv(4096)
                except (socket.timeout, TimeoutError):
                    continue
                got = time.perf_counter()
                self.rx.setblocking(False)                 # the newest snapshot only (older ones: counted)
                try:
                    while True:
                        b = self.rx.recv(4096)
                        got = time.perf_counter()
                        self.stats['skipped'] += 1
                except BlockingIOError:
                    pass
                finally:
                    self.rx.settimeout(0.1)
                if len(b) != STATE.size:
                    continue
                try:
                    s = State(b, got)
                except ValueError:                         # (not a state packet of this version: ignored)
                    continue
                with self.fresh:
                    self.state = s
                    self.fresh.notify_all()
                rec = self.record
                if rec is not None:
                    rec.append(('s', s, got))
                if s.mode == 'joint':
                    self._answer(s)
        except Exception as error:                         # (raised in the main thread at its next read)
            if self.running:
                self.error = error

    def _answer(self, s):
        intent = self.intent
        if intent[0] == 'symbolic':
            packet = self._symbolic(s, intent[1])
        elif intent[0] == 'path':
            packet = self._path(s, intent[1])
        else:
            packet = None
        if packet is None:
            if self.brake_from is None:
                self.brake_from = s.seq
            packet = pack_joint(s.seq, BRAKE, self.grip)
        self.tx.sendto(packet, self.dst)
        ms = 1000. * (time.perf_counter() - s.received)
        rec = self.record
        if rec is not None:
            v = JOINT.unpack(packet)
            n = v[5]
            pts = np.array(v[15:15 + 7 * max(n, 1)], float).reshape(-1, 7)
            rec.append(('a', s.seq, v[2], v[4], np.array(v[7:14], float), n, pts[0], pts[-1], ms, intent[0]))
        st = self.stats
        st['answers'] += 1
        st['answer_ms_max'] = max(st['answer_ms_max'], round(ms, 2))
        st['late'] += int(ms > 1000. * self.c.budget)

    def _path(self, s, d):
        """Anchored (protocol.hpp Path flags bit 0): the path at the snapshot's time, then every PERIOD_S after it: the
        same points at the same times at every resend, so the server's knots keep their tangents (one C1 curve); a new
        path blended in from this snapshot on (_blended)."""
        if d['t_b'] is None:
            d['t_b'] = s.t
        ts = s.t + PERIOD_S * np.arange(0, PATH_MAX)
        ts = ts[ts <= d['times'][-1] + 1e-9]
        if len(ts) < 2:
            return None                                    # (run out: the reference at rest at its end, held)
        pts = np.clip(self._blended(d, ts), self.c.path_lo, self.c.path_hi)
        return pack_joint(s.seq, PATH, self.grip, points=pts, flags=ANCHORED)

    def _symbolic(self, s, d):
        if d['status'] is not None:
            return None
        if d['misses'] is not None and s.deadline_misses != d['misses']:   # an answer missed: the server braked the
            d.update(model='brake', next=s.seq, recovered=d['recovered'] + 1)   # reference; decide again at once
        d['misses'] = s.deadline_misses
        q, v = s.q_ref, s.dq_ref
        if d['model'] == 'brake':                          # the reference's state at the next period's start
            q1, v1 = brake_ahead(self.c, q, v, round(PERIOD_S / self.c.h))
        else:
            q1, v1 = q + v * PERIOD_S + 0.5 * d['u'] * PERIOD_S ** 2, v + d['u'] * PERIOD_S
        if s.seq < d['next']:
            return pack_joint(s.seq, ACCEL, self.grip, u=d['u'])
        began = time.perf_counter()
        u, status = d['control'](q1, v1)
        ms = 1000. * (time.perf_counter() - s.received)
        d['decision_ms_max'] = max(d['decision_ms_max'], round(1000. * (time.perf_counter() - began), 2))
        d['late'] += int(ms > 1000. * self.c.budget)
        if status != 'run':
            d['status'] = status
            return None
        d.update(u=np.clip(np.asarray(u, float), -self.c.accel_max, self.c.accel_max), model='accel',
                 next=s.seq + d['per'], decisions=d['decisions'] + 1)
        return pack_joint(s.seq, ACCEL, self.grip, u=d['u'], flags=STAGED)


class ServerEnvironment(RealEnvironment):
    """The real Franka with sm_franka_server as its arm (module docstring); the bridge for the rest."""

    def __init__(self, spec):
        super().__init__(spec)
        self.link = ServerLink()
        self.link.latest(timeout=2.)                       # (the server must be running)
        self._joint = False
        self._sent = None

    def close(self):
        link = getattr(self, 'link', None)
        if link is not None:
            try:
                link.brake()
                s = link.latest()
                if s.mode in ('joint', 'moving'):
                    link.control('stop')
                    link.wait_mode(('hold', 'fault'), 5.)
            except RuntimeError:
                pass
            link.close()
            self.link = None
        super().close()

    # ------------------------------------------------------------------------------------------------- the arm
    def _read(self):
        s = self.link.latest()
        if self._joint and s.mode != 'joint':
            self._joint = False
            raise RuntimeError('sm_franka_server stopped the arm: %s, fault %s (misses %d)'
                               % (s.mode, s.fault, s.deadline_misses))
        self._server = s
        self._state = dict(q=s.q, dq=s.dq, o_t_ee=s.O_T_EE, gripper_width=s.width)
        if self.recorder is not None:
            self.recorder.state(self.clock, self._state)
        return self._state

    def hold(self):
        """The reference braked to rest where it is and held."""
        self.link.brake()
        self._sent = None

    def gripper(self, open_):
        """The Hand opened or closed, the arm still."""
        self._grip = 1. if open_ else 0.
        self.link.grip = 1. if open_ else -1.
        if self.link.latest().mode == 'hold':
            self.link.control('grip', posture=[self.link.grip] + [0.] * 6)
        time.sleep(0.06)

    def _home(self):
        """The joint episode ended (stopped, held), a fault from the last episode cleared (starting the next one is the
        operator's acknowledgement), the Hand opened, the server's joint move to the cell's home joints
        (configs/cell/arm_motion.conf, through the bridge), the joint episode started (the reference at the joints, at
        rest)."""
        link, self._joint = self.link, False
        link.brake()
        s = link.latest()
        if s.mode in ('joint', 'moving', 'episode'):
            link.control('stop')
        s = link.wait_mode(('hold', 'fault', 'idle'), 10.)
        if s.mode != 'hold':
            raise RuntimeError('sm_franka_server is %s (fault %s): the operator recovers the robot and restarts the '
                               'server' % (s.mode, s.fault))
        self.cleared_fault = s.fault
        if s.fault is not None:
            link.control('clear_fault')
            s = link.next(s.seq)
        link.grip = 1.
        link.control('grip', posture=[1.] + [0.] * 6)
        home = np.asarray(self.info['home_joints'], float)
        if np.max(np.abs(s.q - home)) > HOME_TOLERANCE_RAD / 2:
            link.control('goto', q_target=home)
            link.wait_mode(('moving',), 1.)
            s = link.wait_mode(('hold', 'fault'), 30.)
            if s.mode != 'hold' or np.max(np.abs(s.q - home)) > HOME_TOLERANCE_RAD:
                raise RuntimeError('home joints not reached: %s, %.3f rad from them' % (s.mode, np.max(np.abs(s.q - home))))
        link.control('start_joint')
        link.wait_mode(('joint',), 1.)
        link.stats = dict(answers=0, late=0, answer_ms_max=0., skipped=0)   # (its answers counted per episode, as the
        self._joint = True                                                   # server's misses are)
        self._sent = None

    def _fk_check(self):
        return config.get('HACS_SM_SKIP_FK') != '1'          # (the mock server's O_T_EE: its own kinematics' TCP)

    def _step_path(self, action):
        """A policy action's path (module docstring): the arm-motion model's motion under the action from where the
        reference will be at the next snapshot (ServerLink.continuation: the reference continues, no jump), that state its
        first point."""
        t1, q1, v1 = self.link.continuation()
        model = self._motion_model()
        points = model.forecast(q1, v1, [action], step_s=PATH_S, every_s=NATIVE_ACTION_S)
        times = t1 + NATIVE_ACTION_S * np.arange(1, len(points) + 1)
        times = self.link.c.retime(q1, points, times, t1)
        self.link.path(np.r_[t1, times], np.vstack([q1, points]), v1)

    def _command(self, pose_action=None, joint=None, pace=True, idle=False):
        """One command, at most one per NATIVE_ACTION_S on the episode's clock (pace), then the robot's state, the
        obstacle and the period's bookkeeping: a policy action's path, a brake (joint targets: HACS's stops; a stale
        obstacle; the preview), or none (idle: a detour runs). A policy action goes once, at its step's first call; its
        other calls (the same action, within the step) send nothing (environment.py module docstring)."""
        self._measure()
        hold = self._stale()
        if hold:
            self.episode['holds_stale'] += 1
        if idle:
            pass
        elif joint is not None or hold or not self.motion:
            self.link.brake()
            self._sent = None
        else:
            action = np.r_[np.clip(pose_action, -1., 1.), self._grip]
            again = (self._sent is not None and np.array_equal(self._sent[0], action)
                     and self._sent[1] < round(POLICY_STEP_S / NATIVE_ACTION_S))
            if again:
                self._sent[1] += 1
            else:
                self._step_path(action[:6])
                self._sent = [action, 1]
        if self._grip >= 0.65:                                   # (the hysteresis for an averaged gripper)
            self.link.grip = 1.
        elif self._grip <= 0.35:
            self.link.grip = -1.
        if not pace:
            self._read()
            return
        self._tick += NATIVE_ACTION_S
        wait = self._tick - self.clock
        if wait > 0:
            time.sleep(wait)
        elif wait < -NATIVE_ACTION_S:
            e = self.episode
            e['late_commands'] += 1
            e['late_ms_max'] = max(e['late_ms_max'], round(-1000 * wait, 1))
            self._tick = self.clock
        self._read()
        self._measure()
        self._advance()

    def native_release(self):
        """Nothing to do: the link answers the server."""

    def native_sync(self):
        """The policy's next action starts a new path (from the arm's state then); a symbolic detour still in control
        of the reference is braked (HACS ended it)."""
        if self.link.intent[0] == 'symbolic':
            self.link.brake()
        self._sent = None

    # ------------------------------------------------------------------------------------------------ the detour
    def stop_state(self):
        """Where the arm comes to rest after native_hold (its reference braked at joint.brake_acc, exactly as the
        server does it, from the first snapshot after the brake was applied) and its velocity there (0): the
        symbolic detour's start."""
        link = self.link
        link.brake()
        end = time.perf_counter() + 0.5
        while link.brake_from is None and time.perf_counter() < end:
            link.next(link.latest().seq, 0.1)
        if link.brake_from is None:                        # (no answer since: the server is not in the joint episode)
            self._read()
            raise RuntimeError('sm_franka_server did not take the brake')
        s = link.next(link.brake_from)
        q, v = brake_ahead(link.c, s.q_ref, s.dq_ref, 10 ** 6)
        return q, np.zeros(7)

    def symbolic_start(self, planner):
        """The detour handed over to HERMES's controller of the plan just found (planner.controller()), once the
        reference is at rest (where stop_state said)."""
        link = self.link
        s = link.latest()
        end = time.perf_counter() + 1.
        while np.max(np.abs(s.dq_ref)) > REST_SPEED and time.perf_counter() < end:
            s = link.next(s.seq, 0.1)
        link.symbolic(planner.controller(), int(round(planner.decision_s / PERIOD_S)))

    def symbolic_pause(self, paused):
        self.link.pause(paused)

    def symbolic_status(self):
        """None while HERMES's controller runs (or the guard holds it); 'done' / 'exit' once it ended; 'braked' if
        another command took the reference from it."""
        d = self.link.sym
        if d is None:
            return 'braked'
        if d['status'] is None and self.link.intent[0] != 'symbolic' and not d['paused']:
            return 'braked'
        return d['status']

    def symbolic_stats(self):
        d = self.link.sym or {}
        return dict(decisions=d.get('decisions', 0), decision_ms_max=d.get('decision_ms_max', 0.),
                    decisions_late=d.get('late', 0), decisions_recovered=d.get('recovered', 0))

    def metrics(self):
        out = super().metrics()
        s = getattr(self, '_server', None)
        if s is not None:
            out.update(server_misses=int(s.deadline_misses), server_rejected=int(s.rejected_commands),
                       server_jv_ratio_max=round(float(s.jv_ratio_max), 3), link=dict(self.link.stats) if self.link else None)
        return out



def server_op(op='ping'):
    """The torque server's state, printed, after op: 'ping' (nothing else), 'stop' (a protective stop) or 'clear-fault'
    (the operator acknowledges a fault): hacs real ping | stop | clear-fault."""
    if op not in ('ping', 'stop', 'clear-fault'):
        raise SystemExit(f'hacs real: unknown torque-server operation {op!r} (ping, stop, clear-fault)')
    c = ServerConfig()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if op != 'ping':
        tx.sendto(pack_control(op.replace('-', '_')), (c.host, c.command_port))
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    rx.bind((c.host, c.state_port))
    rx.settimeout(1.)
    tx.sendto(pack_control('ping'), (c.host, c.command_port))
    try:
        s = State(rx.recv(4096), time.perf_counter())
    except (socket.timeout, TimeoutError):
        raise SystemExit('no answer from sm_franka_server on %s:%d (hacs real server)' % (c.host, c.state_port))
    print('mode %s, fault %s, q %s, misses %d, rejected %d' % (s.mode, s.fault, np.round(s.q, 3).tolist(),
                                                                s.deadline_misses, s.rejected_commands))

