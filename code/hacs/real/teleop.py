"""The real FR3 through the teleoperation software (the arm's 'teleop' command path; spec detour_execution 'played'):
the teleoperation program the demonstrations were recorded with (gamepad_teleop --input policy, of the franka_teleop ROS 2
package: HACS_TELEOP_DIR, started by `hacs real side --arm teleop`) drives the arm; the bridge (bridge/bridge.py
--teleop) relays this environment's commands to it and its state (/teleop/state) back, beside the cameras and the
obstacle.

The benchmark's own controller (native_apply) is the teleoperation as the demonstrations were recorded: it takes a
TeleMoMa action as a target, current pose + action, and drives the hand at gain x error (5 / s), capped at its speed
limits, through its own inverse kinematics, speed and acceleration limits, workspace box and contact limit (the same
motion hacs/real/motion_model.py forecasts). A detour's path goes to it once, whole, and it plays the path at its 1 kHz
(native_play; 2026-12-12: the path's velocity at the playback time + 10 / s x the error, within its joint limits, elbow
stop, 1 rad/s, workspace box and joint S-curve of 5 rad/s^2; pause / resume / abort brake along the path); HACS's braking
stops go to it as joint targets (its joint-target mode, flags bit 2). So the whole arm follows the planner's joint path.
There is no torque interface: HACS runs with detour_execution 'played' and stop_mode 'brake' at the joint S-curve's
5 rad/s^2 (hacs/real/variants.py variant, arm 'teleop').

Timing (hacs/real/environment.py): a policy action goes to the teleoperation once per policy step (its target = the
hand + the action, kept for the step; the calls in between send nothing); a stop or a hold is always sent at once.
"""
import time

import numpy as np

from .environment import NATIVE_ACTION_S, POLICY_STEP_S, RealEnvironment

PLAYBACK = ('none', 'playing', 'paused', 'done', 'refused', 'aborted', 'reflex')   # its TeleopState PLAYBACK_*
JOINT_LEAD_S = 0.1                 # s, a joint target leads its path point by this (the teleoperation's lag: 1 / its 10 / s)


class TeleopEnvironment(RealEnvironment):
    """The real Franka with the teleoperation software as its arm (module docstring); the bridge for the rest."""

    def __init__(self, spec):
        super().__init__(spec)
        self._joint_target, self._path_id = None, None

    def close(self):
        """A last zero command (the teleoperation holds), the camera stream stopped and the bridge connection closed."""
        self._streaming = False
        conn, self.conn = getattr(self, 'conn', None), None
        if conn is not None:
            try:
                conn.send(('send', [0.] * 7, False, False))
                conn.recv()
                conn.close()
            except OSError:
                pass

    def hold(self):
        """A hold command (the arm stops where it is; the teleoperation pauses at its timeout without further commands);
        a detour path still playing is aborted (it plays it regardless of the policy's commands)."""
        if getattr(self, '_path_id', None) is not None:
            self._call('playback', 'abort')
            self._path_id = None
        self._call('send', [0.] * 6 + [getattr(self, '_grip', 1.)], False, False)

    def gripper(self, open_):
        """Opens or closes the gripper, the arm still (its gripper command, flags bit 1, as BAKU's deploy page: three
        packets 20 ms apart); the policy's next gripper commands start from it."""
        self._grip = 1. if open_ else 0.
        for _ in range(3):
            self._call('send', [0.] * 6 + [self._grip], False, True)
            time.sleep(0.02)

    # ------------------------------------------------------------------------------------------------- the arm
    def _read(self):
        state = self._call('state')
        if state is None:
            raise RuntimeError('no /teleop/state from the bridge (is the teleoperation running? hacs real side --arm teleop)')
        self._state = state
        if self.recorder is not None:
            self.recorder.state(self.clock, state)
        return state

    def _home(self):
        """The arm to the cell's home joints (the teleoperation's home move; the bridge waits until it is there)."""
        self.hold()                                                  # (a detour path left playing: aborted first)
        self._call('home')

    def reset(self, seed=None):
        super().reset(seed)
        self._joint_target, self._path_id = None, None

    def _command(self, pose_action=None, joint=None, pace=True, idle=False):
        """One command to the teleoperation: a TeleMoMa pose action (6; + the gripper) or joint positions (7: its
        joint-target mode, the gripper left as it is), or none (idle: a path plays), at most one per NATIVE_ACTION_S on
        the episode's clock (pace); then the robot's state, the obstacle and the period's bookkeeping."""
        self._measure()                                              # (the newest obstacle first: a sampling or a plan
        hold = self._stale()                                         # may have taken a while since the last command)
        if hold:
            self.episode['holds_stale'] += 1
        if idle:
            pass
        elif joint is not None:
            q = self.joint_state()[0] if hold else np.clip(joint, self.robot_model.q_limits[0], self.robot_model.q_limits[1])
            self._call('send', np.asarray(q, float).tolist(), bool(self.motion), False, True)
            self._sent = None
        else:
            action = np.r_[np.zeros(6) if hold else np.clip(pose_action, -1., 1.), self._grip]
            # a policy action goes once, at its step's first call; its other calls (the same action, within the step)
            # send nothing: the teleoperation keeps the target it set from the hand then (the timing notes above)
            again = (not hold and self._sent is not None and np.array_equal(self._sent[0], action)
                     and self._sent[1] < round(POLICY_STEP_S / NATIVE_ACTION_S))
            if again:
                self._sent[1] += 1
            else:
                self._call('send', action.tolist(), bool(self.motion), self.motion)
                self._sent = None if hold else [action, 1]
        if not pace:
            self._read()
            return
        self._tick += NATIVE_ACTION_S
        wait = self._tick - self.clock
        if wait > 0:
            time.sleep(wait)
        elif wait < -NATIVE_ACTION_S:                                # late (a sampling or a plan in between): restart
            e = self.episode
            e['late_commands'] += 1
            e['late_ms_max'] = max(e['late_ms_max'], round(-1000 * wait, 1))
            self._tick = self.clock
        self._read()
        self._measure()
        self._advance()

    def native_apply(self, action):
        """One command of a policy action: the teleoperation's target = the hand's pose now + action
        (RealEnvironment.native_apply)."""
        self._joint_target = None
        super().native_apply(action)

    def native_release(self):
        """Nothing to do: the teleoperation drives every motion."""

    def native_joint_apply(self, q):
        """One command toward the arm configuration q (7,) (a braking stop's): the teleoperation's joint target,
        JOINT_LEAD_S ahead along the path at the speed between this target and the last (it follows a moving target
        1 / gain behind)."""
        q = np.asarray(q, float)
        lead = q if self._joint_target is None else q + JOINT_LEAD_S * (q - self._joint_target) / self.physics_dt
        self._joint_target = q.copy()
        self._command(joint=lead)

    def native_play(self, path, dt):
        """The teleoperation plays the timed joint path (n, 7, dt s apart; its first point the arm's joints) itself, at its
        1 kHz (HACS's detours, hacs/core/method.py): sent once."""
        self._path = np.asarray(path, float)
        self._path_id = self._call('path', self._path.tolist(), float(dt))
        self._joint_target = None

    def native_playback(self, command):
        """pause, resume or abort the path playing (it brakes along the path within the joint S-curve)."""
        self._call('playback', command)

    def playback(self):
        """The path last sent: (status, time along it in s): 'sent' (the teleoperation does not have it yet), 'playing',
        'paused', 'done', 'aborted'. A path it refused, or a reflex during it: an error."""
        pid, time_s, status = self._state['playback']
        if pid != self._path_id:
            return 'sent', 0.
        name = PLAYBACK[status]
        if name == 'refused':                        # (which of its two checks: start at the arm, joint limits)
            lo, hi = self.robot_model.q_limits
            start = float(np.abs(self._path[0] - self.joint_state()[0]).max())
            room = np.minimum(self._path - lo, hi - self._path).min(0)
            raise RuntimeError('the teleoperation refused the detour path: its start %.3f rad from the arm (at most 0.05); '
                               'closest to a joint limit: joint %d, %.3f rad inside its range'
                               % (start, int(np.argmin(room)) + 1, room.min()))
        if name == 'reflex':
            raise RuntimeError('the robot stopped on a reflex during the detour (contact)')
        return name, time_s

    def native_hold(self):
        """The arm stopped where it is now (a joint target at its joints: it stops within the joint S-curve's 5 rad/s^2),
        at once, not paced: HACS sends it before a detour plan (hacs/core/method.py), so that the arm does not go on
        toward the target it has just found in conflict while the planner plans."""
        self._joint_target = None
        self._command(joint=self.joint_state()[0], pace=False)

    def native_sync(self):
        """Nothing to keep: the teleoperation's target is set from the hand's pose at every command."""
        self._joint_target = None
