"""The robot cell's arm-motion model: the motion of the teleoperation software the demonstrations were recorded with
(its policy input mode and differential inverse kinematics), run forward in Python: where the arm goes under a sequence
of policy actions. It turns each policy action into the joint path the torque server follows
(hacs/real/torque_server.py ServerEnvironment._step_path) and is HACS's forecast of the arm (hacs/real/environment.py
motion_forecast, native_targets): one model of the arm, the one that moves it.

Per policy action (100 ms, sent once at its start): the target = the TCP's pose then + the action (position, scipy 'xyz'
Euler rotation on the left), the position kept in its workspace box. Per tick (DT: 1 ms):
  twist      gain x (target - TCP) (position error clipped to +-1 m), gain x the rotation error's rotation vector, each
             capped at the teleop's speeds (PolicyTeleopInput::command_twist)
  shaper     the twist's change per group (linear, angular) within the teleop's acceleration and jerk (TwistShaper,
             S-curve)
  bounds     every joint within +-1 rad/s (kMaximumJointSpeedRad_s) and, toward a position limit, the speed it can still
             stop from at 5 rad/s^2 within the limit minus 0.05 rad (libfranka's position-dependent limits, as the teleop
             evaluates them 0.05 rad closer)
  IK         diff_ik::solve: damped least squares on the TCP's Jacobian (damping from manipulability), the posture pull
             toward the ready pose and the limit push in the null space, weighted by the twist's activity (full at 10 %
             of the speed caps), joints that overshoot their bound frozen at it (up to 7 rounds), then the whole motion
             scaled into the bounds (allow_detour: no strict mode)
Left out: the workspace fence on the joint motion, the contact back-off, the joint velocity shaper (5 rad/s^2).
"""
import numpy as np
from scipy.spatial.transform import Rotation

DT = 0.001                              # s, the teleop's control tick
POSTURE = np.array([0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398])     # its IK's posture (the Franka ready pose)
POSTURE_GAIN, LIMIT_ZONE, LIMIT_GAIN, MAX_NULLSPACE_SPEED = 0.4, 0.3, 0.8, 0.3
MIN_DAMPING, MAX_DAMPING, MANIPULABILITY_THRESHOLD = 1e-3, 0.05, 0.01
Q_LOWER = np.array([-2.7501, -1.7918, -2.9065, -3.0481, -2.8101, 0.54092, -3.0196])   # its joint range (kJointLowerRad)
Q_UPPER = np.array([2.7501, 1.7918, 2.9065, -0.1458, 2.8101, 4.5205, 3.0196])
LIMIT_MARGIN, MAX_JOINT_SPEED, STOP_ACC, FULL_ACTIVITY = 0.05, 1.0, 5.0, 0.1


def rotvec(R):
    return Rotation.from_matrix(R).as_rotvec()


class MotionModel:
    """robot: hacs/real/arm.py RealFranka; info: the bridge's 'info' (the gains, speed caps and workspace of the cell's
    arm_motion.conf) and its acceleration and jerk limits (defaults: those of arm_motion.conf)."""

    def __init__(self, robot, info, tick=DT):
        self.robot, self.tick = robot, float(tick)
        self.gain = np.array([info['position_gain'], info['rotation_gain']], float)
        self.speed = np.array([info['max_linear_speed'], info['max_angular_speed']], float)
        self.acc = np.array([info.get('max_linear_acceleration', 1.0), info.get('max_angular_acceleration', 2.5)], float)
        self.jerk = np.array([info.get('max_linear_jerk', 10.0), info.get('max_angular_jerk', 25.0)], float)
        self.workspace = np.asarray(info['workspace'], float).reshape(2, 3) if info.get('workspace') is not None else None
        self.elbow_lower = float(info.get('elbow_lower_limit', Q_LOWER[3] + LIMIT_MARGIN))

    def tcp(self, q):
        """The TCP's pose (p, R) and its Jacobian (6, 7, base frame) at q: one kinematics pass."""
        from .arm import HAND, TCP_OFFSET
        r = self.robot
        frames = r._frames(np.r_[q, 0., 0.])
        T = frames[HAND]
        p, R = T[:3, 3] + TCP_OFFSET * T[:3, 2], T[:3, :3]
        J = np.zeros((6, 7))
        for name, (_, _, axis, kind, index) in r.joints.items():
            if kind == 'revolute':
                z = frames[name][:3, :3] @ axis
                J[:3, index], J[3:, index] = np.cross(z, p - frames[name][:3, 3]), z
        return p, R, J

    def target(self, p, R, action):
        """The teleop's target for an action sent with the TCP at (p, R)."""
        tp = p + np.asarray(action[:3], float)
        if self.workspace is not None:
            tp = np.clip(tp, self.workspace[0], self.workspace[1])
        return tp, Rotation.from_euler('xyz', action[3:6]).as_matrix() @ R

    def _bounds(self, q):
        """Per-joint velocity bounds (lower, upper): the speed cap, and the stoppable speed toward a limit."""
        lo = Q_LOWER + LIMIT_MARGIN
        lo[3] = max(lo[3], self.elbow_lower)
        room_up, room_lo = np.maximum(Q_UPPER - LIMIT_MARGIN - q, 0.), np.maximum(q - lo, 0.)
        return -np.minimum(MAX_JOINT_SPEED, np.sqrt(2. * STOP_ACC * room_lo)), np.minimum(MAX_JOINT_SPEED, np.sqrt(2. * STOP_ACC * room_up))

    @staticmethod
    def _damping(w):
        lam = MIN_DAMPING if w >= MANIPULABILITY_THRESHOLD else max(MIN_DAMPING, MAX_DAMPING * (1. - w / MANIPULABILITY_THRESHOLD))
        return lam * lam

    def ik(self, J, twist, q, weight):
        """diff_ik::solve (module docstring)."""
        lower, upper = self._bounds(q)
        z = POSTURE_GAIN * (POSTURE - q)
        up, low = Q_UPPER - q, q - Q_LOWER
        z -= np.where(up < LIMIT_ZONE, LIMIT_GAIN * ((LIMIT_ZONE - np.maximum(0., up)) / LIMIT_ZONE) ** 2, 0.)
        z += np.where(low < LIMIT_ZONE, LIMIT_GAIN * ((LIMIT_ZONE - np.maximum(0., low)) / LIMIT_ZONE) ** 2, 0.)
        z = weight * np.clip(z, -MAX_NULLSPACE_SPEED, MAX_NULLSPACE_SPEED)
        full = np.sqrt(max(0., np.linalg.det(J @ J.T)))
        active, frozen, dq = np.ones(7, bool), np.zeros(7), np.zeros(7)
        lam2 = self._damping(full)
        for it in range(7):
            Ja = J[:, active]
            if it:
                lam2 = self._damping(np.sqrt(max(0., np.linalg.det(Ja @ Ja.T))))
            A = Ja @ Ja.T + lam2 * np.eye(6)
            dq = frozen.copy()
            dq[active] += Ja.T @ np.linalg.solve(A, twist - J @ frozen)
            u = np.where(active, z, 0.)
            dq[active] += u[active] - Ja.T @ np.linalg.solve(A, J @ u)
            excess = np.where(active, np.maximum(dq - upper, lower - dq), -np.inf)
            worst = int(np.argmax(excess))
            if excess[worst] <= 1e-9:
                break
            frozen[worst], active[worst] = np.clip(dq[worst], lower[worst], upper[worst]), False
            if not active.any():
                break
        bound = np.where(dq >= 0., upper, lower)
        over = np.abs(dq) > np.abs(bound) + 1e-12
        return dq * (min(1., np.min(np.abs(bound[over]) / np.abs(dq[over]))) if over.any() else 1.)

    def _shape(self, want, vel, acc):
        """TwistShaper: per group, the velocity toward `want` within the acceleration and jerk limits (one tick)."""
        out_v, out_a = vel.copy(), acc.copy()
        for g, s in ((0, slice(0, 3)), (1, slice(3, 6))):
            err = want[s] - vel[s]
            n = np.linalg.norm(err)
            if n < 5. * self.jerk[g] * self.tick ** 2 and np.linalg.norm(acc[s]) < self.jerk[g] * self.tick:
                out_v[s], out_a[s] = want[s], 0.
                continue
            # the acceleration that still stops at the target within the jerk limit, capped at the acceleration limit
            mag = min(self.acc[g], np.sqrt(2. * self.jerk[g] * n))
            da = mag * err / max(n, 1e-12) - acc[s]
            dn = np.linalg.norm(da)
            if dn > self.jerk[g] * self.tick:
                da *= self.jerk[g] * self.tick / dn
            out_a[s] = acc[s] + da
            step = out_a[s] * self.tick
            out_v[s] = want[s] if np.linalg.norm(step) >= n else vel[s] + step
        return out_v, out_a

    def start(self, q, dq):
        """The state at joints q moving at dq: (q, TCP pose, Jacobian, twist, twist acceleration)."""
        q = np.clip(np.asarray(q, float), Q_LOWER, Q_UPPER)
        p, R, J = self.tcp(q)
        return [q, p, R, J, J @ np.asarray(dq, float), np.zeros(6)]

    def step(self, state, tp, tR):
        """One tick toward the target (tp, tR) (module docstring); the state in place."""
        q, p, R, J, vel, acc = state
        lin, ang = self.gain[0] * np.clip(tp - p, -1., 1.), self.gain[1] * rotvec(tR @ R.T)
        lin *= min(1., self.speed[0] / max(np.linalg.norm(lin), 1e-12))
        ang *= min(1., self.speed[1] / max(np.linalg.norm(ang), 1e-12))
        vel, acc = self._shape(np.r_[lin, ang], vel, acc)
        weight = np.clip(max(np.linalg.norm(vel[:3]) / self.speed[0], np.linalg.norm(vel[3:]) / self.speed[1]) / FULL_ACTIVITY, 0., 1.)
        q = q + self.ik(J, vel, q, weight) * self.tick
        state[:] = [q, *self.tcp(q), vel, acc]

    def forecast(self, q, dq, actions, step_s=0.1, every_s=0.02):
        """The joints every `every_s` (n x step_s / every_s, 7) under policy actions (n, >= 6), one per `step_s`, each sent
        at its step's start (its target set from the TCP then)."""
        state, out = self.start(q, dq), []
        ticks, every = int(round(step_s / self.tick)), int(round(every_s / self.tick))
        for a in np.asarray(actions, float):
            tp, tR = self.target(state[1], state[2], a)
            for k in range(1, ticks + 1):
                self.step(state, tp, tR)
                if k % every == 0:
                    out.append(state[0].copy())
        return np.array(out)


def forecast_plan(model, q, dq, actions, step_s):
    """The joints every model tick under policy actions, as the real environment sends them: each action once per
    step_s."""
    actions = np.clip(np.asarray(actions, float), -1., 1.)
    return model.forecast(q, dq, actions, step_s=step_s, every_s=model.tick)
