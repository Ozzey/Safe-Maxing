"""Motion planner for the scripted expert in Isaac Lab, as a server (2026-11-23; sim kind;
the client is hacs sim _isaac --verify in Isaac Lab's Python). Our Franka model (hacs/sim/calvin_robot.py; Isaac's Franka to
0.00 mm) at the origin, the arm's spheres, the 1 cm planning clearance, cuRobo with the table top (z = 0).
('move', dict(q, fingers, hand_p, hand_R, goal_p, a, b, r)): is the hand's straight move to goal_p (its rotation kept) clear
of the capsule (a, b, r)? -> dict(sent='clear') or, with a conflict, cuRobo's joint path from q to the hand pose at goal_p
around the capsule: dict(sent='detour', path, dt (retimed to 1 rad/s, 3 rad/s^2), conflict_m: where along the move) or
dict(sent='no path', planner). ('close', None).
usage: hacs sim _mp-server ADDRESS"""
import argparse
import json
import sys
import threading
from multiprocessing.connection import Listener, wait

import numpy as np
from scipy.spatial.transform import Rotation

from hacs.sim.calvin_robot import CalvinRobot
from hacs.core.detour import planner

LIM = np.array([[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]])
CLEAR, SPEED, ACC, STEP = 0.01, 1.0, 3.0, 0.02
robot = H = arm = radius = None     # (made by main: the model and cuRobo)


def hand(q, f):
    pos, rot = robot.link_poses(np.r_[q, f])
    return pos[H], rot[H]


def ik(q, f, p_t, R_t):
    q = q.copy()
    for _ in range(25):
        p, R = hand(q, f)
        e = np.r_[p_t - p, Rotation.from_matrix(R_t @ R.T).as_rotvec()]
        if np.abs(e).max() < 2e-4:
            break
        J = np.zeros((6, 7))
        for i in range(7):
            d = q.copy()
            d[i] += 1e-5
            p1, R1 = hand(d, f)
            J[:3, i], J[3:, i] = (p1 - p) / 1e-5, Rotation.from_matrix(R1 @ R.T).as_rotvec() / 1e-5
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), LIM[0], LIM[1])
    return q


def gap(q, f, a, b, r):
    c = robot.spheres.centres(np.r_[q, f])
    ab = b - a
    t = np.clip(((c - a) @ ab) / float(ab @ ab), 0., 1.)
    return float((np.linalg.norm(c - (a + t[:, None] * ab), axis=1) - radius - r).min()) - CLEAR


def move(m):
    q, f = np.asarray(m['q'], float), np.abs(np.asarray(m['fingers'], float))
    a, b, r = np.asarray(m['a'], float), np.asarray(m['b'], float), float(m['r'])
    p0, R0 = hand(q, f)                                         # (our model's hand: Isaac's to 0.00 mm)
    goal = p0 + (np.asarray(m['goal_p'], float) - np.asarray(m['hand_p'], float))
    n = max(int(np.ceil(np.linalg.norm(goal - p0) / STEP)), 1)
    floor, qj, conflict, back = min(0., gap(q, f, a, b, r)), q, None, []
    for k in range(1, n + 1):
        qj = ik(qj, f, p0 + (goal - p0) * k / n, R0)
        g = gap(qj, f, a, b, r)
        if conflict is None and g < floor:
            conflict = k * np.linalg.norm(goal - p0) / n
        elif conflict is not None and g >= 0.:
            back.append(k)                                      # (the straight way is clear of the obstacle again)
    if conflict is None:
        return dict(sent='clear')
    # the goals: first the straight way's points just past the obstacle (from 4 cm after it is clear again: a short way
    # around, then the script's own move goes on; user, 2026-11-24), then the hand at this way point, then at the next
    # ones of the same gripper state ('more': a way point over the middle of the table can itself be at the obstacle);
    # cuRobo takes the earliest it can reach
    near = [p0 + (goal - p0) * k / n for k in back[2::2][:4]]
    goals = near + [goal] + [p0 + (np.asarray(g, float) - np.asarray(m['hand_p'], float)) for g in m.get('more', [])]
    _, status, which = arm.plan_pose(q, [(g, R0) for g in goals], f, a[None], b[None], np.zeros((1, 3)), np.array([r + CLEAR]))
    if status != 'ok':
        return dict(sent='no path', planner=status, conflict_m=round(float(conflict), 3))
    short, which = bool(which < len(near)), max(int(which) - len(near), 0)
    path = np.vstack([q, arm.dense])
    v = np.abs(np.diff(path, axis=0)).max() / arm.dt
    acc = np.abs(np.diff(path, n=2, axis=0)).max() / arm.dt ** 2 if len(path) > 2 else 0.
    return dict(sent='detour', path=path.tolist(), dt=arm.dt * max(1., v / SPEED, np.sqrt(acc / ACC)), conflict_m=round(float(conflict), 3), goal=int(which), short=short)


def main(argv=None):
    global robot, H, arm, radius
    p = argparse.ArgumentParser(prog='hacs sim _mp-server', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('address', help='AF_UNIX address to listen at')
    args = p.parse_args(argv)
    robot = CalvinRobot([0., 0., 0.], [0., 0., 0., 1.], LIM, np.r_[[2.175] * 4, [2.61] * 3])
    H = robot.link_names.index(robot.hand_link)
    arm = planner(robot, (0.02, 0.2), 0.05)
    arm.support = [(np.array([-0.3, -1.0, -0.10]), np.array([1.2, 1.0, 0.]))]
    radius = robot.spheres.radius
    listener = Listener(args.address, family='AF_UNIX', authkey=b'hacs-isaac')
    conns = []

    def accept():
        while True:
            try:
                conns.append(listener.accept())
            except OSError:
                return

    threading.Thread(target=accept, daemon=True).start()
    print('ready', flush=True)
    while True:
        for c in wait(list(conns), timeout=0.05):
            try:
                cmd, arg = c.recv()
            except (EOFError, OSError):
                conns.remove(c)
                continue
            if cmd == 'close':
                listener.close()
                sys.exit(0)
            try:
                c.send(json.loads(json.dumps(move(arg), default=float)))      # (plain Python values: the client has another NumPy)
            except Exception as error:
                c.send(dict(sent='error', error=repr(error)))
