"""A perfect policy for checking CALVIN scenes: each scene's own recorded demonstration (the language-annotated segment it
starts from), in the trained policies' action format (hacs/core/interface.py 'hand_pose_delta', 15 actions of 100 ms from
now, as hacs/core/dp.py DiffusionPolicy.sample returns them), so that any method runs on it unchanged (hacs sim eval
POLICY 'demo').

At every plan: the demonstration frame the hand is at now (the recorded tcp position nearest to the measured one, among
the next DEMO_WINDOW frames from the last one; it never goes back), then the recorded flange motion from there, every
3 frames (30 Hz -> 100 ms), the first action from the hand's measured pose (so drift is corrected each plan), the gripper
as recorded (+1 closed). A scene the method solves with this policy is solvable by the method; one it does not is not,
whatever the learned policy.

planned=True: the planned demonstration of a static scene (its row's 'plan', hacs sim scenes calvin-static): the recorded
frames up to plan['start'], then cuRobo's joint path around the obstacle (planned with the shield's arm and the detour's
clearance; resampled so the flange moves at most PATH_STEP between two of its points, each taken as one recorded frame),
then the recorded frames from plan['goal'] on; the gripper held as recorded at plan['start'] along the path. A scene whose
planned demonstration PACS's shield lets complete the task, with no contact, has a solution.
"""
import json

import numpy as np

from .files import SCENES
from hacs.core.interface import pose_delta_label

STEP = 3                    # frames (30 Hz) per 100 ms action
PLAN = 15                   # actions per plan (the trained policies' Tp - To + 1)
DEMO_WINDOW = 30            # frames ahead (1 s) searched for the hand's place along the demonstration
PATH_STEP = 0.01            # m, the planned path's flange motion between two of its points
BASE = ((-0.34, -0.46, 0.24), (0., 0., 0., 1.))          # CALVIN's robot base in scene D (as hacs sim dataset calvin)


class DemoPolicy:
    keys = ['hand']
    To, Ta, Tp, steps = 2, 2, 16, None

    def __init__(self, scene_tags, planned=False):
        robot = None
        self.demos = {}
        for tag in scene_tags:
            for r in map(json.loads, (SCENES / f'{tag}.jsonl').read_text().splitlines()):
                import pybullet as p                                          # (CALVIN's recordings only)
                from .calvin_env import DATASET
                from .calvin_robot import CalvinRobot, rotation
                robot = robot or CalvinRobot(BASE[0], BASE[1], [[-3.] * 7, [3.] * 7], np.ones(7))
                f0, f1 = r['frames']
                files = [np.load(DATASET / f"{r['split']}/episode_{i:07d}.npz") for i in range(f0, f1 + 1)]
                ro = np.array([f['robot_obs'] for f in files])
                grip = np.array([f['rel_actions'][6] for f in files])
                flange = [robot.flange(q) for q in ro[:, 7:14]]
                tcp = [(r_[:3], rotation(p.getQuaternionFromEuler(r_[3:6]))) for r_ in ro]
                # the flange in the tcp's frame (fixed): from the first frame
                (pf, Rf), (pt, Rt) = flange[0], tcp[0]
                off = (Rt.T @ (pf - pt), Rt.T @ Rf)
                tcp = [t[0] for t in tcp]
                if planned:
                    a, b = r['plan']['start'], r['plan']['goal']
                    path = np.asarray(r['plan']['path'], float)
                    qs = [path[0]]
                    for q0, q1 in zip(path[:-1], path[1:]):                 # resample: flange steps of at most PATH_STEP
                        n = max(1, int(np.ceil(np.linalg.norm(robot.flange(q1)[0] - robot.flange(q0)[0]) / PATH_STEP)))
                        qs += [q0 + (q1 - q0) * k / n for k in range(1, n + 1)]
                    mid = [robot.flange(q) for q in qs]
                    mid_tcp = [pf_ - (Rf_ @ off[1].T) @ off[0] for pf_, Rf_ in mid]   # tcp = flange moved back by the offset
                    flange = flange[:a + 1] + mid + flange[b:]
                    tcp = tcp[:a + 1] + mid_tcp + tcp[b:]
                    grip = np.r_[grip[:a + 1], np.full(len(mid), grip[a]), grip[b:]]
                self.demos[r['seed']] = dict(flange=flange, tcp=np.array(tcp), grip=grip, off=off, step=STEP, closed=-1.)
        self.state = {}

    def reset(self, i, obs, seed=None):
        self.state[i] = dict(demo=self.demos[int(seed)], at=0, obs=obs)

    def observe(self, i, obs):
        self.state[i]['obs'] = obs

    def sample(self, requests):
        out = {}
        for i, n in requests:
            if n <= 0:
                continue
            s = self.state[i]
            d, h = s['demo'], np.asarray(s['obs']['hand'], float)
            pt = h[:3]
            c0, c1 = h[3:6], h[6:9]                                          # (two columns of the rotation)
            Rt = np.c_[c0, c1, np.cross(c0, c1)]
            pf, Rf = pt + Rt @ d['off'][0], Rt @ d['off'][1]               # the hand's flange now
            last = len(d['tcp']) - 1
            window = np.arange(s['at'], min(s['at'] + DEMO_WINDOW * d['step'] // STEP, last) + 1)
            dist = np.linalg.norm(d['tcp'][window] - pt, axis=1)
            step = d['step']
            at = int(window[np.argmin(dist)])                                # (the nearest frame)
            hold = last
            s['at'] = at
            plan, src = [], (pf, Rf)
            for k in range(PLAN):
                j = min(s['at'] + step * (k + 1), hold)
                g = d['grip'][min(s['at'] + step * k, hold)]
                closed = g < 0 if d['closed'] < 0 else g > 0                # (CALVIN records -1 closed)
                plan.append(pose_delta_label(src[0], src[1], d['flange'][j][0], d['flange'][j][1], 1. if closed else -1.))
                src = d['flange'][j]
            out[i] = np.repeat(np.array(plan, np.float32)[None], n, axis=0)
        return out
