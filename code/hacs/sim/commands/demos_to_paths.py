"""Our Isaac Lab demonstrations (hacs sim record-demos / _isaac --record: <task>_demos.hdf5) as a path file of
hacs sim isaac-place (2026-11-23; sim kind): arm and finger joints, the tool point, the gripper command
(+1 open), the hand link from our Franka model at Isaac's base (the origin), and the objects' boxes (every 5th step; sizes
below, upright). The table top: z = 0. usage: hacs sim _demos-to-paths TASK [--demos demos|scene_demos]"""
import argparse
import json

import h5py
import numpy as np

from hacs.sim import isaac_tasks
from hacs.sim.calvin_robot import CalvinRobot
from hacs.sim.files import DATA

OUT = DATA / 'isaac' / 'out'
# half sizes (m) of each object's box and the height of the box's centre above its origin (0: the origin is its centre)
HALF = dict(can=((0.034, 0.034, 0.051), 0.), beaker=((0.035, 0.035, 0.05), 0.05), truck=((0.065, 0.065, 0.032), 0.),
            red=((0.021, 0.021, 0.021), 0.), green=((0.021, 0.021, 0.021), 0.), blue=((0.021, 0.021, 0.021), 0.), yellow=((0.021, 0.021, 0.021), 0.),
            stove=((0.105, 0.065, 0.015), 0.), button=((0.02, 0.02, 0.01), 0.), burner_off=((0.045, 0.045, 0.003), 0.), burner_on=((0.045, 0.045, 0.003), 0.),
            tray=((0.10, 0.125, 0.025), 0.025), bowl=((0.06, 0.06, 0.025), 0.025), crate=((0.10, 0.15, 0.073), 0.), platform=((0.07, 0.07, 0.03), 0.))
LIM = np.array([[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]])


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim _demos-to-paths', description=__doc__)
    a.add_argument('task')
    a.add_argument('--demos', default='demos', help="data/sim/isaac/<this>: the recorded demonstrations' folder (the scenes: "
                   "scene_demos, episodes of other seeds)")
    args = a.parse_args(argv)
    task = args.task
    DEMOS = DATA / 'isaac' / args.demos
    robot = CalvinRobot([0., 0., 0.], [0., 0., 0., 1.], LIM, np.r_[[2.175] * 4, [2.61] * 3])
    H = robot.link_names.index(robot.hand_link)
    # the cabinet tasks' scene: the cabinet's body and the room its top drawer sweeps (fixed boxes; isaac_tasks.CAB, sideways)
    cx, cy, _ = isaac_tasks.CAB['pos']
    front = cy + isaac_tasks.CAB['front']
    CABINET = dict(cabinet=np.array([cx - 0.191, front, 0., cx + 0.191, front + 0.314, 0.40]), drawer=np.array([cx - 0.19, front - 0.24, 0.32, cx + 0.19, front, 0.40]))
    static = CABINET if isinstance(isaac_tasks.TASKS[task], isaac_tasks.Cabinet) else {}
    f = h5py.File(DEMOS / f'{task}_demos.hdf5', 'r')
    names = json.loads(f['data'].attrs['object_names'])
    keys = sorted(f['data'].keys(), key=lambda k: int(k.split('_')[1]))
    store, seeds, err = {}, [], []
    for i, k in enumerate(keys):
        g = f['data'][k]
        q9, eef, act, obj = (np.asarray(g[x], float) for x in ('obs/joints', 'obs/eef_pos', 'actions', 'obs/objects'))
        hand = np.array([robot.link_poses(np.r_[q[:7], q[7:9]])[0][H] for q in q9])
        rot = np.array([robot.link_poses(np.r_[q[:7], q[7:9]])[1][H][:, 2] for q in q9[::10]])
        err.append(float(np.abs(hand[::10] + 0.1034 * rot - eef[::10]).max()))
        store[f'rows_{i}'] = np.c_[q9[:, :7], np.abs(q9[:, 7:9]), eef, hand, np.sign(act[:, 6])]
        steps = np.arange(0, len(q9), 5)
        boxes = []
        for j, n in enumerate(names):
            c, h = obj[steps, 7 * j:7 * j + 3].copy(), np.array(HALF[n][0])
            c[:, 2] += HALF[n][1]
            boxes.append(np.c_[c - h, c + h])
        boxes += [np.tile(b, (len(steps), 1)) for b in static.values()]
        store[f'boxsteps_{i}'], store[f'boxes_{i}'], store[f'names_{i}'] = steps, np.stack(boxes, 1), np.array(list(names) + list(static))
        seeds.append(int(g.attrs['seed']))
    np.savez_compressed(OUT / f'paths_{task}.npz', n=len(keys), dt=0.05, base_p=np.zeros(3), base_q=np.array([1., 0., 0., 0.]),
                        qlimits=np.r_[LIM.T, [[0., 0.04]] * 2], table_z=0., seeds=np.array(seeds), **store)
    print(json.dumps(dict(task=task, demos=len(keys), tool_point_error_mm=round(1000 * max(err), 1), seconds=[round(len(f['data'][k]['actions']) * 0.05, 1) for k in keys[:5]])))
