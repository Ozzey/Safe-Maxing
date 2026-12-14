"""Our Isaac Lab demonstrations (hacs/sim/isaac_tasks.py --record: data/sim/isaac/demos/<task>_demos.hdf5, 20 Hz) for
one multi-task language-conditioned diffusion policy (PACS's diffusion policy recipe, robomimic; as hacs sim dataset calvin):
  inputs   'table_cam', 'wrist_cam' (84 x 84, as recorded), 'robot_obs' (9: tool-point position, hand orientation
           w x y z, the two finger joints), as recorded. No arm joint angles (user, 2026-11-25): a detour leaves the arm
           in another elbow posture than these scripted demonstrations ever show, and the first policy, which had the 7
           joint angles in robot_obs, then often did not finish (HACS on can_tray's 50 static scenes: 21 solved; 44
           when that policy was shown joint angles as if the elbow had not swung). CALVIN's robot_obs has the joint
           angles too, but its demonstrations are teleoperated, with many postures.
  frames   every 2nd recorded frame (10 Hz; two sequences per demonstration, from frames 0 and 1)
  actions  10 Hz: per 100 ms the average of the 2 recorded actions in it (Isaac Lab's relative end-effector actions, sent
           at both of its 1/20 s steps: the same total target change), gripper: the 2nd
  language the task's instruction (hacs/sim/isaac_tasks.py)
The first DEMOS successful demonstrations of each task. Writes data/sim/dp/isaac_<task>.hdf5 per task and data/sim/dp/isaac_pose_mt.json
(the training config over all of them).

usage: hacs sim dataset isaac [--tasks t1,t2,...]
then:  hacs sim train-dp isaac
"""
import argparse
import json

import h5py
import numpy as np

from hacs.sim import isaac_tasks
from hacs.sim.builders.calvin_dataset import multitask_config
from hacs.sim.files import DATA

STEP, DEMOS = 2, 150                                        # recorded frames (20 Hz) per 100 ms action; demonstrations per task
SOURCE = DATA / 'isaac' / 'demos'


def build(task):
    path = DATA / 'dp' / f'isaac_{task}.hdf5'
    total, n = 0, 0
    with h5py.File(SOURCE / f'{task}_demos.hdf5', 'r') as src, h5py.File(path, 'w') as out:
        data = out.create_group('data')
        keys = sorted(src['data'].keys(), key=lambda k: int(k.split('_')[1]))[:DEMOS]
        for k in keys:
            d = src['data'][k]
            act = np.asarray(d['actions'], np.float32)
            robot = np.concatenate([np.asarray(d[f'obs/{x}'], np.float32) for x in ('eef_pos', 'eef_quat', 'gripper_pos')], 1)
            for t0 in range(STEP):
                t = np.arange(t0, len(act) - STEP + 1, STEP)
                g = data.create_group(f'demo_{n}')
                n += 1
                for cam in ('table_cam', 'wrist_cam'):
                    g.create_dataset(f'obs/{cam}', data=np.asarray(d[f'obs/{cam}'])[t])
                g.create_dataset('obs/robot_obs', data=robot[t])
                g.create_dataset('actions', data=np.array([np.r_[act[i:i + STEP, :6].mean(0), act[i + STEP - 1, 6]] for i in t], np.float32))
                T = len(t)
                g.create_dataset('rewards', data=np.r_[np.zeros(T - 1), 1.].astype(np.float32))
                g.create_dataset('dones', data=np.r_[np.zeros(T - 1), 1.].astype(np.float32))
                g.attrs['num_samples'] = T
                total += T
        data.attrs['total'] = total
        data.attrs['env_args'] = json.dumps(dict(env_name=f'isaac_{task}', type=2, env_kwargs={}))
    print(json.dumps(dict(task=task, dataset=str(path), demonstrations=len(keys), frames=total)), flush=True)
    return path


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim dataset isaac', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--tasks', default=','.join(isaac_tasks.MAIN))
    tasks = a.parse_args(argv).tasks.split(',')
    (DATA / 'dp').mkdir(parents=True, exist_ok=True)
    paths = [build(t) for t in tasks]
    print(multitask_config('isaac_pose_mt', paths, [isaac_tasks.TASKS[t].instruction for t in tasks], ['robot_obs'], ['table_cam', 'wrist_cam']))

