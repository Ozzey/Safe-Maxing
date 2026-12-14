"""hacs real dataset: the real FR3 demonstrations (BAKU-franka's teleoperation export) as the diffusion policy's training
data, in the format and setup of the Isaac Lab policy (data/real/dp/isaac_pose_mt.json): one robomimic hdf5 per task,
data/real/dp/franka_<task>.hdf5, and the training config data/real/dp/franka6_mt.json (isaac_pose_mt.json with only its
datasets, instructions, output folder and name changed: same network, horizons 2 / 2 / 16, 100 epochs of 1000 steps).
Episodes, trimming and sampling as BAKU's dataset (BAKU-franka's franka/build_dataset.py, its dataset.json): the
successful episodes it lists, the driven part with 0.5 s around it, every 3rd frame (30 Hz -> 10 Hz).
  obs/table_cam   the static camera (cam_2), the whole 640 x 480 frame resized to 84 x 84 (cv2 INTER_AREA, as BAKU's 'resize')
  obs/wrist_cam   the wrist camera (cam_1), the same
  obs/robot_obs   (9) gripper position (3), its quaternion w x y z (the export stores x y z w), the two finger
                  positions (half the measured opening each, as Isaac's gripper_pos); no joint angles
  actions         (7) the recorded actions of the kept frames, unchanged ('action': TeleMoMa's, pose part 0 while the
                  arm was not driven; what BAKU is trained on), in [-1, 1]; gripper +1 open, -1 closed (recorded 1 / 0)
usage: hacs real dataset [--source <expert_demos folder>] [--name franka6_mt]    (training: hacs real train-dp)"""
import argparse
import json
from pathlib import Path

import numpy as np

from hacs import config as hacs_config

from . import user_path

DP = hacs_config.DATA / 'real' / 'dp'
SIZE, MARGIN_S, SUBSAMPLE = 84, 0.5, 3


def frames(path, wanted):
    """Frames `wanted` of an MP4, each the whole frame resized to SIZE x SIZE, RGB."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    need, last, kept, i = set(int(x) for x in wanted), int(max(wanted)), {}, 0
    while i <= last:
        ok, bgr = cap.read()
        if not ok:
            break
        if i in need:
            kept[i] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()
    missing = need - set(kept)
    if missing:
        raise IOError(f'{path}: {len(missing)} frames missing')
    return np.stack([kept[int(x)] for x in wanted])


def main(argv):
    import h5py
    a = argparse.ArgumentParser(prog='hacs real dataset', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--source', type=user_path, default=hacs_config.path('HACS_FRANKA_DEMOS'),
                   help='the expert_demos folder (franka_6task_export, franka_6task/dataset.json); default: HACS_FRANKA_DEMOS')
    a.add_argument('--name', default='franka6_mt')
    args = a.parse_args(argv)
    if args.source is None:
        a.error('--source or HACS_FRANKA_DEMOS: the expert_demos folder')
    args.source = Path(args.source)
    manifest = json.loads((args.source / 'franka_6task/dataset.json').read_text())
    assert manifest['subsample'] == SUBSAMPLE and manifest['trim'] and manifest['trim_margin_s'] == MARGIN_S, manifest
    paths, langs, report = [], [], []
    for slug, entry in manifest['tasks'].items():
        path = DP / f'franka_{slug}.hdf5'
        total = 0
        with h5py.File(path, 'w') as out:
            data = out.create_group('data')
            for n, episode in enumerate(entry['episodes']):
                folder = args.source / 'franka_6task_export' / episode
                info = json.loads((folder / 'episode.json').read_text())
                assert info.get('success') is not False and info['task'] == entry['task'], episode
                z = np.load(folder / 'lowdim.npz')
                driven = np.nonzero(z['movement_enabled'])[0]
                margin = int(round(MARGIN_S * info['fps']))
                keep = np.arange(max(driven[0] - margin, 0), min(driven[-1] + margin, len(z['t']) - 1) + 1)[::SUBSAMPLE]
                x, y, zq, w = z['ee_quat'][keep].T
                finger = z['gripper_width'][keep] / 2.
                robot = np.c_[z['ee_pos'][keep], w, x, y, zq, finger, finger].astype(np.float32)
                act = z['action'][keep].astype(np.float32)
                assert np.abs(act[:, :6]).max() <= 1. + 1e-6 and set(np.unique(act[:, 6])) <= {0., 1.}, episode
                act[:, 6] = 2. * act[:, 6] - 1.
                g = data.create_group(f'demo_{n}')
                g.create_dataset('obs/table_cam', data=frames(folder / info['cameras']['cam_2']['file'], z['frame_cam_2'][keep]))
                g.create_dataset('obs/wrist_cam', data=frames(folder / info['cameras']['cam_1']['file'], z['frame_cam_1'][keep]))
                g.create_dataset('obs/robot_obs', data=robot)
                g.create_dataset('actions', data=act)
                T = len(keep)
                g.create_dataset('rewards', data=np.r_[np.zeros(T - 1), 1.].astype(np.float32))
                g.create_dataset('dones', data=np.r_[np.zeros(T - 1), 1.].astype(np.float32))
                g.attrs['num_samples'] = T
                g.attrs['episode'] = episode
                total += T
            data.attrs['total'] = total
            data.attrs['env_args'] = json.dumps(dict(env_name=f'franka_{slug}', type=2, env_kwargs={}))
        paths.append(path)
        langs.append(entry['task'])
        report.append(dict(task=entry['task'], dataset=str(path), demonstrations=len(entry['episodes']), frames=total))
        print(json.dumps(report[-1]), flush=True)
    config = json.loads((DP / 'isaac_pose_mt.json').read_text())
    config['train']['data'] = [dict(path=str(p.resolve()), lang=lang) for p, lang in zip(paths, langs)]
    config['train']['output_dir'] = str(DP)                  # (the runs land in data/real/dp/<name>/<time>)
    config['experiment']['name'] = args.name
    (DP / f'{args.name}.json').write_text(json.dumps(config, indent=1))
    print('config', DP / f'{args.name}.json', '| demonstrations', sum(r['demonstrations'] for r in report), 'frames', sum(r['frames'] for r in report))
