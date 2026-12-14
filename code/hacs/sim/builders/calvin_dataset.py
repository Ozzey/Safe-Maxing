"""CALVIN's demonstrations as recorded, for one multi-task language-conditioned diffusion policy (PACS's diffusion
policy recipe, robomimic): the language-annotated segments of the tasks (task_D_D, training split) with CALVIN's own
inputs and actions, nothing recomputed:
  inputs   'rgb_static' (200 x 200, shrunk to 84 x 84: hacs/sim/calvin_env.py static_input), 'rgb_gripper' (84 x 84),
           'robot_obs' (15: tcp position, tcp orientation, gripper width, 7 joints, gripper action), as recorded
  frames   every 3rd recorded frame (10 Hz; three sequences per segment, from frames 0, 1 and 2)
  actions  10 Hz: per 100 ms the average of CALVIN's 3 'rel_actions' in it (relative end-effector actions in [-1, 1],
           sent at all 3 of its 1/30 s steps: the same total target change; replayed, 114 of 120 segments succeed
           against 118 with the recorded 30 Hz actions), gripper: the 3rd
  language the task's instruction (CALVIN's validation annotation of the task, hacs/sim/calvin_env.py instruction)
Writes data/sim/dp/calvin_<task>.hdf5 per task and data/sim/dp/calvin_mt.json (the training config over all of them).
Default tasks: the evaluated policy's 10 (hacs/core/spec.py CALVIN_POLICY_TASKS).

usage: hacs sim dataset calvin [--tasks t1,t2,...] [--split training]
then:  hacs sim train-dp calvin
"""
import argparse
import json

import h5py
import numpy as np

from hacs import config
from hacs.sim.files import DATA

STEP = 3                                                    # recorded frames (30 Hz) per 100 ms action
# PACS's diffusion-policy training config (their robomimic fork), the template of ours
THEIRS = config.path('HACS_ROBOMIMIC_DIR', '<HACS_ROBOMIMIC_DIR is not set>') / 'experiment_configs_selection/failsafe_waypoints/PFL_Ta2_cf10.json'
STEPS = 1000                    # training steps per epoch
ROBOMIMIC_EPOCHS = 100          # x 1000 steps (PACS's template: 200k; 100k as our earlier policies)


def write_config(name, path, keys, epochs):
    """data/sim/dp/NAME.json: PACS's diffusion-policy training config with the dataset `path`, the input groups `keys` and
    `epochs` of STEPS steps."""
    config = json.loads(THEIRS.read_text())
    config['train'].update(data=[dict(path=str(path.resolve()))], output_dir=str((DATA / 'dp').resolve()), hdf5_normalize_obs=True,
                           num_epochs=epochs)
    config['experiment'].update(name=name, render_video=False, env_meta_update_dict={}, epoch_every_n_steps=STEPS)
    config['experiment']['save'].update(every_n_epochs=10, on_best_rollout_success_rate=False)
    config['experiment']['rollout']['enabled'] = False
    config['observation']['modalities']['obs']['low_dim'] = list(keys)
    config['algo'].pop('use_waypoints_action', None)          # their option for their waypoint controller
    for key in ('num_train_batches', 'num_epochs'):           # written into their file by a training run; the code sets them
        config['algo']['optim_params']['policy'].pop(key, None)
    (DATA / 'dp' / f'{name}.json').write_text(json.dumps(config, indent=1))


def multitask_config(name, paths, langs, low_dim, rgb, crop=None):
    """data/sim/dp/NAME.json: PACS's diffusion-policy config over the datasets `paths`, each with its instruction (`langs`),
    the input groups `low_dim` and `rgb`, image encoders (ResNet-18) with FiLM on the instruction's CLIP embedding;
    crop = (height, width) of robomimic's random-crop augmentation, None: no crop."""
    write_config(name, paths[0], tuple(low_dim), ROBOMIMIC_EPOCHS)
    path = DATA / 'dp' / f'{name}.json'
    config = json.loads(path.read_text())
    config['train']['data'] = [dict(path=str(p.resolve()), lang=lang) for p, lang in zip(paths, langs)]
    config['observation']['modalities']['obs']['low_dim'] = list(low_dim) + ['lang_emb']
    config['observation']['modalities']['obs']['rgb'] = list(rgb)
    config['train'].update(hdf5_normalize_obs=False, hdf5_cache_mode='low_dim', num_data_workers=4)   # robomimic's image settings
    config['observation']['encoder']['rgb'] = dict(
        core_class='VisualCoreLanguageConditioned',
        core_kwargs=dict(feature_dimension=64, backbone_class='ResNet18ConvFiLM',
                         backbone_kwargs=dict(pretrained=False, input_coord_conv=False),
                         pool_class='SpatialSoftmax', pool_kwargs=dict(num_kp=32, learnable_temperature=False, temperature=1.0,
                                                                       noise_std=0.0, output_variance=False)),
        obs_randomizer_class='CropRandomizer' if crop else None,
        obs_randomizer_kwargs=dict(crop_height=crop[0], crop_width=crop[1], num_crops=1, pos_enc=False) if crop else {})
    path.write_text(json.dumps(config, indent=1))
    return path


def build(ann, task, split):
    from hacs.sim.calvin_env import DATASET, static_input
    segs = [ab for ab, t in zip(ann['info']['indx'], ann['language']['task']) if t == task]
    path = DATA / 'dp' / f'calvin_{task}.hdf5'
    total = 0
    with h5py.File(path, 'w') as out:
        data = out.create_group('data')
        n = 0
        for f0, f1 in segs:
          files = [np.load(DATASET / f'{split}/episode_{i:07d}.npz') for i in range(f0, f1 + 1)]
          rel = np.array([f['rel_actions'] for f in files], np.float32)
          for t0 in range(STEP):
            t = np.arange(t0, len(files) - STEP + 1, STEP)
            if len(t) < 2:
                continue
            g = data.create_group(f'demo_{n}')
            n += 1
            g.create_dataset('obs/rgb_static', data=np.stack([static_input(files[i]['rgb_static']) for i in t]))
            g.create_dataset('obs/rgb_gripper', data=np.stack([files[i]['rgb_gripper'] for i in t]))
            g.create_dataset('obs/robot_obs', data=np.array([files[i]['robot_obs'] for i in t], np.float32))
            g.create_dataset('actions', data=np.array([np.r_[rel[i:i + STEP, :6].mean(0), rel[i + STEP - 1, 6]] for i in t], np.float32))
            T = len(t)
            g.create_dataset('rewards', data=np.r_[np.zeros(T - 1), 1.].astype(np.float32))
            g.create_dataset('dones', data=np.r_[np.zeros(T - 1), 1.].astype(np.float32))
            g.attrs['num_samples'] = T
            total += T
        data.attrs['total'] = total
        data.attrs['env_args'] = json.dumps(dict(env_name=f'calvin_{task}', type=2, env_kwargs={}))
    print(json.dumps(dict(task=task, dataset=str(path), segments=len(segs), frames=total)), flush=True)
    return path


def main(argv=None):
    from hacs.sim.calvin_env import DATASET, instruction
    from hacs.core.spec import CALVIN_POLICY_TASKS
    a = argparse.ArgumentParser(prog='hacs sim dataset calvin', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--tasks', default=','.join(CALVIN_POLICY_TASKS))
    a.add_argument('--split', default='training')
    args = a.parse_args(argv)
    (DATA / 'dp').mkdir(parents=True, exist_ok=True)
    ann = np.load(DATASET / f'{args.split}/lang_annotations/auto_lang_ann.npy', allow_pickle=True).item()
    tasks = args.tasks.split(',')
    paths = [build(ann, t, args.split) for t in tasks]
    print(multitask_config('calvin_mt', paths, [instruction(t) for t in tasks], ['robot_obs'], ['rgb_static', 'rgb_gripper']))

