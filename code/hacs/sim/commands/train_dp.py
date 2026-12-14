"""Training of a benchmark's diffusion policy with robomimic's train.py (PACS's fork, HACS_ROBOMIMIC_DIR), from the dataset
and config of hacs sim dataset <benchmark>:
  calvin   the 10-task CALVIN policy (2026-11-20, hacs/core/spec.py CALVIN_POLICY_TASKS): data/sim/dp/calvin_mt.json as
           data/sim/dp/calvin10_mt.json (its own run folder data/sim/dp/calvin10_mt; 100 epochs, evaluated at 70)
  isaac    the 8-task Isaac Lab policy (hacs/sim/isaac_tasks.py MAIN; inputs: hand pose, fingers, two cameras,
           instruction): data/sim/dp/isaac_pose_mt.json (data/sim/dp/isaac_pose_mt; 100 epochs of 1000 steps); fails
           unless the last checkpoint exists
Relative dataset paths and output_dir in the config are taken from data/sim. The log: data/sim/dp/<name>_train.log.
The checkpoint to evaluate is then named in data/sim/policies/POLICIES.json.

usage: hacs sim train-dp <calvin|isaac>
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from hacs import config

DATA = config.DATA / 'sim'
# benchmark -> (the dataset builder's config, the training config, its run name or None: unchanged)
CONFIGS = dict(calvin=('calvin_mt.json', 'calvin10_mt.json', 'calvin10_mt'), isaac=('isaac_pose_mt.json', 'isaac_pose_mt.json', None))


def _resolved(path):
    p = Path(path)
    return str(p if p.is_absolute() else (DATA / p).resolve())


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim train-dp', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('benchmark', choices=tuple(CONFIGS))
    args = a.parse_args(argv)
    source, target, name = CONFIGS[args.benchmark]
    c = json.loads((DATA / 'dp' / source).read_text())
    if name is not None:
        c['experiment']['name'] = name
    c['train']['num_data_workers'] = 6
    for entry in c['train']['data']:
        entry['path'] = _resolved(entry['path'])
    c['train']['output_dir'] = _resolved(c['train']['output_dir'])
    cfg = DATA / 'dp' / target
    cfg.write_text(json.dumps(c, indent=1))
    name = c['experiment']['name']
    script = config.path('HACS_ROBOMIMIC_DIR', '<HACS_ROBOMIMIC_DIR is not set>') / 'robomimic' / 'scripts' / 'train.py'
    log = DATA / 'dp' / f'{name}_train.log'
    with open(log, 'w') as f:
        rc = subprocess.run([sys.executable, str(script), '--config', str(cfg)], stdout=f, stderr=subprocess.STDOUT).returncode
    epochs = sum(line.startswith('Train Epoch') for line in log.read_text(errors='replace').splitlines())
    print(f"{time.strftime('%H:%M')} training ended: {epochs} epochs (exit {rc}; {log})", flush=True)
    if args.benchmark == 'isaac' and not list(Path(c['train']['output_dir']).glob(f'{name}/*/models/model_epoch_100.pth')):
        print('training failed:', *log.read_text(errors='replace').splitlines()[-4:], sep='\n')
        return 1
    return rc
