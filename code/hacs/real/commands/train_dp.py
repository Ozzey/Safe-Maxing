"""hacs real train-dp: the real FR3's diffusion policy trained with robomimic's train.py (PACS's fork, HACS_ROBOMIMIC_DIR),
as hacs sim train-dp trains the simulation's, in the same Python (HACS_SIM_VENV / HACS_SIM_PYTHON), from a training config:
default data/real/dp/franka6_mt.json (written by hacs real dataset); the fine-tuned run's data/real/dp/franka6_ft_isaac.json,
whose experiment.ckpt_path is the Isaac Lab policy to start from (where hacs sim fetch-models puts isaac_dp).
Relative paths in the config (the datasets, train.output_dir, experiment.ckpt_path) are taken from data/real (robomimic
would take them from its own package); the run lands in output_dir/<name>/<time>/ (models/*.pth).

usage: hacs real train-dp [--config data/real/dp/franka6_mt.json]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from hacs import config

from . import user_path

DATA = config.DATA / 'real'


def _resolved(value):
    p = Path(value)
    return str(p if p.is_absolute() else (DATA / p).resolve())


def main(argv):
    p = argparse.ArgumentParser(prog='hacs real train-dp', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=user_path, default=DATA / 'dp' / 'franka6_mt.json')
    args = p.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    train, experiment = cfg['train'], cfg['experiment']
    for d in train['data']:
        d['path'] = _resolved(d['path'])
    train['output_dir'] = _resolved(train['output_dir'])
    if experiment.get('ckpt_path'):
        experiment['ckpt_path'] = _resolved(experiment['ckpt_path'])
    script = config.path('HACS_ROBOMIMIC_DIR', '<HACS_ROBOMIMIC_DIR is not set>') / 'robomimic' / 'scripts' / 'train.py'
    with tempfile.NamedTemporaryFile('w', suffix='.json', prefix=args.config.stem + '_', delete=False) as f:
        json.dump(cfg, f, indent=1)
    return subprocess.run([sys.executable, str(script), '--config', f.name]).returncode
