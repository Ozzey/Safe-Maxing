"""hacs real train-baku: BAKU (VQ-BeT) on the real FR3's teleoperated demonstrations, for HACS (hacs/real/baku.py):
post-trained from a LIBERO-10 BAKU (its image encoder, GPT trunk and language projector; the VQ-VAE and the VQ-BeT heads
learned anew: init_action_head=false), BAKU's 'libero' action normalization (5 cm / 0.3 rad per step, scaled to +-1),
100k steps, a snapshot every 10k, --num-queries-step action chunks (16 = 1.6 s at 10 Hz: about the diffusion policy's
1.5 s plan). The recipe of the runs in data/real/baku (baku_6task_libero150: 10-step chunks, 2026-11-25; the 16-step run
2026-12-09). Runs vendor/BAKU (the BAKU fork's franka-teleop branch) in BAKU's own Python (kind 'baku'), on a GPU.
  --demos    the folder with franka_6task_export/ (the exported episodes) and franka_6task/ (BAKU's dataset, built here if
             missing: 10 Hz, both cameras resized whole); default HACS_FRANKA_DEMOS
  --libero   the LIBERO-10 BAKU snapshot (150k steps); default HACS_BAKU_LIBERO
Other arguments go to BAKU's train_franka.py as hydra overrides. The run lands in
vendor/BAKU/baku/exp_local/<experiment>/<date>_vqbet_seed_2; copy its .hydra and the snapshots wanted into
data/real/baku/<name>/ for deployment.

usage: hacs real train-baku [--demos <expert_demos>] [--libero <snapshot.pt>] [--num-queries 16] [overrides ...]
"""
import argparse
import os
import subprocess
import sys

from hacs import config

from . import user_path


def main(argv):
    p = argparse.ArgumentParser(prog='hacs real train-baku', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--demos', type=user_path, default=config.path('HACS_FRANKA_DEMOS'))
    p.add_argument('--libero', type=user_path, default=config.path('HACS_BAKU_LIBERO'))
    p.add_argument('--num-queries', type=int, default=16)
    args, overrides = p.parse_known_args(argv)
    if args.demos is None or args.libero is None:
        p.error('--demos (HACS_FRANKA_DEMOS) and --libero (HACS_BAKU_LIBERO) are needed')
    args.demos, args.libero = args.demos.resolve(), args.libero.resolve()     # (before the chdir below)
    export, data = args.demos / 'franka_6task_export', args.demos / 'franka_6task'
    os.chdir(config.HOME / 'vendor' / 'BAKU' / 'baku')
    if not list(data.glob('*.pkl')):
        episodes = sorted(str(e) for e in export.iterdir())
        print(f"building BAKU's dataset from {len(episodes)} episodes", flush=True)
        subprocess.run([sys.executable, 'franka/build_dataset.py', *episodes, '--out', str(data), '--subsample', '3',
                        '--agent-image', 'resize', '--wrist-image', 'resize'], check=True)
    print(f'training: from {args.libero}, num_queries={args.num_queries}', flush=True)
    argv_ = [sys.executable, '-u', 'train_franka.py', f'dataloader.bc_dataset.path={data}',
             'dataloader.bc_dataset.normalization=libero', 'suite.num_train_steps=100001', f'init_from={args.libero}',
             'init_action_head=false', f'num_queries={args.num_queries}', *overrides]
    os.execv(sys.executable, argv_)
