"""The evaluated diffusion-policy checkpoints (data/sim/policies/POLICIES.json: calvin_dp, isaac_dp) from the Hugging Face
model repository HACS_MODELS_REPO (configs/config.env) into data/sim/dp, checked against data/sim/policies/SHA256SUMS.

usage: hacs sim fetch-models [--repo USER/NAME] [--prefix data/dp] [--hf hf]
  --repo     the repository (default HACS_MODELS_REPO; there is no built-in default: one of the two must name it)
  --prefix   the checkpoints' folder in the repository (its files land in data/sim/dp)
Needs the `hf` command (huggingface_hub >= 0.34). A broken connection is retried (a download resumes where it stopped);
plain HTTP by default (Hugging Face's Xet transfer failed on a cluster file system; HF_HUB_DISABLE_XET=0 to use it).
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

from hacs import config

DATA = config.DATA / 'sim'


def _fetch(hf, args):
    """hf download, retried (it resumes partial files)."""
    for attempt in range(1, 6):
        if subprocess.run([hf, 'download', *args], stdout=subprocess.DEVNULL).returncode == 0:
            return
        print(f'(download interrupted, retry {attempt} of 5)', file=sys.stderr, flush=True)
        time.sleep(5)
    raise SystemExit(f'download failed: {" ".join(args)}')


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim fetch-models', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--repo', default=config.get('HACS_MODELS_REPO'), help='USER/NAME (default HACS_MODELS_REPO; needed)')
    a.add_argument('--prefix', default='data/dp')
    a.add_argument('--hf', default=os.environ.get('HF_CLI', 'hf'))
    args = a.parse_args(argv)
    if not args.repo:
        raise SystemExit('hacs sim fetch-models: HACS_MODELS_REPO is not set (configs/config.env) and no --repo given')
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    staging = DATA / '.download'
    print(f'== checkpoints from {args.repo}', flush=True)
    _fetch(args.hf, [args.repo, '--include', f'{args.prefix}/*', '--local-dir', str(staging)])
    source = staging / args.prefix
    for f in sorted(p for p in source.rglob('*') if p.is_file()):
        target = DATA / 'dp' / f.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(target))
    shutil.rmtree(staging, ignore_errors=True)
    bad = []
    for line in (DATA / 'policies' / 'SHA256SUMS').read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        path = DATA / name.strip()
        if not path.is_file() or _sha256(path) != digest:
            bad.append(name.strip())
    if bad:
        print('checksums: MISMATCH', *bad, '(delete them and run again)', sep='\n  ', file=sys.stderr)
        return 1
    print('checksums: ok')
    return 0
