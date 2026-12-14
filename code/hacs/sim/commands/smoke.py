"""A quick check that everything runs (about 15 minutes): 2 scenes of one task per benchmark, the three methods, with a
static obstacle and the moving ball, into a scratch folder (hacs sim reproduce); then Isaac Lab's environment checks
(hacs sim check isaac).

usage: hacs sim smoke [dp]
"""
import argparse
import json
import tempfile
from pathlib import Path

from hacs import config


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim smoke', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('policy', nargs='?', default='dp', choices=('dp',))
    args = a.parse_args(argv)
    from .reproduce import main as reproduce
    root = config.RESULTS / 'sim'
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='smoke.', dir=root))
    for b, task in (('calvin', 'turn_on_led'), ('isaac', 'can_tray')):
        reproduce([b, args.policy, '--tasks', task, '--shard', '0/25', '--out', str(out / b),
                   '--method', 'hacs', 'native', 'pacs', '--sets', 'static', 'moving'])
    with open(out / 'check_isaac.log', 'w') as log:
        config.run('sim', ['-m', 'hacs', 'sim', 'check', 'isaac', 'can_tray'], stdout=log, stderr=log)
    for line in (out / 'check_isaac.log').read_text().splitlines():
        if line.startswith(('PASS', 'FAIL')):
            print(line[:70])
    print('rows:')
    for f in sorted(out.glob('*/*.jsonl')):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        print(' ', f.relative_to(out), len(rows), 'episodes, success', sum(r['success'] for r in rows))
    bad = []
    for f in sorted(out.glob('*/progress.txt')):
        lines = f.read_text().splitlines()
        if not any('exit 0' in x for x in lines):
            bad.append(str(f))
        for x in lines:
            if 'exit 0' not in x:
                print(x)
    for f in bad:
        print(f)
    print(f'scratch folder: {out} (delete when done)')
