"""The Isaac Lab tasks' obstacle scenes on one node (2026-11-24). The scenes are searched on episodes the policy is not
trained on: 80 scripted episodes per task of seeds 5000... (data/sim/isaac/scene_demos, hacs sim record-demos; the
training demonstrations are seeds 1000...); then per task (2026-11-23): its scripted demonstrations as paths
(hacs sim _demos-to-paths), the middle-strip placement search (hacs sim isaac-place: arm, 2.1 s cap, radii 1.5 / 2.5 /
3.5 cm, 3 cm from the objects), up to CANDIDATES candidate scenes (one per demonstration, spread over the sizes and
orientations: out/scenes_<task>.json), each verified with the scripted expert + motion planner (3 Isaac Lab processes,
hacs sim _isaac --verify; videos and results in out/verify_<task>/, the solved ones without contact in passed.json).
The motion planner is one hacs sim _mp-server for all of them. out = data/sim/isaac/out; progress: out/progress_scenes.txt.
Then hacs sim isaac-choose, and hacs sim scenes isaac-static.

usage: hacs sim isaac-search TASK [TASK ...] [--no-record]
"""
import argparse
import glob
import json
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from multiprocessing.connection import Client

import numpy as np

from hacs import config
from hacs.sim.files import DATA

OUT = DATA / 'isaac' / 'out'
CANDIDATES = 75
PLACE = ['arm', '2.1', '--radii', '1.5,2.5,3.5', '--strip', '-0.12,0.12', '--offsets', '2,4']


def candidates(task):
    """Up to CANDIDATES scenes from the search's valid placements (from the start on), one per demonstration, the sizes
    and orientations in turn -> out/scenes_<task>.json; a summary line."""
    O = OUT
    r = json.loads((O / f'search_{task}.json').read_text())
    lines = [' '.join(map(str, (task, 'search: demos with a valid placement', r['paths_with_valid'], '/', r['paths'], '| from the start on',
                                r['paths_with_valid_from_start'], '|', r['valid_from_start'], 'valid from the start')))]
    P = json.loads((O / f'placements_{task}_max2.1.json').read_text())
    seeds = np.load(O / f'paths_{task}.npz')['seeds']
    random.seed(0)
    by = {}
    for v in P:
        if v['from_start']:
            by.setdefault(v['episode'], []).append(v)
    cats = [(rr, vert) for rr in (0.035, 0.025, 0.015) for vert in (True, False)]
    S = []
    for i, e in enumerate(sorted(by)[:CANDIDATES]):
        want = cats[i % 6]
        pool = [x for x in by[e] if abs(x['r'] - want[0]) < 1e-6 and x['vertical'] == want[1]] or [x for x in by[e] if abs(x['r'] - want[0]) < 1e-6] or by[e]
        v = random.choice(pool)
        c, ax = np.array(v['centre']), np.array(v['axis'])
        S.append(dict(id=len(S), seed=int(seeds[e]), centre=c.round(4).tolist(), axis=ax.round(4).tolist(), r=v['r'], hl=v['hl'], carry=v['carry'], block_s=v['block_s']))
    (O / f'scenes_{task}.json').write_text(json.dumps(S))
    lines.append(' '.join(map(str, (len(S), 'candidate scenes | radius cm', sorted(Counter(round(100 * s['r'], 1) for s in S).items()),
                                    '| half-length cm', sorted(Counter(100 * s['hl'] for s in S).items()),
                                    '| vertical', sum(abs(s['axis'][2]) > 0.9 for s in S)))))
    return lines


def verified(task):
    """out/verify_<task>/passed.json: the scenes solved with no contact; a summary line."""
    O = OUT
    R = [json.loads(line) for f in glob.glob(str(O / f'verify_{task}/results_*.jsonl')) for line in open(f)]
    ok = [r for r in R if r['success'] and not r['contact']]
    (O / f'verify_{task}' / 'passed.json').write_text(json.dumps(sorted(r['scene'] for r in ok)))
    return ' '.join(map(str, (task, 'verified:', len(ok), 'of', len(R), 'scenes solved with no contact | by radius cm',
                              sorted(Counter(round(r['r_cm'], 1) for r in ok).items()), '| contact', sum(r['contact'] for r in R),
                              '| planner answers', dict(Counter(x['sent'] for r in R for x in r['log'] if x['sent'] != 'clear')),
                              '| peak joint speed', max((r['peak_joint_speed_rad_s'] for r in R), default=0))))


def place_task(task, address):
    """One task's search and verification (the motion planner at `address`); the lines of its report."""
    O = OUT
    report = []
    with open(O / f'demos_to_paths_{task}.log', 'w') as log:
        config.run('sim', ['-m', 'hacs', 'sim', '_demos-to-paths', task, '--demos', 'scene_demos'], stdout=log, stderr=subprocess.STDOUT)
    report += [x[:200] for x in (O / f'demos_to_paths_{task}.log').read_text().splitlines() if x.startswith('{')]
    argv, env, cwd = config.command('sim', ['-m', 'hacs', 'sim', 'isaac-place', task, *PLACE, '--out', str(O)])
    out = subprocess.run(argv, env=env, cwd=cwd, stdout=subprocess.PIPE, text=True).stdout
    (O / f'search_{task}.json').write_text(''.join(x + '\n' for x in out.splitlines() if x.startswith('{')))
    report += candidates(task)
    shutil.rmtree(O / f'verify_{task}', ignore_errors=True)
    shards = []
    for k in range(3):
        log = open(O / f'verify_{task}_{k}.log', 'w')
        shards.append((log, config.spawn('isaac', ['-m', 'hacs', 'sim', '_isaac', '--task', task, '--verify', str(O / f'scenes_{task}.json'),
                                                   '--shard', f'{k}/3', '--image', '200', '--out', str(O)],
                                         env={'MP_SERVER': address}, stdout=log, stderr=subprocess.STDOUT)))
    for log, process in shards:
        process.wait()
        log.close()
    report.append(verified(task))
    report.append(f"{time.strftime('%H:%M')} {task} done")
    return report


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim isaac-search', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('tasks', nargs='+')
    a.add_argument('--no-record', action='store_true', help='the scene demonstrations are already recorded')
    args = a.parse_args(argv)
    from .record_demos import record
    OUT.mkdir(parents=True, exist_ok=True)
    progress = OUT / 'progress_scenes.txt'

    def note(text):
        with open(progress, 'a') as f:
            f.write(text + '\n')
        print(text, flush=True)
    progress.write_text(f"{time.strftime('%H:%M')} start: {' '.join(args.tasks)}\n")
    if not args.no_record:
        record(args.tasks, episodes=80, envs=16, seed0=5000, demos='scene_demos')
    address = f'/tmp/hacs_isaac_mp_{os.getpid()}'
    mp_log = OUT / f'mp_server_{os.getpid()}.log'
    with open(mp_log, 'w') as log:
        server = config.spawn('sim', ['-m', 'hacs', 'sim', '_mp-server', address], stdout=log, stderr=subprocess.STDOUT)
    try:
        while not any(x.startswith('ready') for x in mp_log.read_text(errors='replace').splitlines()):
            if server.poll() is not None:
                raise SystemExit(f'hacs sim _mp-server ended (exit {server.returncode}): {mp_log}')
            time.sleep(5)
        for task in args.tasks:
            lines = place_task(task, address)
            (OUT / f'place_{task}.txt').write_text('\n'.join(lines) + '\n')
            note(f"{time.strftime('%H:%M')} " + ' '.join(x[:240] for x in lines if 'search:' in x or 'verified:' in x))
    finally:
        try:
            Client(address, family='AF_UNIX', authkey=b'hacs-isaac').send(('close', None))
        except OSError:
            server.terminate()
        server.wait()
    note(f"{time.strftime('%H:%M')} scenes done")
