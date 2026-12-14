"""Recompute the result tables of the submission's README from the logs (standard library only, any Python >= 3.8).

    python3 docs/tools/summarize_logs.py            # from the Submission folder
    python3 docs/tools/summarize_logs.py --per-task # also every task's row

Simulation (logs/sim/<method>/<benchmark>/<set>_<method>.jsonl, one JSON row per episode):
  success %   rows with "success": true
  contact %   rows with "obstacle_moving" > 0 (static sets: the arm touched the obstacle while the hand moved faster than
              1 cm/s; moving sets: the touching arm part moved toward the ball faster than 1 cm/s)
  p           exact two-sided McNemar test of HACS+HERMES against HACS+cuRobo success, paired by scene (k, seed)

Real FR3 (logs/real/<method>/<run>/episode_<k>.json): the Table V trial runs of the policy alone and HACS+HERMES (the
runs whose meta.json names "trained_checkpoint"), every episode. Success and hits are labelled by the operator, by hand,
at the end of each episode; in the episode files a success is "ended": "success" and a hit is "min_clearance_m" < 0.
"""
import argparse
import collections
import glob
import json
import os
from math import comb

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
METHODS = ('policy_only', 'pacs', 'hacs_curobo', 'hacs_hermes')
NAMES = {'policy_only': 'Policy alone', 'pacs': 'PACS', 'hacs_curobo': 'HACS+cuRobo', 'hacs_hermes': 'HACS+HERMES'}
TASKS = {
    'calvin': ['turn_off_lightbulb', 'turn_on_lightbulb', 'turn_off_led', 'turn_on_led', 'unstack_block',
               'place_in_drawer', 'lift_red_block_table', 'lift_red_block_slider', 'lift_pink_block_slider'],
    'isaac': ['can_tray', 'beaker_bowl', 'truck_crate', 'cube_bowl', 'stack_two', 'open_drawer', 'close_drawer',
              'stove_on'],
}


def mcnemar(b, c):
    """Exact two-sided McNemar p from the discordant pairs b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def rows(method, bench, task, moving):
    path = os.path.join(ROOT, 'logs', 'sim', method, bench,
                        f"{bench}_{task}{'_moving' if moving else ''}_{method}.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def pct(x, n):
    return f'{100 * x / n:.1f}'


def sim(per_task):
    total = {m: [0, 0, 0] for m in METHODS}
    tb = tc = 0
    print('Simulation: success % / contact or robot hits %   (p: HACS+HERMES vs HACS+cuRobo success)')
    print(f"{'scene set':26}{'episodes':>9}  " + ''.join(f'{NAMES[m]:>16}' for m in METHODS) + f"{'p':>9}")
    for bench in ('calvin', 'isaac'):
        for moving in (False, True):
            agg = {m: [0, 0, 0] for m in METHODS}
            sb = sc = 0
            for task in TASKS[bench]:
                data = {m: rows(m, bench, task, moving) for m in METHODS}
                cu = {(r['k'], r['seed']): r['success'] for r in data['hacs_curobo']}
                he = {(r['k'], r['seed']): r['success'] for r in data['hacs_hermes']}
                assert set(cu) == set(he), f'{bench} {task}: the two HACS runs are not on the same scenes'
                b = sum(1 for k in cu if he[k] and not cu[k])
                c = sum(1 for k in cu if cu[k] and not he[k])
                sb, sc = sb + b, sc + c
                line = []
                for m in METHODS:
                    s = sum(r['success'] for r in data[m])
                    h = sum(1 for r in data[m] if r['obstacle_moving'] > 0)
                    n = len(data[m])
                    agg[m][0] += s
                    agg[m][1] += h
                    agg[m][2] += n
                    line.append(f'{pct(s, n)}/{pct(h, n)}')
                if per_task:
                    print(f'  {task:24}{len(data["hacs_hermes"]):>9}  ' + ''.join(f'{x:>16}' for x in line)
                          + f'{fmt_p(mcnemar(b, c)):>9}')
            name = f"{'CALVIN' if bench == 'calvin' else 'Isaac Lab'}, {'moving' if moving else 'static'}"
            n = agg['hacs_hermes'][2]
            print(f'{name:26}{n:>9}  ' + ''.join(f'{pct(agg[m][0], agg[m][2]) + "/" + pct(agg[m][1], agg[m][2]):>16}'
                                              for m in METHODS) + f'{fmt_p(mcnemar(sb, sc)):>9}')
            for m in METHODS:
                for i in range(3):
                    total[m][i] += agg[m][i]
            tb, tc = tb + sb, tc + sc
    n = total['hacs_hermes'][2]
    print(f"{'All':26}{n:>9}  " + ''.join(f'{pct(total[m][0], total[m][2]) + "/" + pct(total[m][1], total[m][2]):>16}'
                                          for m in METHODS) + f'{fmt_p(mcnemar(tb, tc)):>9}')


def trial_episodes(method):
    """{task: [episode, ...]} of the Table V trial runs (their meta.json names "trained_checkpoint"), in the order they
    ran; one folder level (<run>/episode_<k>.json)."""
    out = collections.defaultdict(list)
    files = glob.glob(os.path.join(ROOT, 'logs', 'real', method, '*', 'episode_*.json'))
    files.sort(key=lambda p: (os.path.basename(os.path.dirname(p)), int(p.rsplit('_', 1)[1][:-5])))
    for path in files:
        with open(os.path.join(os.path.dirname(path), 'meta.json')) as f:
            meta = json.load(f)
        if 'trained_checkpoint' not in meta:
            continue
        with open(path) as f:
            out[meta['task'][len('real_'):]].append(json.load(f))
    return out


def real():
    alone, hacs = trial_episodes('policy_only'), trial_episodes('hacs_hermes')

    def score(eps):
        hit = [e.get('min_clearance_m') is not None and e['min_clearance_m'] < 0 for e in eps]
        ok = [e.get('ended') == 'success' for e in eps]
        return len(eps), sum(ok), sum(hit)

    print('\nReal FR3 trials (Table V, symbolic row: every episode of the trial runs)')
    print(f"{'task':58}{'alone N/S/H':>14}{'HACS+HERMES N/S/H':>20}")
    tot = [0] * 6
    for task in sorted(set(alone) | set(hacs)):
        a, h = score(alone[task]), score(hacs[task])
        print(f'{task:58}{"%d/%d/%d" % a:>14}{"%d/%d/%d" % h:>20}')
        tot = [x + y for x, y in zip(tot, a + h)]
    print(f"{'All':58}{'%d/%d/%d' % tuple(tot[:3]):>14}{'%d/%d/%d' % tuple(tot[3:]):>20}")
    print('N = episodes, S = successes, H = hits (both labelled by the operator)')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--per-task', action='store_true', help="also print every task's row (simulation)")
    args = a.parse_args()
    sim(args.per_task)
    real()


if __name__ == '__main__':
    main()
