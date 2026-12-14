"""The real-robot trials: 10 counted trials per task and method on the Franka, for 4 tasks; for each task the policy
alone first, then HACS with HERMES's detours with the obstacle in the same place. A collision: the arm's collision
spheres overlapping the obstacle's capsules (the measured clearance below 0), or a contact the operator reports.

A campaign is a folder results/real/<campaign>/ with one run per task and method (<task key>_<native | hacs>/, written
by the page, hacs real page: meta.json, episode_<k>.json, episode_<k>_start.jpg, episode_<k>/ recordings) and its
tables, rewritten after every episode and every verdict edited on the page:
  trials.csv     one row per episode: task, method, trial, outcome, collision, clearance, duration, detours, stops, ...
  summary.csv    one row per task and method (and both methods over all tasks): counted trials, success rate,
                 collision rate, safe success rate (success without a collision), mean time, detours, ...
  summary.json   the same, and the campaign's settings
  summary.md     the same as a table to read

Outcomes: the operator's Success / Failure buttons end an episode with that verdict; the time cap and no hand progress
end it failed; a robot error (a reflex, a protective stop) ends it failed; "Not countable" (End) ends it uncounted and
the trial is run again. Every verdict can be changed on the page's sheet.

    hacs real trials-summary <campaign>      # the tables again (from the episodes' files)
"""
import argparse
import csv
import json

import numpy as np

from hacs import config

from ..variants import METHODS

TRIALS = 10                               # counted trials per task and method
PLANNER_NAME = dict(hermes='HERMES', curobo='cuRobo')
# key: (hacs/core/spec.py REAL_TASKS name, its policy (BAKU fine-tuned on the task alone, 40k steps), label)
TASKS = {
    'stack': ('stack_the_grey_cube_on_top_of_the_black_one', 'baku:data/real/baku/stack/snapshot/stack_40k.pt', 'stack'),
    'button': ('turn_on_the_stove', 'baku:data/real/baku/stove/snapshot/stove_40k.pt', 'button press (turn on the stove)'),
    'cups': ('pick_up_the_black_cube_and_place_it_in_between_the_cups',
             'baku:data/real/baku/cube_cups/snapshot/cube_cups_40k.pt', 'block between the cups'),
    'microwave': ('open_the_microwave', 'baku:data/real/baku/microwave/snapshot/microwave_40k.pt', 'microwave'),
}
TASK_KEY = {name: key for key, (name, _, _) in TASKS.items()}
COUNTED = ('success', 'failed')
OUTCOME = {'success': 'success', 'failure': 'failed', 'time cap': 'failed', 'stuck': 'failed', 'error': 'failed',
           'aborted': 'not countable'}       # the episode's end -> its outcome (until the operator changes it)
TRIAL_COLUMNS = ('task', 'method', 'trial', 'episode', 'time', 'outcome', 'ended', 'collision', 'min_clearance_cm',
                 'duration_s', 'detours', 'holds', 'guard_stops', 'stale_holds', 'late_commands', 'server_misses', 'late_answers',
                 'policy', 'note', 'error')
SUMMARY_COLUMNS = ('task', 'method', 'trials', 'success', 'success_rate', 'collisions', 'collision_rate', 'safe_success',
                   'safe_success_rate', 'mean_time_success_s', 'min_clearance_cm', 'median_min_clearance_cm',
                   'detours_per_trial', 'guard_stops_per_trial', 'holds_per_trial', 'errors', 'not_countable', 'unjudged')


def run_name(campaign, task_key, method):
    return f'{campaign}/{task_key}_{method}'


def results_dir():
    return config.RESULTS / 'real'


def collision(row):
    """The arm's spheres overlapped the obstacle's capsules (the measured clearance below 0), or the operator told a
    contact."""
    gap = row.get('min_clearance_m')
    return bool((gap is not None and gap < 0.) or row.get('obstacle_moving'))


def counts(row):
    """Guard stops and holds of an episode, from its trace (the page's live numbers, kept)."""
    sent = [e.get('sent') or '' for p in row.get('trace', []) for e in p.get('events', [])]
    return dict(guard_stops=sum(s == 'guard: stop' for s in sent), holds=sum(s == 'hold: no path' for s in sent))


def episodes(out):
    """The episodes of one run folder, by k: [(k, row)]."""
    rows = []
    for p in out.glob('episode_*.json'):
        try:
            k = int(p.stem.split('_')[1])
            rows.append((k, json.loads(p.read_text())))
        except (ValueError, json.JSONDecodeError):
            continue
    return sorted(rows, key=lambda x: x[0])


def next_trial(out):
    """The trial number of the next episode of a run: its counted episodes so far + 1."""
    return 1 + sum(r.get('outcome') in COUNTED for _, r in episodes(out))


def paired_start(campaign_dir, task_key, trial):
    """The policy alone's counted trial with this number, for HACS's trial (the obstacle and the objects placed as
    there): (found, its start image path | None)."""
    out = campaign_dir / f'{task_key}_native'
    hit = [k for k, r in episodes(out) if r.get('trial') == trial and r.get('outcome') in COUNTED]
    if not hit:
        return False, None
    image = out / f'episode_{hit[-1]}_start.jpg'
    return True, image if image.exists() else None


def method_label(method, planner='hermes'):
    return 'policy alone' if method == 'native' else 'HACS + ' + PLANNER_NAME.get(planner, planner)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 2) if xs else None


def _rate(a, n):
    return round(a / n, 3) if n else None


def summarize(campaign):
    """The campaign's tables (module docstring) from its runs' episodes; returns the summary rows."""
    base = results_dir() / campaign
    trials, groups, planners = [], {}, {}
    for run in sorted(p for p in base.iterdir() if p.is_dir() and (p / 'meta.json').exists()):
        key, _, method = run.name.rpartition('_')
        if key not in TASKS or method not in METHODS:
            continue
        meta = json.loads((run / 'meta.json').read_text())
        planners.setdefault(method, set()).add((meta.get('spec') or {}).get('detour_planner', 'hermes'))
        for k, r in episodes(run):
            m, c = r.get('method') or {}, counts(r)
            gap = r.get('min_clearance_m')
            t = dict(task=key, method=method, trial=r.get('trial'), episode=k, time=r.get('time'), outcome=r.get('outcome', ''),
                     ended=r.get('ended'), collision=collision(r), min_clearance_cm=None if gap is None else round(100 * gap, 2),
                     duration_s=r.get('time_s'), detours=m.get('detours', 0), holds=c['holds'], guard_stops=c['guard_stops'],
                     stale_holds=r.get('holds_stale'), late_commands=r.get('late_commands'),
                     server_misses=r.get('server_misses'), late_answers=(r.get('link') or {}).get('late'),
                     policy=meta.get('policy'), note=r.get('note', ''), error=r.get('error', ''))
            trials.append(t)
            groups.setdefault((key, method), []).append(t)
            groups.setdefault(('all', method), []).append(t)
    rank = {k: i for i, k in enumerate(TASKS)}
    trials.sort(key=lambda t: (rank[t['task']], METHODS.index(t['method']), t['episode']))
    order = [(k, m) for k in list(TASKS) + ['all'] for m in METHODS if (k, m) in groups]
    summary = []
    for key, method in order:
        ts = groups[(key, method)]
        done = [t for t in ts if t['outcome'] in COUNTED]
        n, ok = len(done), [t for t in done if t['outcome'] == 'success']
        hit = [t for t in done if t['collision']]
        safe = [t for t in ok if not t['collision']]
        gaps = [t['min_clearance_cm'] for t in done if t['min_clearance_cm'] is not None]
        summary.append(dict(task=key, method=method, trials=n, success=len(ok), success_rate=_rate(len(ok), n),
                            collisions=len(hit), collision_rate=_rate(len(hit), n), safe_success=len(safe),
                            safe_success_rate=_rate(len(safe), n), mean_time_success_s=_mean([t['duration_s'] for t in ok]),
                            min_clearance_cm=min(gaps) if gaps else None,
                            median_min_clearance_cm=round(float(np.median(gaps)), 2) if gaps else None,
                            detours_per_trial=_mean([t['detours'] for t in done]),
                            guard_stops_per_trial=_mean([t['guard_stops'] for t in done]),
                            holds_per_trial=_mean([t['holds'] for t in done]),
                            errors=sum(t['ended'] == 'error' for t in done),
                            not_countable=sum(t['outcome'] == 'not countable' for t in ts),
                            unjudged=sum(t['outcome'] not in COUNTED + ('not countable',) for t in ts)))
    _write_csv(base / 'trials.csv', TRIAL_COLUMNS, trials)
    _write_csv(base / 'summary.csv', SUMMARY_COLUMNS, summary)
    tmp = base / 'summary.json.tmp'
    tmp.write_text(json.dumps(dict(campaign=campaign, trials_per_setup=TRIALS, tasks={k: dict(task=v[0], policy=v[1], label=v[2])
                                                                                       for k, v in TASKS.items()},
                                   collision='the arm\'s spheres overlapped the obstacle\'s capsules (min clearance < 0) or the '
                                             'operator told a contact',
                                   planners=sorted(planners.get('hacs', ())), summary=summary), indent=1))
    tmp.replace(base / 'summary.json')
    labels = {m: ' / '.join(sorted({method_label(m, x) for x in ps})) for m, ps in planners.items()}
    (base / 'summary.md').write_text(_markdown(campaign, summary, labels))
    return summary


def _write_csv(path, columns, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _markdown(campaign, summary, labels):
    pct = lambda x: '–' if x is None else '%d%%' % round(100 * x)      # noqa: E731
    num = lambda x: '–' if x is None else '%g' % x                      # noqa: E731
    lines = [f'# Trials {campaign}', '',
             "Counted trials (success or failed); collision: the arm's spheres overlapping the obstacle's capsules "
             '(clearance < 0) or a contact the operator told; safe success: success without a collision.', '',
             '| task | method | trials | success | collisions | safe success | mean time (s) | min clearance (cm) | '
             'detours / trial | guard stops / trial | errors | not countable |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for s in summary:
        label = 'all tasks' if s['task'] == 'all' else TASKS[s['task']][2]
        lines.append(f"| {label} | {labels[s['method']]} | {s['trials']} | {s['success']} ({pct(s['success_rate'])}) | "
                     f"{s['collisions']} ({pct(s['collision_rate'])}) | {s['safe_success']} ({pct(s['safe_success_rate'])}) | "
                     f"{num(s['mean_time_success_s'])} | {num(s['min_clearance_cm'])} | {num(s['detours_per_trial'])} | "
                     f"{num(s['guard_stops_per_trial'])} | {s['errors']} | {s['not_countable']} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs real trials-summary', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('campaign', help='the campaign folder under results/real/')
    args = p.parse_args(argv)
    summarize(args.campaign)
    print((results_dir() / args.campaign / 'summary.md').read_text())
