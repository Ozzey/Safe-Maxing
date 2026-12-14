"""Where the simulation's data lives, and small helpers shared by the commands.

DATA (data/sim/) holds SCENES (data/sim/scenes/: every benchmark's obstacle and start information in one place, CALVIN's
and Isaac Lab's):
  <tag>.jsonl         a scene set: one row per scene (its scene plan, reset seed, whether it is clean); MAIN.json names the
                      sets of the main results (main_sets)
  hand_paths/         the policy alone's hand paths the moving sets were built from (hacs sim scenes moving)
  isaac_chosen/       the chosen verified Isaac Lab obstacle scenes (hacs sim scenes isaac-static)
and policies/ (POLICIES.json: the evaluated checkpoints by name), dp/ (training configs and trained policies), isaac/ (the
Isaac Lab demonstrations and scene searches). RESULTS (results/sim/) holds the evaluation rows: <out>/<scenes>_<run>.jsonl
(one row per episode) and _summary.json, and <out>/meta.json (record_meta: what each run is).
"""
import datetime
import json
import subprocess
from pathlib import Path

import numpy as np

from hacs import config

DATA = config.DATA / 'sim'
SCENES = DATA / 'scenes'
RESULTS = config.RESULTS / 'sim'


def main_sets():
    """The scene sets of the main results (data/sim/scenes/MAIN.json: per benchmark and task its 'static', 'none' and
    'moving' (one crossing of the arm's path, 2026-11-25) set)."""
    main = json.loads((SCENES / 'MAIN.json').read_text())
    return {s for bench, tasks in main.items() if not bench.startswith('_') for e in tasks.values()
            for s in (e.get('static'), e.get('none'), e.get('moving')) if s}


BENCHMARK_PREFIXES = ('calvin_', 'isaac_')     # (scene sets of the two benchmarks)


def load_scenes(tags, kinds=None):
    """The scenes of the scene sets `tags` in which the scripted episode was clean (solved, no violation), as
    dict(seed, kind, scene, index) in recorded order; index = the scene's place among the clean scenes of its set (an
    evaluation's reset seed is seed0 + index: the same whichever kinds are selected); `kinds`: only these scene kinds."""
    out = []
    for tag in tags:
        clean = [r for r in map(json.loads, (SCENES / f'{tag}.jsonl').read_text().splitlines()) if r.get('clean')]
        out += [dict(seed=r['seed'], kind=r['kind'], scene=r['scene'], index=j) for j, r in enumerate(clean)
                if kinds is None or r['kind'] in kinds]
    return out


def record_meta(out, table):
    """Adds a finished run (its summary `table`) to <out>/meta.json: run -> what it is (method, policy, scenes, settings),
    its headline numbers, when and at which commit it was made."""
    path = Path(out) / 'meta.json'
    meta = json.loads(path.read_text()) if path.exists() else dict(task=table.get('task'), runs={})
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=config.HOME, capture_output=True, text=True).stdout.strip()
        # the code's files that differ from that commit (a run from a changed tree is not the commit's: 2026-12-11)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'hacs', 'hermes'], cwd=config.HOME, capture_output=True,
                               text=True).stdout.splitlines()
    except OSError:
        commit, dirty = None, None
    keep = ('method', 'options', 'policy', 'inputs', 'scenes', 'kinds', 'seed0', 'seconds', 'spec', 'planner', 'planning_clearance',
            'detour_pose_tolerance', 'detour_waypoint_rad', 'episodes', 'success', 'median_time_s', 'any_violation')
    meta['runs'][f"{table['scenes']}_{table['run']}"] = dict({k: table.get(k) for k in keep},
                                                           date=table.get('date') or datetime.date.today().isoformat(),
                                                           commit=table.get('commit') or commit,
                                                           changed=table.get('changed') if 'changed' in table else dirty)
    meta['runs'] = dict(sorted(meta['runs'].items()))
    path.write_text(json.dumps(meta, indent=1) + '\n')


def jsonable(x):
    """x with numpy values turned into plain Python ones and non-finite floats into None (for json.dumps)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x
