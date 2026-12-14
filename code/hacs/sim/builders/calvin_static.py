"""Static-obstacle scenes on CALVIN's tasks (task_D_D, hacs/sim/calvin_env.py), tested on CALVIN's language-annotated
segments (about 2 s of recorded play each).

Per segment and phase (from CALVIN's gripper commands: the reach until the gripper first closes; for the tasks that carry
a block, lift / place / stack / unstack, also the carry until it opens again; pushing, sliding, switching and pressing are
contact motions the hand cannot leave, so only their reach counts), a capsule across the hand's way at a point of the
phase's hand path appears when the phase starts and then stays. Valid when: clear of the arm by the detour's clearance and of CALVIN's scene
(table, drawer, slider, switches, blocks; at the phase's start and end) by SCENE_CLEAR; the demonstrated arm runs into it;
the segment has configurations before and after the block that keep the detour's clearance; cuRobo finds a path between
them; and that path, as the detour sends it, gets through PACS's shield (open loop, the obstacle measured for WARM_S
first). Arm and hand only (nothing held is modelled).
1. Search (default): the segments of the tasks in both splits (--splits; the first --segments of each, 0 = all), per
   segment and phase the placements WHERE x SIZES, or (--random N) N random ones: a random point of the phase's hand path
   (RANDOM_ALONG of its length), moved by up to RANDOM_OFFSET sideways and up or down, a random radius and half-length
   within SIZES' ranges. Writes <out>/<split>/<task>.json and <out>/examples.png (up to 2 valid placements per task: the
   demonstration running into it, the arm halfway along the path around it).
2. --grow N: N candidate placements per task, from the search's valid reach placements in <out> re-tested under the current
   setup, then grown from them (see grow()): data/sim/scenes/calvin_<task>_cand.jsonl (one static scene per placement, the
   capsule there from the episode's start, with its planned path: the frames it replaces and cuRobo's joint path) and
   data/sim/scenes/calvin_<task>_none.jsonl (every segment's start, no obstacle); <out>/<task>_grown.json.
3. A scene is valid when its planned demonstration (the recorded one with the blocked stretch replaced by that path,
   hacs/sim/demo_policy.py) completes the task with no contact through PACS's shield alone:
     hacs sim eval calvin_<task>_cand --task calvin_<task> --seed0 scene --seconds 15 --not-main --run planned pacs-ssm planned
       --out <out>/valid/calvin_<task>
   --select N: the first N valid ones, round-robin over the segments, as data/sim/scenes/calvin_<task>.jsonl.
usage: hacs sim scenes calvin-static [--tasks all|a,b,...] [--splits training,validation] [--segments N] [--random N]
       [--grow N | --select N] [--out RESULTS/sim/calvin_static]   (--tasks: CALVIN's names; default hacs/core/spec.py CALVIN_TASKS)
How spec.py's CALVIN_TASKS and their scenes were made:
  --tasks all --splits training --segments 50 --out <out>/screen      11 of the 34 tasks have a valid one
  --tasks <those 11> --random 20                         the 8 with the most valid reaches: CALVIN_TASKS
  --grow 100, the validation of step 3, --select 50      their scene sets
--recheck N: the first N scenes of each task's set through the same test with the current shield (counts in
<out>/recheck/<task>.json).
"""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw

from hacs.core.baselines import PACS
from hacs.sim.calvin_env import AXIS_EULER, DATASET
from hacs.core.curobo_arm import CuroboArm
from hacs.core.detour import Geometry, _segment_distance
from hacs.sim.files import RESULTS, SCENES
from hacs.sim.environment import make_environment
from hacs.core.spec import CALVIN_TASKS, Spec

SIZES = {'Can size': (0.045, 0.11), 'small': (0.0275, 0.055)}    # (radius, half-length) m of the capsule
WHERE = (0.35, 0.5, 0.65)          # along the phase's hand path
SCENE_CLEAR = 0.03                 # m, from the scene's objects (and the table)
BLOCK_FRAMES = (6, 42)             # 30 Hz frames (0.2-1.4 s) the arm is in the capsule, first to last (--no-shield)
SHIELD_S = 10.                     # s of shield time for the path
WARM_S = 0.5                       # s the shield measures the obstacle with the arm at rest before the path is sent
REACHED = 0.01                     # rad, every joint, at rest
DT = 0.002                         # s, the shield's sample time


def write(path, head, valid):
    """The counts on one line, then one line per valid placement (without the path's halfway configuration and the
    frames, used for the pictures)."""
    rows = [json.dumps({k: v for k, v in x.items() if k not in ('path_mid', 'frame_hit', 'frame_start')}) for x in valid]
    path.write_text(json.dumps(head)[:-1] + ', "valid": [' + ('\n  ' + ',\n  '.join(rows) + '\n' if rows else '') + ']}\n')


ALL_TASKS = ('close_drawer', 'open_drawer', 'move_slider_left', 'move_slider_right', 'turn_on_lightbulb',   # task_D_D's 34
             'turn_off_lightbulb', 'turn_on_led', 'turn_off_led', 'push_into_drawer', 'place_in_drawer', 'place_in_slider',
             'stack_block', 'unstack_block') + tuple(f'{verb}_{colour}_block_{where}' for verb, where in
             (('lift', 'table'), ('lift', 'slider'), ('lift', 'drawer'), ('push', 'left'), ('push', 'right'),
              ('rotate', 'left'), ('rotate', 'right')) for colour in ('red', 'blue', 'pink'))
CARRY = ('lift_', 'place_in_', 'stack_block', 'unstack_block')
RANDOM_ALONG = (0.25, 0.75)
RANDOM_OFFSET = 0.02              # m
SEED0 = {'training': 70000, 'validation': 80000}


def segments(split, task):
    """The (first, last) frames of the task's language-annotated segments in the split."""
    ann = _annotations(split)
    return [(int(a), int(b)) for (a, b), t in zip(ann['info']['indx'], ann['language']['task']) if t == task]


@functools.lru_cache(maxsize=None)
def _annotations(split):
    return np.load(DATASET / f'{split}/lang_annotations/auto_lang_ann.npy', allow_pickle=True).item()


def start(task, split, f0):
    """The scene of an episode from frame f0 of the split."""
    e = np.load(DATASET / f'{split}/episode_{f0:07d}.npz')
    return dict(kind='calvin', task=task, robot_obs=e['robot_obs'].tolist(), scene_obs=e['scene_obs'].tolist())


def phases(task, grip):
    """{phase: (first, last) frame}: CALVIN's gripper action is -1 closed, 1 open."""
    closed = grip < 0
    on = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    n = len(grip) - 1
    reach_end = int(on[0]) if len(on) else n
    out = {'reach': (0, reach_end)}
    if len(on) and task.startswith(CARRY):
        off = np.flatnonzero(~closed[1:] & closed[:-1]) + 1
        out['carry'] = (int(on[0]), int(min([t for t in off if t > on[0]], default=n)))
    return out


GROW_SHIFT = 0.03                  # m: a grown placement moves by up to this along each axis
GROW_SCALE = (0.8, 1.25)           # and its radius and half-length scale by this (within SIZES' ranges)


def grow(task, args, test):
    """--grow N: the valid reach placements of the task's search (<out>/<split>/<task>.json), then, if fewer than N, new ones
    made from them (a valid one of the segment with the fewest so far, moved by up to GROW_SHIFT and resized by GROW_SCALE,
    tested again) until N are valid or 50 N have been tried. All of them as data/sim/scenes/calvin_<task>.jsonl, round-robin
    over the segments (the first N scenes cover as many segments as there are), and every segment's start without an
    obstacle as data/sim/scenes/calvin_<task>_none.jsonl."""
    seeds = []
    for split in args.splits:
        f = args.out / split / f'{task}.json'
        if f.exists():
            seeds += [x for x in json.loads(f.read_text())['valid'] if x['phase'] == 'reach']
    counts = dict(candidates=0, clear=0, blocks=0, endpoints=0, path=0, shield=0)
    retested = []                                      # the seeds under the current setup (their records carry the path)
    for x in seeds:
        f0, f1 = x['frames']
        y = test(task, x['split'], x['segment'], f0, f1, 'reach', x['appears'], phase_end(x), np.asarray(x['pos'], float),
                 x['axis'], x['radius'], x['half_length'], x.get('size', 'seed'), x['where'], counts)
        if y is not None:
            retested.append(y)
    seeds = retested
    valid = list(seeds)
    lo, hi = np.min(list(SIZES.values()), axis=0), np.max(list(SIZES.values()), axis=0)
    rng = np.random.default_rng(90000 + ALL_TASKS.index(task))
    per_segment = {}
    for x in valid:
        key = (x['split'], x['segment'])
        per_segment[key] = per_segment.get(key, 0) + 1
    while seeds and len(valid) < args.grow and counts['candidates'] < 50 * args.grow:
        fewest = min(per_segment.values())                            # spread over the segments: the least covered first
        keys = [k for k, n in per_segment.items() if n == fewest]
        key = keys[rng.integers(len(keys))]
        pool = [x for x in seeds if (x['split'], x['segment']) == key]
        x = pool[rng.integers(len(pool))]
        f0, f1 = x['frames']
        ctr = np.asarray(x['pos']) + rng.uniform(-GROW_SHIFT, GROW_SHIFT, 3)
        r, hl = np.clip(np.array([x['radius'], x['half_length']]) * rng.uniform(*GROW_SCALE, 2), lo, hi)
        y = test(task, x['split'], x['segment'], f0, f1, 'reach', x['appears'], phase_end(x), ctr, x['axis'], r, hl, 'grown',
                 x['where'], counts)
        if y is not None:
            valid.append(y)
            per_segment[key] += 1
        elif counts['candidates'] % 20 == 0:                          # a segment that keeps failing: let the others go first
            per_segment[key] += 1
    by_segment = {}
    for x in valid:
        by_segment.setdefault((x['split'], x['segment']), []).append(x)
    order = [lst[i] for i in range(max(map(len, by_segment.values()), default=0)) for lst in by_segment.values() if i < len(lst)]
    lines = [json.dumps(dict(seed=95000 + n, kind='static', clean=True, split=x['split'], segment=x['segment'], frames=x['frames'],
                             scene=[start(task, x['split'], x['frames'][0]),
                                    dict(kind='static', pos=x['pos'], axis=x['axis'], size=[x['radius'], x['half_length']])],
                             plan=dict(start=x['start'], goal=x['goal'], path=x['path'])))
             for n, x in enumerate(order)]
    (SCENES / f'calvin_{task}_cand.jsonl').write_text('\n'.join(lines) + '\n' if lines else '')
    lines = [json.dumps(dict(seed=SEED0[split] + 50000 + n, kind='none', clean=True, split=split, segment=n, frames=[f0, f1],
                             scene=[start(task, split, f0)])) for split in args.splits for n, (f0, f1) in enumerate(segments(split, task))]
    (SCENES / f'calvin_{task}_none.jsonl').write_text('\n'.join(lines) + '\n')
    write(args.out / f'{task}_grown.json', dict(task=task, seeds=len(seeds), counts=counts), valid[len(seeds):])
    print(f'{task:24s} {len(valid)} valid ({len(seeds)} found before, {len(valid) - len(seeds)} grown of {counts["candidates"]} tried; '
          f'{len(by_segment)} segments)', flush=True)


def select(task, args):
    """--select N: the candidates (data/sim/scenes/calvin_<task>_cand.jsonl) whose planned demonstration completed the task with no
    contact through PACS's shield (hacs sim eval ... --not-main --run planned pacs-ssm planned, rows in
    <out>/valid/calvin_<task>/calvin_<task>_cand_planned.jsonl), the first N round-robin over the segments, as the scene set
    data/sim/scenes/calvin_<task>.jsonl (their seeds kept: the validation's episodes are the scene set's)."""
    cand = [json.loads(x) for x in (SCENES / f'calvin_{task}_cand.jsonl').read_text().splitlines()]
    runs = args.out / 'valid' / f'calvin_{task}' / f'calvin_{task}_cand_planned.jsonl'
    ok = {r['seed'] for r in map(json.loads, runs.read_text().splitlines()) if r['success'] and not r['violations']}
    by_segment = {}
    for c in cand:
        if c['seed'] in ok:
            by_segment.setdefault((c['split'], c['segment']), []).append(c)
    order = [lst[i] for i in range(max(map(len, by_segment.values()), default=0)) for lst in by_segment.values() if i < len(lst)]
    keep = order[:args.select]
    (SCENES / f'calvin_{task}.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in keep))
    print(f'{task:24s} {len(ok)} of {len(cand)} candidates solved by the planned demonstration through PACS\'s shield; '
          f'{len(keep)} kept ({len(by_segment)} segments)', flush=True)


def phase_end(x):
    """The last frame of a placement's reach (CALVIN's gripper closes first; the segment's end otherwise)."""
    return _reach_end(x['task'], x['split'], *x['frames'])


@functools.lru_cache(maxsize=None)
def _reach_end(task, split, f0, f1):
    grip = np.array([np.load(DATASET / f'{split}/episode_{i:07d}.npz')['robot_obs'][14] for i in range(f0, f1 + 1)])
    return phases(task, grip)['reach'][1]


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim scenes calvin-static', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--tasks', default=','.join(CALVIN_TASKS))
    a.add_argument('--splits', default='training,validation')
    a.add_argument('--segments', type=int, default=0)
    a.add_argument('--random', type=int, default=0)
    a.add_argument('--grow', type=int, default=0)
    a.add_argument('--recheck', type=int, default=0)
    a.add_argument('--select', type=int, default=0)
    a.add_argument('--no-shield', action='store_true', help="skip the PACS-shield test of the path (2026-11-20: scenes "
                   "independent of any method; the screen of all 34 tasks for the 10-task set)")
    a.add_argument('--clearance', type=float, default=None,
                   help='m: hacs/core/spec.py planning_clearance (start, path ends, path); default: the task spec\'s')
    a.add_argument('--out', type=Path, default=RESULTS / 'calvin_static')
    args = a.parse_args(argv)
    args.splits = args.splits.split(',')
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = ALL_TASKS if args.tasks == 'all' else args.tasks.split(',')
    spec = Spec.for_task(f'calvin_{CALVIN_TASKS[0]}')                      # (any of CALVIN's tasks: a scene names its own)
    if args.clearance is not None:
        spec = Spec.for_task(spec.task, planning_clearance=args.clearance)
    env = make_environment(spec)
    spheres = Geometry(env).spheres
    cu = CuroboArm(env.robot_model)
    pacs = PACS(env, mode='SSM')
    sim, cid = env.sim, env.cid
    clear = rest = float(env.spec_.planning_clearance)            # the detour's clearance (hacs/core/spec.py), from the shield's arm
    scene_bodies = [b for b in range(p.getNumBodies(physicsClientId=cid)) if b not in (env.uid,)]
    probe = {}

    def capsule(r, hl, ctr, axis):
        """A collision-only capsule in CALVIN's simulation (one per size), placed; for the clearance queries."""
        if (r, hl) not in probe:
            shape = p.createCollisionShape(p.GEOM_CAPSULE, radius=r, height=2 * hl, physicsClientId=cid)
            probe[(r, hl)] = p.createMultiBody(0., shape, -1, (0., 0., -10.), physicsClientId=cid)
        body = probe[(r, hl)]
        p.resetBasePositionAndOrientation(body, ctr, p.getQuaternionFromEuler(AXIS_EULER[axis]), physicsClientId=cid)
        p.performCollisionDetection(physicsClientId=cid)
        return body

    def scene_gap(frame, body):
        sim.reset(robot_obs=frame['robot_obs'], scene_obs=frame['scene_obs'])
        p.performCollisionDetection(physicsClientId=cid)
        gaps = [c[8] for b in scene_bodies if b not in probe.values()
                for c in p.getClosestPoints(body, b, SCENE_CLEAR, physicsClientId=cid)]
        return min(gaps, default=np.inf)

    def gaps(centres, a_, b_, r):
        """Arm-sphere surface to capsule surface per frame; centres: (T, S, 3) sphere centres of the frames."""
        return np.array([(_segment_distance(c, a_[None], b_[None])[:, 0] - spheres.radius).min() - r for c in centres])

    def through_shield(task, frame, ctr, axis, size, path):
        env.set_scene([dict(kind='calvin', task=task, robot_obs=frame['robot_obs'].tolist(), scene_obs=frame['scene_obs'].tolist()),
                       dict(kind='static', pos=ctr.tolist(), axis=int(axis), size=list(size))])
        env.reset(0)
        pacs.prepare(env)
        sh, t = pacs.shield, env.clock
        for _ in range(int(WARM_S / DT)):
            sh.humanMeasurement(pacs._points(env, t), t)
            sh.step(t)
            t += DT
        wp = np.asarray(path) + pacs.offset
        sh.newLongTermTrajectoryFromWaypoints(wp.tolist())
        for k in range(int(SHIELD_S / DT)):
            sh.humanMeasurement(pacs._points(env, t), t)
            mo = sh.step(t)
            if np.abs(np.asarray(mo.getAngle()) - wp[-1]).max() < REACHED and np.abs(mo.getVelocity()).max() < 1e-3:
                return round(k * DT, 3)
            t += DT
        return None

    cache = {}

    def segment(split, f0, f1):
        """Frames, joint angles (with fingers), hand path and sphere centres of a recorded segment (cached)."""
        if (split, f0) not in cache:
            frames = [np.load(DATASET / f'{split}/episode_{i:07d}.npz') for i in range(f0, f1 + 1)]
            frames = [dict(robot_obs=f['robot_obs'], scene_obs=f['scene_obs']) for f in frames]
            ro = np.array([f['robot_obs'] for f in frames])
            q9 = np.c_[ro[:, 7:14], ro[:, 6:7] / 2, ro[:, 6:7] / 2]   # (CALVIN records the opening; each finger half)
            cache.clear()
            cache[(split, f0)] = (frames, ro, q9, ro[:, :3], np.array([spheres.centres(q) for q in q9]))
        return cache[(split, f0)]

    def test(task, split, s, f0, f1, phase, p0, p1, ctr, axis, r, hl, label, w, c):
        """The five tests of one placement; counts the stages passed in c; the placement's record if it is valid."""
        frames, ro, q9, hand, centres = segment(split, f0, f1)
        c['candidates'] += 1
        u = np.zeros(3)
        u[axis] = hl
        a_, b_ = ctr - u, ctr + u
        if gaps(centres[p0:p0 + 1], a_, b_, r)[0] < rest:
            return None
        body = capsule(r, hl, ctr, axis)
        if min(scene_gap(frames[p0], body), scene_gap(frames[p1], body)) < SCENE_CLEAR:
            return None
        c['clear'] += 1
        g = gaps(centres[p0:p1 + 1], a_, b_, r)
        hit = np.flatnonzero(g < 0.)
        if not len(hit):
            return None
        c['blocks'] += 1
        if args.no_shield and not BLOCK_FRAMES[0] <= int(hit[-1] - hit[0]) + 1 <= BLOCK_FRAMES[1]:
            return None                               # (--no-shield: blocked 0.2-1.4 s)
        c['duration'] = c.get('duration', 0) + 1
        before = [t for t in range(hit[0], -1, -1) if g[t] >= clear]
        after = [t for t in range(hit[-1], len(g)) if g[t] >= clear]
        if not before or not after:
            return None
        c['endpoints'] += 1
        ta, tb = p0 + before[0], p0 + after[0]
        path, _ = cu.plan(q9[ta, :7], q9[tb, :7], q9[ta, 7:], a_[None], b_[None], np.zeros((1, 3)), np.array([r + clear]))
        if path is None:
            return None
        c['path'] += 1
        dense = cu.dense.copy()
        took = None if args.no_shield else through_shield(task, frames[ta], ctr, axis, (r, hl), path)
        if took is None and not args.no_shield:
            return None
        c['shield'] += 1
        return dict(task=task, split=split, segment=s, frames=[int(f0), int(f1)], phase=phase, size=label, where=round(float(w), 3),
                    pos=[float(x) for x in ctr], axis=int(axis), radius=float(r), half_length=float(hl), appears=int(p0),
                    hit=[int(p0 + hit[0]), int(p0 + hit[-1])], start=int(ta), goal=int(tb), shield_s=took,
                    path_mid=dense[len(dense) // 2].tolist(), path=np.asarray(path, float).round(5).tolist())

    if args.grow:
        for task in tasks:
            grow(task, args, test)
        return
    if args.select:
        for task in tasks:
            select(task, args)
        return
    if args.recheck:                      # the first N scenes of data/sim/scenes/calvin_<task>.jsonl through the same test
        for task in tasks:
            rows = [json.loads(x) for x in (SCENES / f'calvin_{task}.jsonl').read_text().splitlines()][:args.recheck]
            counts, valid = dict(candidates=0, clear=0, blocks=0, endpoints=0, path=0, shield=0), []
            for r in rows:
                f0, f1 = r['frames']
                o = r['scene'][1]
                y = test(task, r['split'], r['segment'], f0, f1, 'reach', 0, _reach_end(task, r['split'], f0, f1),
                         np.asarray(o['pos'], float), o['axis'], o['size'][0], o['size'][1], 'recheck', 0., counts)
                valid.append(dict(seed=r['seed'], valid=y is not None))
            (args.out / 'recheck').mkdir(parents=True, exist_ok=True)
            write(args.out / 'recheck' / f'{task}.json', dict(task=task, scenes=len(rows), counts=counts), valid)
            print(f"{task:24s} still valid {counts['shield']} of {len(rows)}  {counts}", flush=True)
        return
    examples = []
    for split in args.splits:
        (args.out / split).mkdir(exist_ok=True)
        for task in tasks:
            segs = segments(split, task)[:args.segments or None]
            counts, valid = {}, []
            for s, (f0, f1) in enumerate(segs):
                frames, ro, q9, hand, centres = segment(split, f0, f1)
                for phase, (p0, p1) in phases(task, ro[:, 14]).items():
                    if p1 - p0 < 6:
                        continue
                    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(hand[p0:p1 + 1], axis=0), axis=1))]
                    rng = np.random.default_rng(SEED0[split] + 1000 * s + len(phase))
                    if args.random:
                        lo = np.min(list(SIZES.values()), axis=0)
                        hi = np.max(list(SIZES.values()), axis=0)
                        picks = [(rng.uniform(*RANDOM_ALONG), 'random', tuple(rng.uniform(lo, hi)),
                                  rng.uniform(-RANDOM_OFFSET, RANDOM_OFFSET, 2)) for _ in range(args.random)]
                    else:
                        picks = [(w, name, size, np.zeros(2)) for w in WHERE for name, size in SIZES.items()]
                    for w, size_name, (r, hl), shift in picks:
                        k = min(max(p0 + int(np.searchsorted(arc, w * arc[-1])), p0 + 1), p1 - 1)
                        v = hand[k + 1] - hand[k - 1]
                        axis = 1 if abs(v[0]) >= abs(v[1]) else 0
                        c = counts.setdefault(phase, {}).setdefault(size_name, dict(candidates=0, clear=0, blocks=0,
                                                                                     endpoints=0, path=0, shield=0))
                        ctr = hand[k].copy()
                        ctr[1 - axis] += shift[0]                   # sideways (across the capsule's axis) and up or down
                        ctr[2] += shift[1]
                        x = test(task, split, s, f0, f1, phase, p0, p1, ctr, axis, r, hl, size_name, w, c)
                        if x is not None:
                            valid.append(x)
                            if len([e for e in examples if e['task'] == task]) < 2:
                                examples.append(dict(x, frame_hit=frames[(x['hit'][0] + x['hit'][1]) // 2],
                                                     frame_start=frames[x['start']]))
            write(args.out / split / f'{task}.json', dict(task=task, split=split, segments=len(segs), random=args.random,
                                                          sizes=SIZES, where=WHERE, clearance=clear, counts=counts), valid)
            line = '  '.join(f"{ph}: {sum(v['shield'] for v in sz.values())} of {sum(v['candidates'] for v in sz.values())} "
                             f"({len({x['segment'] for x in valid if x['phase'] == ph})} segments)" for ph, sz in counts.items())
            print(f'{split:10s} {task:24s} {line}', flush=True)

    # pictures, CALVIN's static camera: the demonstration running into the capsule; the arm halfway along the path around it
    tiles = []
    for x in examples:
        row = []
        for frame, q_arm, label in ((x['frame_hit'], None, f"{x['task']}, {x['phase']}: the demonstration runs into it"),
                                    (x['frame_start'], x['path_mid'], 'halfway along the path around it')):
            sim.reset(robot_obs=frame['robot_obs'], scene_obs=frame['scene_obs'])
            if q_arm is not None:
                for j, qj in enumerate(q_arm):
                    p.resetJointState(env.uid, j, qj, physicsClientId=cid)
            env.static = dict(pos=x['pos'], axis=x['axis'], size=[x['radius'], x['half_length']])
            env._place_obstacle(True)
            im = Image.fromarray(np.asarray(env.images()['rgb_static'], np.uint8)).resize((400, 400))
            ImageDraw.Draw(im).text((4, 2), label, fill=(255, 255, 255))
            row.append(im)
        tiles.append(row)
    if tiles:
        sheet = Image.new('RGB', (800, 400 * len(tiles)))
        for i, row in enumerate(tiles):
            for j, im in enumerate(row):
                sheet.paste(im, (400 * j, 400 * i))
        sheet.save(args.out / 'examples.png')

