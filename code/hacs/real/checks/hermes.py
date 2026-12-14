"""hacs real check hermes: the detour's planner, HERMES (hacs/core/hermes_arm.py) against cuRobo
(hacs/core/curobo_arm.py), on the real FR3's arm model (hacs/real/arm.py RealFranka with the wrist camera's spheres, the
cell's table as support boxes), off the robot.

usage: hacs real check hermes [--problems 60] [--seed 0] [--planners hermes curobo] [--goal joint_first pose]
                              [--out <folder>] [--set NAME=VALUE ...]

Problems, made as HACS meets them (hacs/core/method.py HACS._choose): the arm's start and its plan are the real arm's
recorded joint path (results/real/hacs_*/episode_*.json trace, one configuration every 100 ms: the start, then 15 plan
points); the obstacle is a 6 cm box, as voxels and capsules the way the real environment models one
(hacs/real/environment.py box_voxels, voxel_segments: 9 capsules of radius 1.4 cm), centred 0-8 cm from a sphere of the
arm (hand or forearm) at a plan point 2-7 (random direction), at rest or (half the problems) moving at 0.05-0.2 m/s so that it is there at that time. Kept when
the plan has its first conflict within detour_trigger_s and the start keeps the planning clearance. The planners get
HACS's own inputs: the plan points after the conflict (at most GOALSET), the obstacles swept until the last one, the
required distance, and with --goal joint_first the plan's configurations clear of the sweep as joint goals (the real
arm's setting), with pose only the hand poses (the simulations' setting).

Per problem and planner: found or not (status), time, the path's duration, its smallest margin to the required distance along the
timed path and the straight lines between its points (Geometry.gap against the exact sweep; >= 0 required, the start's
1 mm START_EPS allowed for), its deepest point below the lowered table tops, the goal index reached.
"""
import argparse
import glob
import json
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np

from hacs import config

from hacs.core.curobo_arm import SUPPORT_ALLOW, SUPPORT_MIN
from hacs.core.detour import ACTION_S, Geometry, detour_goals, detour_request, first_conflict, planner_class, planner_options
from hacs.core.spec import PLANNERS, REAL_TASKS, Spec

from ..arm import RealFranka
from ..commands import user_path
from ..environment import VOXEL_RADIUS, RealEnvironment, box_voxels, voxel_segments


def _box_distance(points, lo, hi):
    d = np.maximum(np.maximum(lo[None] - points[:, None], 0.), points[:, None] - hi[None])
    return np.linalg.norm(d, axis=-1)


def make_problem(rng, paths, g, spec, fingers, moving=True, start_ok=None):
    """One problem (dict) as HACS meets it, or None (no conflict in the trigger, or the start too near)."""
    f, qs = paths[rng.integers(len(paths))]
    i = int(rng.integers(0, len(qs) - 16))
    q0, plan = qs[i], [(j, qs[i + j]) for j in range(1, 16)]
    if np.abs(plan[-1][1] - q0).max() < 0.1:                              # (the arm at rest: no plan to detour from)
        return None
    clearance = float(spec.planning_clearance)
    segments = voxel_segments(box_voxels(np.full(3, 0.03)))                 # (9, 2, 3) about the box's centre
    c = int(rng.integers(2, 8))
    centres = g.spheres.centres(np.r_[plan[c - 1][1], fingers])
    pick = np.flatnonzero(g.hand | (g.spheres.link >= 4))
    off = rng.normal(size=3)
    at = centres[rng.choice(pick)] + rng.uniform(0., 0.08) * off / np.linalg.norm(off)
    v = np.zeros(3)
    if moving and rng.random() < 0.5:
        d = rng.normal(size=3)
        v = rng.uniform(0.05, 0.2) * d / np.linalg.norm(d)
    centre = at - v * c * ACTION_S
    a, b = centre + segments[:, 0], centre + segments[:, 1]
    shapes = dict(a=a, b=b, r=np.full(len(a), VOXEL_RADIUS), v=np.tile(v, (len(a), 1)))
    if g.gap(q0, fingers, g.at(shapes, 0.), clearance) < 0. or (start_ok is not None and not start_ok(q0)):
        return None
    conflict = first_conflict(g, plan, fingers, shapes, 0., clearance)
    if conflict is None or conflict * ACTION_S > spec.detour_trigger_s + 1e-9:
        return None
    after = detour_goals(plan, conflict)
    if not after:
        return None
    req = detour_request(g, q0, fingers, shapes, dict(plan), after, clearance, spec.detour_sweep_s)
    return dict(req, source=f'{Path(f).parent.name}/{Path(f).name}', index=i, q0=q0, plan=plan, shapes=shapes,
                conflict=conflict, after=after, moving=bool(np.any(v)))


def main(argv):
    p = argparse.ArgumentParser(prog='hacs real check hermes', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--problems', type=int, default=60)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--planners', nargs='+', default=['hermes', 'curobo'], choices=PLANNERS)
    p.add_argument('--goal', nargs='+', default=['joint_first'], choices=['joint_first', 'pose'])
    p.add_argument('--out', default=None)
    p.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', help='a hacs/core/spec.py setting for this run')
    args = p.parse_args(argv)

    calibration = json.loads((config.CELL / 'camera_calibration.json').read_text())
    table = json.loads((config.CELL / 'table_plane.json').read_text())
    robot = RealFranka(calibration['T_ee_cam_cam_1'])
    changes = {}
    for item in args.set:
        name, value = item.split('=', 1)
        if name not in Spec.__dataclass_fields__:
            p.error(f'--set {name}: not a hacs/core/spec.py setting')
        value = json.loads(value)
        changes[name] = tuple(value) if isinstance(value, list) else value
    spec = Spec.for_task('real_' + REAL_TASKS[0], **changes)
    fake = types.SimpleNamespace(info=dict(table=table, table_up=table['up'], table_origin=table['origin']), _support=None)
    support = RealEnvironment.support_boxes(fake)
    g = Geometry(types.SimpleNamespace(robot_model=robot))
    clearance = float(spec.planning_clearance)
    fingers = np.array([0.04, 0.04])

    # the recorded arm paths (every 100 ms)
    paths = []
    for f in sorted(glob.glob(str(config.RESULTS / 'real' / 'hacs_*' / 'episode_*.json'))):
        trace = json.loads(Path(f).read_text()).get('trace') or []
        q = np.array([r['q'] for r in trace if 'q' in r], float)
        if len(q) > 20:
            paths.append((f, q))
    rng = np.random.default_rng(args.seed)
    lowered = []
    for lo, hi in support:
        lo, hi = np.array(lo, float), np.array(hi, float)
        hi[2] -= SUPPORT_ALLOW
        lo[2] = min(lo[2], hi[2] - SUPPORT_MIN)
        lowered.append((lo, hi))
    slo, shi = np.array([b[0] for b in lowered]), np.array([b[1] for b in lowered])


    def table_depth(q):
        """How far (m) the arm's spheres at q go into the lowered table tops (0: not)."""
        c = g.spheres.centres(np.r_[q, fingers])
        return float(max(0., (g.radius - _box_distance(c, slo, shi).min(1)).max())) if len(slo) else 0.


    def check_path(pr, dense):
        """Smallest margin (m) to the required distance along the path (its points and 5 points on each straight piece
        between them) and its deepest point into the lowered table."""
        sweep = pr['sweep']
        pts = np.vstack([pr['q0'], dense])
        fine = [pts[k] + s * (pts[k + 1] - pts[k]) for k in range(len(pts) - 1) for s in np.linspace(0., 1., 5, endpoint=False)]
        fine.append(pts[-1])
        margin = min(g.gap(q, fingers, sweep, clearance) for q in fine) - pr['allowed']
        return float(margin), float(max(table_depth(q) for q in fine))


    problems = []
    while len(problems) < args.problems:
        pr = make_problem(rng, paths, g, spec, fingers, start_ok=lambda q: table_depth(q) <= 0.)
        if pr is not None:
            problems.append(pr)
    print(f'{len(problems)} problems ({sum(p["moving"] for p in problems)} with a moving obstacle) from {len(paths)} recorded '
          f'episodes; table: {len(support)} boxes', flush=True)

    planners = {}
    for name in args.planners:
        began = time.perf_counter()
        planners[name] = planner_class(name)(robot, tolerance=tuple(spec.detour_pose_tolerance), waypoint_rad=spec.detour_waypoint_rad,
                                             **planner_options(replace(spec, detour_planner=name)))
        planners[name].support = support
        print(f'{name}: built in {time.perf_counter() - began:.1f} s', flush=True)

    rows = []
    for k, pr in enumerate(problems):
        poses = [planners[args.planners[0]].hand_pose(dict(pr['plan'])[j], fingers) for j in pr['after']]
        for goal in args.goal:
            for name, arm in planners.items():
                arm.reset_seed()
                configs = pr['configs'] if goal == 'joint_first' else None
                began = time.perf_counter()
                path, status, i = arm.plan_pose(pr['q0'], poses, fingers, pr['shapes']['a'], pr['shapes']['b'],
                                                pr['reach'], pr['need'], configs=configs)
                took = time.perf_counter() - began
                row = dict(problem=k, planner=name, goal=goal, found=path is not None, status=status, time_s=round(took, 4),
                           moving=pr['moving'], conflict=pr['conflict'], source=pr['source'], index=pr['index'])
                if path is not None:
                    dense = np.asarray(arm.dense, float)
                    margin, depth = check_path(pr, dense)
                    row.update(goal_index=pr['after'][i], duration_s=round(len(dense) * arm.dt, 3), margin_m=round(margin, 5),
                               table_m=round(depth, 5), length_rad=round(float(np.abs(np.diff(np.vstack([pr['q0'], dense]), axis=0)).sum()), 4))
                if name == 'hermes':
                    row['hermes'] = dict(arm.stats[-1]) if arm.stats else {}
                rows.append(row)
        if (k + 1) % 10 == 0:
            print(f'  {k + 1} problems', flush=True)


    def summary(rs):
        found = [r for r in rs if r['found']]
        t = np.array([r['time_s'] for r in rs])
        out = dict(n=len(rs), found=len(found), time_ms_median=round(1000 * float(np.median(t)), 1),
                   time_ms_p90=round(1000 * float(np.percentile(t, 90)), 1), time_ms_max=round(1000 * float(t.max()), 1))
        if found:
            out.update(margin_mm_min=round(1000 * min(r['margin_m'] for r in found), 2),
                       violations=sum(r['margin_m'] < -1e-6 for r in found), table_mm_max=round(1000 * max(r['table_m'] for r in found), 2),
                       duration_s_median=round(float(np.median([r['duration_s'] for r in found])), 2),
                       length_rad_median=round(float(np.median([r['length_rad'] for r in found])), 3))
        return out


    table_rows = {}
    for goal in args.goal:
        for name in planners:
            for moving in (False, True):
                rs = [r for r in rows if r['planner'] == name and r['goal'] == goal and r['moving'] == moving]
                if rs:
                    table_rows[f'{name} {goal} {"moving" if moving else "static"}'] = summary(rs)
            rs = [r for r in rows if r['planner'] == name and r['goal'] == goal]
            table_rows[f'{name} {goal} all'] = summary(rs)
    for key, s in table_rows.items():
        print(f'{key:32s} ' + ', '.join(f'{k} {v}' for k, v in s.items()))
    if len(planners) == 2:
        for goal in args.goal:
            by = {}
            for r in rows:
                if r['goal'] == goal:
                    by.setdefault(r['problem'], {})[r['planner']] = r['found']
            both = sum(v.get('hermes') and v.get('curobo') for v in by.values())
            only_h = sum(v.get('hermes') and not v.get('curobo') for v in by.values())
            only_c = sum(v.get('curobo') and not v.get('hermes') for v in by.values())
            print(f'{goal}: both {both}, only HERMES {only_h}, only cuRobo {only_c}, neither {len(by) - both - only_h - only_c}')
    statuses = {}
    for r in rows:
        statuses.setdefault(f'{r["planner"]} {r["goal"]}', {}).setdefault(r['status'], 0)
        statuses[f'{r["planner"]} {r["goal"]}'][r['status']] += 1
    print('statuses:', json.dumps(statuses))
    if args.out:
        out = user_path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        meta = dict(args=vars(args), spec={k: getattr(spec, k) for k in Spec.__dataclass_fields__ if k.startswith(('hermes_', 'curobo_', 'detour_', 'planning_'))},
                    problems=len(problems), summary=table_rows, statuses=statuses)
        (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))
        with open(out / 'rows.jsonl', 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r, default=float) + '\n')
        print(f'written: {out}')
