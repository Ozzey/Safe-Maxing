"""Replays recorded detour requests through a planner, without the simulation (2026-12-11, cuRobo against HERMES).

The requests: every plan_pose the planner server answered in an evaluation run with HACS_PLAN_DUMP=<folder>
(hacs/core/curobo_server.py serve: one .pkl per request with its arguments, the support boxes, the answer's status and
timed trajectory; spec_<pid>.pkl: the evaluation's settings, for the arm model).

usage: hacs sim replay-plans <dump folder> <curobo|hermes|recorded> [--out file.json] [--limit N]
       [--every K] [--list names.txt] [--cfg '{"cell": 0.05}'] [--robot-file calvin_robot.json]
  recorded      no planner: the answers in the dump (the planner of the evaluation that wrote it, its wall-clock there)
  --list        the requests to take, one file name per line (a snapshot of a folder that is still written to)
  --cfg         HERMES settings (hacs/core/hermes_arm.py CFG)
  --robot-file  no simulator: a stand-in arm model built from HERMES's Franka kinematics with the real arm's base pose,
                limits, links and sphere cover, as written by hacs sim check hermes --robot-json (StandIn below; the
                real arm's links are fixed to HERMES's joint frames within 1e-6, hacs sim check hermes 2.). For HERMES
                and 'recorded' only (cuRobo needs the arm's description), any Python with NumPy, PyTorch and hacs.

Per request: the status, the wall-clock time, and for a path its duration (as HACS would follow it: retimed to the
detour's joint limits, hacs/core/method.py), its joint length, the pose reached, and the smallest clearance of the arm's
spheres from the swept obstacle beyond the required distance (hacs/core/detour.py Geometry's test). Prints the totals and
writes every row to --out. The seconds are the planner's wall-clock: the simulation does not charge them (the obstacle
stands still while a planner works), so they are to be reported next to any success rate (share above one 100 ms period:
seconds_over_100ms_share). HERMES: summary 'settings' = the settings in effect, 'threads' = HERMES_THREADS."""
import argparse
import glob
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np


def measure(robot, spec, record, dense, dt):
    """What HACS does with a planner's trajectory (hacs/core/method.py _decide), and how clear it is."""
    from hacs.core.detour import _quad_distance
    q0, poses, fingers, a, b, dv, R = record['args'][:7]
    path = np.vstack([q0, dense])
    v = np.abs(np.diff(path, axis=0)).max() / dt
    acc = np.abs(np.diff(path, n=2, axis=0)).max() / dt ** 2 if len(path) > 2 else 0.
    slow = max(1., v / spec.detour_joint_speed, np.sqrt(acc / spec.detour_joint_acc))
    s = robot.spheres
    a, b, dv, R = np.atleast_2d(a), np.atleast_2d(b), np.atleast_2d(dv), np.atleast_1d(R)
    gap = min(float((_quad_distance(s.centres(np.r_[q, fingers]), a, b - a, dv) - s.radius[:, None] - R[None]).min())
              for q in path[::2])
    return dict(duration_s=round(float(len(dense) * dt * slow), 3), slow=round(float(slow), 3),
                joint_length=round(float(np.abs(np.diff(path, axis=0)).sum()), 3),
                largest_joint_travel=round(float(np.abs(np.diff(path, axis=0)).sum(0).max()), 3),
                gap_mm=round(1e3 * gap, 2))


class StandIn:
    """hacs/core/robot.py RobotModel's kinematic part for a Panda without its simulator: HERMES's Franka kinematics
    (hermes.robots.franka.forward: panda_link1..7 and panda_hand) at the base pose, with the limits, links and sphere cover
    of the file hacs sim check hermes --robot-json wrote from the real model."""

    def __init__(self, path):
        from hacs.core.hermes_arm import _load_hermes
        from hacs.core.robot import ArmSpheres, shield_cover
        d = json.loads(Path(path).read_text())
        self.torch, self.franka = _load_hermes()[0], _load_hermes()[3]
        self.name, self.hand_link, self.link_names = d.get('name', 'panda'), d['hand_link'], list(d['link_names'])
        if self.link_names != [f'panda_link{i}' for i in range(1, 8)] + ['panda_hand']:
            raise ValueError(f"the stand-in has HERMES's links (panda_link1..7, panda_hand), the file has {self.link_names}")
        self.joint_offset = np.asarray(d['joint_offset'], float)
        self.q_limits, self.velocity_limits = np.asarray(d['q_limits'], float), np.asarray(d['velocity_limits'], float)
        self.base = (np.asarray(d['base_position'], float), np.asarray(d['base_rotation'], float))
        if d.get('finger_spheres'):
            raise ValueError('the stand-in carries no finger spheres')
        link, local, radius = shield_cover(d['cover'])
        if len(link) != d['spheres']:
            raise ValueError(f"sphere cover {d['cover']}: {len(link)} spheres here, {d['spheres']} in the real model")
        self.spheres = ArmSpheres(self, link, local, radius, np.zeros(len(link), bool))

    def base_pose(self):
        return self.base

    def link_poses(self, q9):
        q = self.torch.tensor((np.asarray(q9[:7], float) + self.joint_offset)[None])
        frames, hand, _ = self.franka.forward(q)
        T = np.array([f[0].numpy() for f in frames] + [hand[0].numpy()])
        x0, r0 = self.base
        return T[:, :3, 3] @ r0.T + x0, r0 @ T[:, :3, :3]


def diagnose(arm, record):
    """Why HERMES's adapter does or does not start a search on this request (hacs/core/hermes_arm.py plan_pose's first steps,
    repeated here with its own functions; not timed): how many of the hand poses its inverse kinematics reaches exactly
    within the tolerance, how many of those inside the joint range, how many of those clear of the swept obstacle at the
    required distance (the goals at the poses themselves; those it finds inside the pose tolerance are in the row's
    'goals', from the adapter), the start's and the best exact goal's clearance beyond the required distance, and for a
    request the recorded planner solved: the same for the pose it reached, and how far (largest joint) the recorded
    path's end is from the start and from HERMES's configuration for that pose."""
    from hacs.core.curobo_arm import GOALSET
    q0, poses, fingers, a, b, dv, R = record['args'][:7]
    q0, fingers, poses = np.asarray(q0, float), np.asarray(fingers, float), list(poses)[:GOALSET]
    x0, r0 = arm.base
    a_, b_, d_ = (np.atleast_2d(a) - x0) @ r0, (np.atleast_2d(b) - x0) @ r0, np.atleast_2d(dv) @ r0
    R_ = np.broadcast_to(np.asarray(R, float), (len(a_),)).copy()
    frame, local, radius = arm._spheres(q0, fingers, record['kw'].get('hand_extra', 0.))
    gap = lambda Q: arm._gap(np.atleast_2d(Q), frame, local, radius, a_, b_ - a_, d_, R_)   # noqa: E731
    q, reached, inside = arm._ik_all(q0, poses)                          # (the exact poses, as the adapter's first step)
    gaps = gap(q)
    clear = gaps >= -arm.cfg['check_tol']
    out = dict(ik_reached=int(reached.sum()), ik_inside=int((reached & inside).sum()), goals_clear=int((reached & inside & clear).sum()),
               start_gap_mm=round(1e3 * float(gap(q0)[0]), 1),
               best_goal_gap_mm=round(1e3 * float(gaps[reached & inside].max()), 1) if (reached & inside).any() else None,
               start_inside=bool((q0 + arm.offset >= arm.lim_lo).all() and (q0 + arm.offset <= arm.lim_hi).all()))
    i = record['index']
    if record['status'] == 'ok' and i is not None and i < len(poses):
        end = np.asarray(record['dense'][-1], float)
        out.update(at_recorded=dict(ik_reached=bool(reached[i]), ik_inside=bool(inside[i]), gap_mm=round(1e3 * float(gaps[i]), 1),
                                    recorded_end_gap_mm=round(1e3 * float(gap(end)[0]), 1),
                                    recorded_end_from_start=round(float(np.abs(end - q0).max()), 3),
                                    recorded_end_from_ik=round(float(np.abs(end - q[i]).max()), 3)))
    return out


def percentile(values, q):
    return round(float(np.percentile(values, q)), 3) if len(values) else None


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim replay-plans', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder')
    p.add_argument('planner', choices=['curobo', 'hermes', 'recorded'])
    p.add_argument('--out')
    p.add_argument('--limit', type=int)
    p.add_argument('--every', type=int, default=1)
    p.add_argument('--list')
    p.add_argument('--cfg', default='{}')
    p.add_argument('--robot-file')
    args = p.parse_args(argv)
    if args.list:
        files = [os.path.join(args.folder, x) for x in Path(args.list).read_text().split()]
    else:
        files = sorted(f for f in glob.glob(os.path.join(args.folder, '*.pkl')) if not os.path.basename(f).startswith('spec_'))
    files = files[::args.every][:args.limit]
    # (one arm in every task of a benchmark: the first settings file's; the planner's tolerance and waypoint spacing are
    # each request's own, its key)
    spec = pickle.load(open(sorted(glob.glob(os.path.join(args.folder, 'spec_*.pkl')))[0], 'rb'))
    if args.robot_file:
        if args.planner == 'curobo':
            raise SystemExit('--robot-file: hermes or recorded (cuRobo needs the real arm model)')
        robot = StandIn(args.robot_file)
    else:
        if spec.task.startswith('isaac_'):                               # (the same model, without starting the simulator)
            from hacs.sim.isaac_env import arm_model
            robot = arm_model(spec)
        else:
            from hacs.sim.environment import make_environment
            robot = make_environment(spec).robot_model
    cfg = json.loads(args.cfg) if args.planner == 'hermes' else {}
    arms, built = {}, 0.
    rows = []
    unread = 0
    for n, f in enumerate(files):
        try:
            record = pickle.load(open(f, 'rb'))
        except (EOFError, pickle.UnpicklingError, OSError):                # (a dump whose write failed part-way)
            unread += 1
            continue
        row = dict(file=os.path.basename(f), poses=len(record['args'][1]), recorded=record['status'], recorded_index=record['index'],
                   recorded_planner=record.get('planner'))
        if args.planner == 'recorded':
            status, index, dense, dt, took = record['status'], record['index'], record['dense'], record['dt'], record['seconds']
        else:
            key = record['key']
            if key not in arms:                                          # (as hacs/core/curobo_server.py serve)
                from hacs.core.detour import planner_class
                began = time.perf_counter()
                arms[key] = planner_class(args.planner)(robot, tolerance=key[0], waypoint_rad=key[1], **cfg)
                built += time.perf_counter() - began
                print(f'{args.planner} {key}: built in {time.perf_counter() - began:.1f} s', flush=True)
            arm = arms[key]
            arm.reset_seed()
            arm.support = record['support']
            if args.planner == 'hermes':
                row['why'] = diagnose(arm, record)
            began = time.perf_counter()
            try:
                way, status, index = arm.plan_pose(*record['args'], **record['kw'])
            except Exception as error:                                   # (the server sends a request's failure back)
                way, status, index = None, f'error: {error!r}', None
            took = time.perf_counter() - began
            dense, dt = (arm.dense if way is not None else None), arm.dt
            if args.planner == 'hermes' and not status.startswith('error'):
                last = arm.stats[-1]
                row.update(tries=last['tries'], relax=last['relax'], planned=last['planned'], cut=last['cut'],
                           goals=last.get('goals'), furthest=last.get('furthest'),
                           tier=last.get('tier'), start_gap_mm=last.get('start_gap_mm'))
                del arm.stats[:]
        row.update(status=status, index=None if index is None else int(index), seconds=round(float(took), 4))
        if dense is not None:
            row.update(measure(robot, spec, record, np.asarray(dense), dt))
        rows.append(row)
        if os.environ.get('HACS_REPLAY_ROWS'):                                # (every row as it is made: a stopped replay keeps them)
            print('ROW ' + json.dumps(row, default=float), flush=True)
        if (n + 1) % 20 == 0:
            print(f'{n + 1} / {len(files)}', flush=True)
    ok = [r for r in rows if r['status'] == 'ok']
    med = lambda k, R: round(float(np.median([r[k] for r in R])), 3) if R else None   # noqa: E731
    statuses = {}
    for r in rows:
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
    both = [r for r in ok if r['recorded'] == 'ok']
    summary = dict(planner=args.planner, robot='stand-in ' + args.robot_file if args.robot_file else type(robot).__name__,
                   cfg=cfg, settings={str(k): getattr(v, 'cfg', None) for k, v in arms.items()},
                   threads=os.environ.get('HERMES_THREADS') if args.planner == 'hermes' else None,
                   requests=len(rows), unreadable=unread, solved=len(ok),
                   solved_share=round(len(ok) / len(rows), 4) if rows else None, statuses=statuses,
                   recorded_ok=sum(r['recorded'] == 'ok' for r in rows), solved_of_recorded_ok=len(both),
                   solved_where_recorded_failed=len(ok) - len(both), build_s=round(built, 2),
                   seconds_median=med('seconds', rows), seconds_p90=percentile([r['seconds'] for r in rows], 90),
                   seconds_max=percentile([r['seconds'] for r in rows], 100),
                   seconds_over_100ms_share=round(float(np.mean([r['seconds'] > 0.1 for r in rows])), 4) if rows else None,
                   seconds_solved_p90=percentile([r['seconds'] for r in ok], 90),
                   attempt_limit=sum(bool(r.get('cut')) for r in rows),
                   seconds_solved_median=med('seconds', ok), seconds_failed_median=med('seconds', [r for r in rows if r['status'] != 'ok']),
                   duration_s_median=med('duration_s', ok), duration_s_p90=percentile([r['duration_s'] for r in ok], 90),
                   index_median=med('index', ok), joint_length_median=med('joint_length', ok),
                   gap_mm_min=min((r['gap_mm'] for r in ok), default=None))
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(summary=summary, rows=rows), indent=1, default=float))

