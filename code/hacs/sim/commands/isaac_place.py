"""Placement search on scripted paths (2026-11-22; Isaac Lab's tasks, hacs/sim/isaac_tasks.py; sim kind: our
Franka model at Isaac's base pose, its sphere cover, cuRobo), built from the rule instead of sampled:
  per solved path (out/paths_<task>.npz, 20 Hz) and phase (a stretch of one gripper command), every CENTRE_S along the
  phase the capsule's centre is the tool point there (on the path), its axis across the local motion (horizontal across,
  and vertical), half-length HL; the radius is the largest in [R_MIN, R_MAX] for which the arm's spheres are inside the
  capsule for at most BLOCK_MAX within the phase (bisection: a bigger capsule blocks longer); none if R_MIN already blocks
  longer or the arm never enters. Then the rules of CALVIN's scenes (hacs sim scenes calvin-static):
    block     inside 0.2 - 1.4 s, first to last step, within the phase
    before    the arm keeps the clearance (1 cm) at the phase's first frame and at a frame before the block
    after     a frame of the phase after the block where the arm keeps the clearance
    scene     the capsule's box grown by 3 cm overlaps no object's box (at the phase's start and at the block) nor the table
    path      cuRobo (plan_pose) from the arm before the block to the hand pose after it, around the capsule, off the table
  and separately: 'from the start' = also clear of the arm at the episode's first frame and not entered in an earlier phase.
One JSON line per task; <out>/placements_<task>[_hand][_max<s>].json.
usage: hacs sim isaac-place TASK[,TASK...] [arm|hand] [BLOCK_MAX_S] [--radii 1.5,2.5,3.5] [--strip -0.12,0.12]
       [--offsets 2,4] [--axes x] [--out data/sim/isaac/out]"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from hacs.sim.calvin_robot import CalvinRobot
from hacs.core.detour import hand_spheres, planner
from hacs.sim.files import DATA
from hacs.core.spec import Spec

R_MIN, R_MAX, HLS = 0.01, 0.045, (0.04, 0.08)
BLOCK, CENTRE_S, PHASE_MIN_S, SCENE_CLEAR, CUROBO_CAP = (0.2, 1.4), 0.1, 0.6, 0.03, 12


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0., 1.)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim isaac-place', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('tasks', help='comma-separated')
    # 'hand': the block and the free frame after it are the HAND's (its spheres only: the recorded arm is one of many
    # configurations for a hand pose; cuRobo may take any); the arm as a whole still has to be clear when the phase starts
    a.add_argument('mode', nargs='?', default='arm', choices=('arm', 'hand'))
    a.add_argument('block_max', nargs='?', type=float, default=None,
                   help='s: the longest block allowed (2.1: the longest of CALVIN\'s scenes); default 1.4')
    # --offsets (cm, comma-separated): the centre also shifted off the hand's path by these, across the motion and the
    # capsule's axis, both ways (2026-11-23: an obstacle beside the path still blocks if the arm runs into it); default: on it
    a.add_argument('--offsets', default='')
    # --radii (cm, comma-separated): only these radii (an environment with obstacles of fixed sizes: Isaac Lab), the
    # largest that fits the block time first; --strip 'lo,hi' (m): only centres with y in that range (the table's middle)
    a.add_argument('--radii', default='')
    a.add_argument('--strip', default='')
    a.add_argument('--axes', default='', help="'x': only horizontal axes along world x")
    a.add_argument('--out', type=Path, default=DATA / 'isaac' / 'out', help="the path files' folder")
    args = a.parse_args(argv)
    OUT = args.out
    RADII = sorted((float(x) / 100 for x in args.radii.split(',') if x), reverse=True)
    STRIP = tuple(float(x) for x in args.strip.split(',')) if args.strip else None
    OFFSETS = [0.] + [s * float(x) / 100 for x in args.offsets.split(',') if x for s in (1, -1)]
    spec = Spec.for_task('calvin_unstack_block')
    CLEAR = float(spec.planning_clearance)
    TASKS = args.tasks.split(',')
    HAND = args.mode == 'hand'
    block = BLOCK if args.block_max is None else (BLOCK[0], args.block_max)
    TAG = ('_hand' if HAND else '') + (f'_max{block[1]}' if block[1] != 1.4 else '')
    for task in TASKS:
        d = np.load(OUT / f'paths_{task}.npz', allow_pickle=True)
        dt, n = float(d['dt']), int(d['n'])
        w, x, y, z = d['base_q']
        robot = CalvinRobot(d['base_p'].tolist(), [x, y, z, w], d['qlimits'][:7].T, np.r_[[2.175] * 4, [2.61] * 3])
        arm = planner(robot, spec.detour_pose_tolerance, spec.detour_waypoint_rad)
        table_z = float(d['table_z']) if 'table_z' in d.files else 0.                         # (the table top: z = 0)
        arm.support = [(np.array([-1.3, -1.2, table_z - 0.10]), np.array([0.9, 1.2, table_z]))]
        radius = robot.spheres.radius
        part = hand_spheres(robot) if HAND else np.ones(len(radius), bool)
        count, valid_rows, fk_err, eps_valid, eps_start = Counter(), [], 0., set(), set()
        for e in range(n):
            rows = d[f'rows_{e}']
            q9, tcp, hand, grip = rows[:, :9], rows[:, 9:12], rows[:, 12:15], rows[:, 15]
            T = len(rows)
            centres = np.array([robot.spheres.centres(q) for q in q9])                         # (T, S, 3)
            fk_err = max(fk_err, float(np.abs(robot.link_poses(q9[0])[0][robot.link_names.index(robot.hand_link)] - hand[0]).max()))
            bsteps, boxes = d[f'boxsteps_{e}'], d[f'boxes_{e}']
            fixed = [k for k, nm in enumerate(d[f'names_{e}']) if 'cabinet' in str(nm).lower() or 'drawer' in str(nm).lower()]
            cuts = [0] + [i for i in range(1, T) if np.sign(grip[i]) != np.sign(grip[i - 1])] + [T]
            tested = 0
            for a0, b0 in zip(cuts[:-1], cuts[1:]):
                if (b0 - a0) * dt < PHASE_MIN_S:
                    continue
                closed = grip[a0] < 0
                for tc in range(a0 + int(round(0.2 / dt)), b0 - int(round(0.2 / dt)), int(round(CENTRE_S / dt))):
                    v = tcp[min(tc + 1, T - 1)] - tcp[max(tc - 1, 0)]
                    if np.linalg.norm(v) < 1e-4:
                        count['hand still'] += 1
                        continue
                    v = v / np.linalg.norm(v)
                    across = np.cross(v, [0., 0., 1.])
                    axes = [across / np.linalg.norm(across)] if np.linalg.norm(across) > 0.2 else [np.array([1., 0., 0.]), np.array([0., 1., 0.])]
                    if abs(v[2]) < 0.8:
                        axes.append(np.array([0., 0., 1.]))
                    if args.axes == 'x':                # (only horizontal along world x: parallel to MimicGen's
                        axes = [np.array([1., 0., 0.])] if abs(v[0]) < 0.9 else []          # drawer face, across the reach)
                    for axis, off in [(x, o) for x in axes for o in OFFSETS]:
                        side = np.cross(v, axis)                           # (across both the motion and the capsule's axis)
                        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.zeros(3)
                        centre = tcp[tc] + off * side
                        if STRIP is not None and not STRIP[0] <= centre[1] <= STRIP[1]:
                            continue
                        for hl in HLS:
                            count['built'] += 1
                            A, B = centre - hl * axis, centre + hl * axis
                            gap0 = seg_dist(centres, A, B) - radius[None]                      # (T, S): to the capsule's axis
                            g_arm = gap0.min(1)                                                # (T,): arm to the axis; minus r = gap
                            g = gap0[:, part].min(1)                                           # (the hand's, with argv[2] 'hand')

                            def inside(r):
                                hit = np.flatnonzero(g[a0:b0] - r < 0.) + a0
                                return hit, (0. if not len(hit) else (hit[-1] - hit[0] + 1) * dt)
                            hit, dur = inside(R_MIN)
                            if dur > block[1]:
                                count['fail: thinnest capsule blocks too long'] += 1
                                continue
                            lo, hi = R_MIN, R_MAX
                            if inside(hi)[1] > block[1]:
                                for _ in range(12):
                                    mid = 0.5 * (lo + hi)
                                    lo, hi = (mid, hi) if inside(mid)[1] <= block[1] else (lo, mid)
                                r = lo
                            else:
                                r = hi
                            def geometry(r):
                                """None and the reason, or (hit, dur, gap, before, after) of the capsule of radius r."""
                                hit, dur = inside(r)
                                if dur < block[0]:
                                    return None, 'fail: blocks < 0.2 s'
                                gap = g - r
                                if g_arm[a0] - r < CLEAR:
                                    return None, 'fail: arm not clear when the phase starts'
                                before = [i for i in range(a0, hit[0]) if gap[i] >= CLEAR]
                                after = [i for i in range(hit[-1] + 1, b0) if gap[i] >= CLEAR]
                                if not before or not after:
                                    return None, 'fail: no clear frame ' + ('before' if not before else 'after') + ' the block'
                                lo_c, hi_c = np.minimum(A, B) - r - SCENE_CLEAR, np.maximum(A, B) + r + SCENE_CLEAR
                                if lo_c[2] < table_z:
                                    return None, 'fail: scene (table)'
                                for step in (a0, hit[0], hit[-1]):
                                    for bx in boxes[int(np.argmin(np.abs(bsteps - step)))]:
                                        if not np.isnan(bx[0]) and np.all(lo_c < bx[3:]) and np.all(hi_c > bx[:3]):
                                            return None, 'fail: scene (an object)'
                                # fixtures that move (MimicGen's cabinet drawer: pulled out and pushed back): clear of them over
                                # the whole episode, every recorded box (2026-11-23: room for the drawer's opening)
                                for k in fixed:
                                    if np.any(np.all(lo_c < boxes[:, k, 3:], axis=1) & np.all(hi_c > boxes[:, k, :3], axis=1)):
                                        return None, 'fail: scene (the drawer opening)'
                                return (hit, dur, gap, before, after), None
                            # (the largest radius that fits the block time first, then thinner ones: a thinner capsule may pass
                            # the other rules where the largest does not)
                            found = None
                            tries = [x for x in RADII if x <= r + 1e-9] if RADII else (r, 0.5 * (r + R_MIN), 0.25 * r + 0.75 * R_MIN, R_MIN)
                            if not tries:
                                count['fail: the smallest fixed size blocks too long'] += 1
                                continue
                            for rr in tries:
                                found, why = geometry(rr)
                                if found is not None:
                                    r = rr
                                    break
                            if found is None:
                                count[why] += 1
                                continue
                            hit, dur, gap, before, after = found
                            count['pass geometry'] += 1
                            if tested >= CUROBO_CAP:
                                count['not sent to cuRobo (cap per path)'] += 1
                                continue
                            tested += 1
                            i0, i1 = before[-1], after[0]
                            path, status, _ = arm.plan_pose(q9[i0, :7], [arm.hand_pose(q9[i1, :7], q9[i1, 7:9])], q9[i0, 7:9], A[None], B[None],
                                                            np.zeros((1, 3)), np.array([r + CLEAR]))
                            if path is None:
                                count[f'fail: cuRobo ({status})'] += 1
                                continue
                            start_ok = bool(g_arm[0] - r >= CLEAR and (g_arm[:a0] - r >= 0.).all())
                            count['valid'] += 1
                            count['valid, from the start'] += int(start_ok)
                            eps_valid.add(e)
                            if start_ok:
                                eps_start.add(e)
                            valid_rows.append(dict(episode=e, carry=bool(closed), r=round(float(r), 4), hl=hl, block_s=round(dur, 2), vertical=bool(abs(axis[2]) > 0.9),
                                                   from_start=start_ok, centre=centre.round(4).tolist(), offset_cm=round(100 * off, 1), axis=np.round(axis, 4).tolist(), phase_start_step=int(a0), block_steps=[int(hit[0]), int(hit[-1])]))
        rs = sorted(v['r'] for v in valid_rows)
        built = max(count['built'], 1)
        print(json.dumps(dict(task=task, paths=n, fk_err_m=round(fk_err, 4), built=count['built'], valid=count['valid'], paths_with_valid=len(eps_valid),
                              valid_from_start=count['valid, from the start'], paths_with_valid_from_start=len(eps_start),
                              pass_geometry=count['pass geometry'], carry_valid=sum(v['carry'] for v in valid_rows),
                              radius_cm=[round(100 * rs[0], 1), round(100 * rs[len(rs) // 2], 1), round(100 * rs[-1], 1)] if rs else None,
                              calvin_size_valid=sum(r >= 0.028 for r in rs), block_max_s=block[1], valid_under_1p4=int(sum(v['block_s'] <= 1.4 for v in valid_rows)), block_s_median=round(float(np.median([v['block_s'] for v in valid_rows])), 2) if rs else None,
                              fails={k.replace('fail: ', ''): round(100 * v / built) for k, v in count.most_common() if k.startswith('fail')})), flush=True)
        (OUT / f'placements_{task}{TAG}.json').write_text(json.dumps(valid_rows))
