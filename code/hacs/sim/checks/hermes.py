"""Check of HERMES as the detour's planner (hacs/core/hermes_arm.py HermesArm) on one task's arm (2026-12-11).

usage: hacs sim check hermes TASK [--configs 200] [--cfg '{"cell": 0.05}'] [--robot-json file.json]
       [--request <dump folder>/<request>.pkl] [--scene K]   (Isaac Lab: isaac_<task> --scene 0; the simulator is
       started by hacs/sim/isaac_env.py in Isaac Lab's Python)
1. arm        the environment's arm model: base pose, joint offset, joint and speed limits, links; HERMES's own limits.
2. frames     independently of the adapter: every link of the arm model against every joint frame of HERMES's Franka
              kinematics at random configurations (the largest change of the link's pose in that frame: 0 when the link
              is fixed to it). The adapter's calibration (HermesArm._calibrate) needs one frame per link below 1e-4.
3. adapter    HermesArm built (the traceback when it raises: this is a result, the script then ends with code 1); the
              frame it fixed each link to, the joint range it plans in.
4. spheres    the adapter's sphere centres (its joint frames and local points, in the world) against
              robot.spheres.centres at random configurations and finger openings: the largest error (mm).
5. hand       HERMES's TCP frame moved to the hand link against the arm model's hand pose (the inverse kinematics'
              target), and the inverse kinematics of the hand poses of random configurations (how many it reaches).
6. plans      from the episode's start (--request: from a recorded request's configuration, with its supports): a one-joint
              move in free space, the same move with a ball at rest at the hand's mid-point (start and end clear of it,
              the straight joint move blocked), and with a ball crossing it; the path's clearance by the arm model's own
              spheres (hacs/core/detour.py's distance, not the adapter's).
--robot-json: what a stand-in arm needs (hacs sim replay-plans --robot-file), written from the real model.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from hacs.sim.environment import make_environment
from hacs.core.spec import SIM_TASKS, Spec


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim check hermes', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', choices=SIM_TASKS)
    p.add_argument('--configs', type=int, default=200)
    p.add_argument('--cfg', default='{}')
    p.add_argument('--robot-json')
    p.add_argument('--request', help='a dumped request (.pkl): the plans of 6. start from its configuration, fingers and supports')
    p.add_argument('--scene', type=int, help='start the episode of this scene of the task\'s scene set (data/sim/scenes/<task>.jsonl; Isaac Lab: '
                   'its simulator has no state before a scene is set)')
    args = p.parse_args(argv)
    np.set_printoptions(precision=5, suppress=True, linewidth=160)

    began_env = time.perf_counter()
    env = make_environment(Spec.for_task(args.task))
    print(f'0. environment built in {time.perf_counter() - began_env:.0f} s')
    try:
        if args.scene is not None:
            from hacs.sim.files import load_scenes
            chosen_scene = load_scenes([args.task])[args.scene]
            env.set_scene(chosen_scene['scene'])
            env.reset(chosen_scene['seed'])
            started = f'the start of scene {args.scene} of {args.task} (seed {chosen_scene["seed"]}, kind {chosen_scene["kind"]})'
        else:
            env.reset(0)
            started = 'the episode\'s start'
    except Exception as error:                     # (CALVIN: an episode needs a recorded scene, Environment.set_scene)
        started = f'the simulator\'s state as built (no episode: reset raised {type(error).__name__})'
    robot = env.robot_model
    home, _, fingers = env.joint_state()
    x0, r0 = (np.asarray(x, float) for x in robot.base_pose())
    offset = np.asarray(getattr(robot, 'joint_offset', np.zeros(7)), float)
    q_lo, q_hi = np.asarray(robot.q_limits, float)

    # ---------------------------------------------------------------------------------------------------- 1. the arm
    print(f'1. arm: {type(robot).__name__} ({args.task}); links {robot.link_names}; hand link {robot.hand_link}')
    print(f'   base position {x0}')
    print(f'   base rotation rows {r0.tolist()}')
    print(f'   joint offset {offset}')
    print(f'   q_limits lower {q_lo}')
    print(f'   q_limits upper {q_hi}')
    print(f'   velocity limits {np.asarray(getattr(robot, "velocity_limits", np.full(7, np.nan)), float)}')
    print(f'   start configuration ({started}) {np.asarray(home)}, fingers {np.asarray(fingers)}')
    s = robot.spheres
    print(f'   spheres {len(s.radius)} (on fingers {int(s.finger.sum())}), per link '
          f'{ {robot.link_names[i]: int((s.link == i).sum()) for i in sorted(set(s.link.tolist()))} }, '
          f'radius {1e3 * s.radius.min():.1f}-{1e3 * s.radius.max():.1f} mm')
    if args.robot_json:
        Path(args.robot_json).write_text(json.dumps(dict(
            task=args.task, model=type(robot).__name__, name=robot.name, base_position=x0.tolist(), base_rotation=r0.tolist(),
            q_limits=np.asarray(robot.q_limits, float).tolist(),
            velocity_limits=np.asarray(getattr(robot, 'velocity_limits', np.full(7, np.nan)), float).tolist(),
            joint_offset=offset.tolist(), link_names=list(robot.link_names), hand_link=robot.hand_link,
            cover='calvin' if type(robot).__name__ == 'CalvinRobot' else None, spheres=int(len(s.radius)),
            finger_spheres=int(s.finger.sum()), start_q=np.asarray(home, float).tolist(),
            start_fingers=np.asarray(fingers, float).tolist(), support=[[np.asarray(a, float).tolist(), np.asarray(b, float).tolist()]
                                                                       for a, b in env.support_boxes()]), indent=1))
        print(f'   written {args.robot_json}')

    # ---------------------------------------------------------------------------------------------------- 2. the frames
    from hacs.core import hermes_arm

    torch, AxisKind, Generator, franka, franka_cspace, BoxWorld = hermes_arm._load_hermes()
    import hermes as hermes_package

    lim = np.asarray(franka.JOINT_LIMITS, float)
    print(f"\n2. frames: HERMES from {Path(hermes_package.__file__).parent}; its joint limits lower {lim[:, 0]}, upper {lim[:, 1]}")
    rng = np.random.default_rng(1)
    N = 12
    lo_c, hi_c = np.maximum(q_lo + offset, lim[:, 0]), np.minimum(q_hi + offset, lim[:, 1])
    Q = rng.uniform(lo_c, hi_c, (N, 7)) - offset
    fr, hand_h, tcp_h = franka.forward(torch.as_tensor(Q + offset, dtype=torch.float64))
    F = np.stack([f.numpy() for f in fr], 1)                                   # (N, 7, 4, 4), HERMES's base frame
    poses = [robot.link_poses(np.r_[q, 0.02, 0.02]) for q in Q]
    print('   link                 best joint frame   pose change in it: translation (mm), rotation (1e-3)   (frames 1-7: largest element change)')
    ok_all = True
    for i, name in enumerate(robot.link_names):
        L = np.tile(np.eye(4), (N, 1, 1))
        for n, (pos, rot) in enumerate(poses):
            L[n, :3, :3], L[n, :3, 3] = r0.T @ rot[i], (pos[i] - x0) @ r0
        res = []
        for k in range(7):
            T = np.linalg.inv(F[:, k]) @ L
            res.append((np.abs(T - T[0]).max(), np.abs(T[:, :3, 3] - T[0, :3, 3]).max(), np.abs(T[:, :3, :3] - T[0, :3, :3]).max(), T))
        below = [k for k in range(7) if res[k][0] < 1e-4]
        k = max(below) if below else int(np.argmin([r[0] for r in res]))        # (the adapter takes the last frame below 1e-4)
        ok_all &= bool(below)
        T = res[k][3].mean(0)
        print(f'   {name:20s} joint {k + 1} {"" if below else "(NONE below 1e-4) "}      {1e3 * res[k][1]:.5f} mm, {1e3 * res[k][2]:.5f}   '
              f'[{" ".join(f"{r[0]:.1e}" for r in res)}]')
        print(f'   {"":20s} the link in that frame: position {T[:3, 3]}, rotation rows {np.round(T[:3, :3], 4).tolist()}')
    print(f'   every link fixed to one of HERMES\'s joint frames: {ok_all}')

    # ---------------------------------------------------------------------------------------------------- 3. the adapter
    print('\n3. adapter: HermesArm')
    began = time.perf_counter()
    try:
        arm = hermes_arm.HermesArm(robot, **json.loads(args.cfg))
    except Exception:
        print('   HermesArm RAISED:')
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
    print(f'   built in {time.perf_counter() - began:.1f} s (warm-up plan {arm.warmup_s:.1f} s)')
    print(f'   links fixed to joint frames {[k + 1 for k, _ in arm.link_frame]}')
    print(f'   joint limits lower {arm.lim_lo}')
    print(f'   joint limits upper {arm.lim_hi}   (goals within {arm.cfg["limit_margin"]} rad inside; grid {arm.cfg["grid_pad"]} cells beyond)')
    print(f'   target {arm.need} cell(s) of {arm.cfg["cell"]} rad per side; the kind\'s smallest port {arm.levels[0]["port"]:.4f} rad')
    print(f'   (arm model\'s range narrower than HERMES\'s on joints {np.flatnonzero((q_lo + offset > lim[:, 0]) | (q_hi + offset < lim[:, 1])) + 1}; '
          f'wider on joints {np.flatnonzero((q_lo + offset < lim[:, 0] - 1e-9) | (q_hi + offset > lim[:, 1] + 1e-9)) + 1})')
    print(f'   start configuration inside the joint limits: {bool(((home + offset >= arm.lim_lo) & (home + offset <= arm.lim_hi)).all())}')
    print(f'   the hand link in the TCP frame (tcp_from_hand)^-1 position {np.linalg.inv(arm.tcp_from_hand)[:3, 3]}')
    bodies = arm._bodies(*arm._spheres(np.asarray(home, float), np.asarray(fingers, float), 0.))
    print(f'   boxes per body (joints 1-7, TCP) {[len(b) for b in bodies]}; settings {json.dumps({k: v for k, v in arm.cfg.items()})}')

    # ---------------------------------------------------------------------------------------------------- 4. the spheres
    frange = np.array([[0., 0.04], [0., 0.04]])
    worst = 0.
    Qs = rng.uniform(q_lo, q_hi, (args.configs, 7))
    for q in Qs:
        f = frange[:, 0] + rng.random(2) * (frange[:, 1] - frange[:, 0])
        frame, local, radius = arm._spheres(q, f, 0.)
        Fq, _ = arm._frames(q)
        Fs = Fq[0, frame]
        centres = (np.einsum('sij,sj->si', Fs[:, :3, :3], local) + Fs[:, :3, 3]) @ r0.T + x0
        worst = max(worst, float(np.linalg.norm(centres - s.centres(np.r_[q, f]), axis=1).max()), float(np.abs(radius - s.radius).max()))
    print(f'\n4. spheres: {len(s.radius)} spheres at {args.configs} random configurations (the arm model\'s whole range): '
          f'largest mismatch {1e3 * worst:.4f} mm')

    # ---------------------------------------------------------------------------------------------------- 5. the hand
    worst_p = worst_r = 0.
    for q in Qs[:50]:
        _, tcp = arm._frames(q)
        H = tcp[0] @ np.linalg.inv(arm.tcp_from_hand)
        pos, rot = arm.hand_pose(q, np.zeros(2))
        worst_p = max(worst_p, float(np.linalg.norm(H[:3, 3] @ r0.T + x0 - pos)))
        worst_r = max(worst_r, float(np.abs(r0 @ H[:3, :3] - rot).max()))
    print(f'5. hand: HERMES\'s TCP frame moved to the hand link against the arm model\'s hand pose: position {1e3 * worst_p:.4f} mm, '
          f'rotation {worst_r:.1e}')
    Qi = np.clip(home + rng.normal(0, 0.3, (40, 7)), arm.lim_lo - offset + 0.02, arm.lim_hi - offset - 0.02)
    began = time.perf_counter()
    goals = arm._ik(np.asarray(home, float), [arm.hand_pose(q, fingers) for q in Qi])
    took = time.perf_counter() - began
    err = [float(np.linalg.norm(arm.hand_pose(q, fingers)[0] - arm.hand_pose(Qi[n], fingers)[0])) for n, q in goals]
    print(f'   inverse kinematics seeded at the start: {len(goals)} of {len(Qi)} hand poses (configurations 0.3 rad around the start) '
          f'reached within {arm.tolerance}, in {1e3 * took:.0f} ms; hand position error by the arm model at most '
          f'{1e3 * max(err, default=np.nan):.3f} mm')

    # ---------------------------------------------------------------------------------------------------- 6. two plans
    from hacs.core.detour import _quad_distance


    def gap_of(q, A, B, D, R):
        """The arm model's spheres at q against the swept obstacle: the smallest distance beyond the required one (m)."""
        return float((_quad_distance(s.centres(np.r_[q, fingers]), A, B - A, D) - s.radius[:, None] - R).min())


    q0 = np.asarray(home, float)
    arm.support = env.support_boxes()
    if args.request:                                                          # a recorded request's start, fingers and supports
        import pickle
        record = pickle.load(open(args.request, 'rb'))
        q0, fingers, arm.support = np.asarray(record['args'][0], float), np.asarray(record['args'][2], float), record['support']
    print(f'\n6. plans from {"the start of " + args.request if args.request else "the start configuration"} {q0}; supports {len(arm.support)}: '
          f'{[(np.round(a, 3).tolist(), np.round(b, 3).tolist()) for a, b in arm.support]}')
    R = 0.04
    chosen = None
    for joint, turn in [(j, t) for t in (0.8, -0.8, 1.0, -1.0, 0.6, -0.6, 1.2, -1.2) for j in (0, 2, 1, 3)]:
        q1 = q0.copy()
        q1[joint] += turn
        if not ((q1 + offset >= arm.lim_lo + 0.05).all() and (q1 + offset <= arm.lim_hi - 0.05).all()):
            continue
        mid = arm.hand_pose(q0 + 0.5 * (q1 - q0), fingers)[0]
        A = np.array([mid])
        line = [gap_of(q0 + u * (q1 - q0), A, A, np.zeros((1, 3)), R) for u in np.linspace(0, 1, 41)]
        if line[0] >= 0.03 and line[-1] >= 0.03 and min(line) < -0.01:        # start and end clear, the straight move blocked
            chosen = (joint, turn, q1, mid, min(line))
            break
    if chosen is None:
        print('   no move found whose start and end are clear of a ball at its mid-point: no plan tested')
        sys.exit(0)
    joint, turn, q1, mid, blocked = chosen
    goal_poses = [arm.hand_pose(q0 + u * (q1 - q0), fingers) for u in np.linspace(0.3, 1., 15)]
    print(f'   the move: joint {joint + 1} by {turn:+.2f} rad (the hand {np.linalg.norm(goal_poses[-1][0] - arm.hand_pose(q0, fingers)[0]):.3f} m); '
          f'goals: 15 hand poses from 30 % of it to its end; a ball at the hand\'s mid-point blocks the straight joint move by '
          f'{-1e3 * blocked:.0f} mm at the required distance {R} m')
    table = arm.support
    for name, a, b, dv, poses_, support in (
            ('free space (the ball 2 m above)', mid + [0, 0, 2.], mid + [0, 0, 2.], np.zeros(3), goal_poses, table),
            ('free space, to the move\'s end only', mid + [0, 0, 2.], mid + [0, 0, 2.], np.zeros(3), goal_poses[-1:], table),
            ('free space, to the move\'s end only, no supports', mid + [0, 0, 2.], mid + [0, 0, 2.], np.zeros(3), goal_poses[-1:], []),
            ('ball at rest at the hand\'s mid-point', mid, mid, np.zeros(3), goal_poses, table),
            ('ball at rest at the hand\'s mid-point, no supports', mid, mid, np.zeros(3), goal_poses, []),
            ('ball crossing the mid-point (0.3 m, upward)', mid - [0, 0, 0.15], mid - [0, 0, 0.15], np.array([0, 0, 0.3]), goal_poses, table),
            *((f'ball at rest {lift} m {where} the hand\'s mid-point', mid + shift, mid + shift, np.zeros(3), goal_poses, table)
              for lift in (0.05, 0.10, 0.15, 0.20) for where, shift in (('above', np.array([0., 0., lift])), ('below', np.array([0., 0., -lift]))))):
        arm.support = support
        A, B, D, RR = np.array([a]), np.array([b]), np.array([dv]), np.array([R])
        straight = min(gap_of(q0 + u * (q1 - q0), A, B, D, R) for u in np.linspace(0, 1, 41))
        began = time.perf_counter()
        try:
            way, status, index = arm.plan_pose(q0, poses_, fingers, A, B, D, RR)
        except Exception:
            print(f'   {name}: plan_pose RAISED:')
            traceback.print_exc(file=sys.stdout)
            continue
        took = time.perf_counter() - began
        tries = [{k: v for k, v in t.items() if k != 'winning'} for t in arm.stats[-1]['tries']]
        last = arm.stats[-1]
        out = dict(case=name, status=status, pose=index, seconds=round(took, 3), start_gap_mm=round(1e3 * gap_of(q0, A, B, D, R), 1),
                   planned=last['planned'], cut=last['cut'], goals_moved=len(last['goals']['moved']) if 'goals' in last else None,
                   straight_move_gap_mm=round(1e3 * straight, 1),
                   goals_clear=int(sum(gap_of(q0 + u * (q1 - q0), A, B, D, R) >= 0 for u in np.linspace(0.3, 1., 15))) if len(poses_) > 1 else None,
                   tries=tries if len(tries) <= 6 else tries[:3] + [f'... {len(tries) - 6} more ...'] + tries[-3:])
        if way is not None:
            d = np.vstack([q0, arm.dense])
            end = arm.hand_pose(d[-1], fingers)
            out.update(waypoints=len(way), duration_s=round((len(d) - 1) * arm.dt, 2),
                       v_max=round(float(np.abs(np.diff(d, axis=0)).max() / arm.dt), 3),
                       a_max=round(float(np.abs(np.diff(d, n=2, axis=0)).max() / arm.dt ** 2), 2),
                       end_pos_err_mm=round(1e3 * float(np.linalg.norm(end[0] - poses_[index][0])), 3),
                       min_gap_mm=round(1e3 * min(gap_of(q, A, B, D, R) for q in d), 2),
                       inside_limits=bool((d >= q_lo - 1e-9).all() and (d <= q_hi + 1e-9).all()))
        print('   ' + json.dumps(out))
