"""hacs real check server: checks of the torque-server path (hacs/real/torque_server.py) without the robot: the
torque server in mock mode (started here: hacs real server --mock, server/fr3_hacs.yaml) and
  1. the protocol: the packet sizes against the server's --print-protocol;
  2. the link: the joint episode started; a path run to its end (reference exactly there); a symbolic detour by a
     scripted controller (its decision states = the exact double integrator of its inputs, staged at period starts);
     a pause and a resume; no missed decisions;
  3. HERMES's detours (hacs/core/hermes_arm.py, the real FR3 model and the cell's table) on problems made from the
     recorded real episodes as hacs real check hermes makes them (a 6 cm box ahead of the arm's plan), each run by the
     link from the server's reference at rest: its status, the decisions' timing, misses, and the whole arm's margin to
     the required distance (Geometry.gap against the box: the reference and the measured joints every 20 ms); --busy
     keeps the main thread computing gaps meanwhile (the interpreter lock against the link's thread).
    hacs real check server [--detours 6] [--busy] [--seed 1]
"""
import argparse
import glob
import json
import subprocess
import time
import types
from pathlib import Path

import numpy as np

from hacs import config

from hacs.core.detour import Geometry
from ..torque_server import CONTROL, JOINT, PERIOD_S, STATE, ServerLink

HOME = [-0.00633, -0.99146, 0.02246, -2.68242, 0.05889, 1.69572, 0.88545]


def protocol(binary):
    sizes = json.loads(subprocess.run([str(binary), '--print-protocol'], capture_output=True, text=True, check=True).stdout)
    ok = (sizes['state'], sizes['control'], sizes.get('joint')) == (STATE.size, CONTROL.size, JOINT.size)
    print('1. protocol: server %s, here state %d control %d joint %d: %s' % (sizes, STATE.size, CONTROL.size, JOINT.size,
                                                                           'ok' if ok else 'MISMATCH'))
    return ok


def link_check(link):
    ok = True
    link.control('start_joint')
    s = link.wait_mode(('joint',), 1.)
    q0 = s.q_ref.copy()
    pts = q0 + np.outer(np.linspace(0, 1, 16)[1:], np.r_[0.15, 0, 0, -0.1, 0, 0, 0])
    link.path(s.t + PERIOD_S * np.arange(1, 16), pts)
    time.sleep(0.6)
    s = link.latest()
    off = float(np.abs(s.q_ref - pts[-1]).max())
    ok &= off < 1e-9
    u0 = np.r_[0.8, -0.5, 0.3, 0.6, 0, 0, -0.4]
    calls = []

    def control(q, v):
        calls.append((q.copy(), v.copy()))
        k = len(calls) - 1
        return (None, 'done') if k >= 8 else ((u0 if k < 4 else -u0), 'run')
    link.symbolic(control, 5)
    end = time.perf_counter() + 3.
    while link.sym['status'] is None and time.perf_counter() < end:
        time.sleep(0.01)
    q, v = calls[0]
    worst = 0.
    for k in range(1, len(calls)):
        u = u0 if k - 1 < 4 else -u0
        q, v = q + v * 0.1 + 0.5 * u * 0.01, v + u * 0.1
        worst = max(worst, np.abs(calls[k][0] - q).max(), np.abs(calls[k][1] - v).max())
    ok &= link.sym['status'] == 'done' and worst < 1e-9
    calls.clear()

    def control2(q, v):
        calls.append(1)
        return (u0 if len(calls) <= 3 else np.zeros(7)), ('run' if len(calls) < 12 else 'done')
    link.symbolic(control2, 5)
    time.sleep(0.25)
    link.pause(True)
    time.sleep(0.3)
    rest = float(np.abs(link.latest().dq_ref).max())
    link.pause(False)
    end = time.perf_counter() + 3.
    while link.sym['status'] is None and time.perf_counter() < end:
        time.sleep(0.01)
    s = link.latest()
    ok &= rest < 1e-9 and link.sym['status'] == 'done' and s.deadline_misses == 0
    print('2. link: path end %.1e rad; scripted detour %s, decision states off the double integrator %.1e; paused to '
          '%.1e rad/s, resumed: %s; misses %d, answers within %.2f ms: %s'
          % (off, 'done', worst, rest, link.sym['status'], s.deadline_misses, link.stats['answer_ms_max'], 'ok' if ok else 'FAILED'))
    link.brake()
    time.sleep(0.3)
    link.control('stop')
    link.wait_mode(('hold',), 5.)
    return ok


def detours(link, n, busy, seed):
    from ..arm import RealFranka
    from ..environment import RealEnvironment
    from .hermes import make_problem
    from hacs.core.detour import planner_class, planner_options
    from hacs.core.spec import REAL_TASKS, Spec
    robot = RealFranka(json.loads((config.CELL / 'camera_calibration.json').read_text())['T_ee_cam_cam_1'])
    table = json.loads((config.CELL / 'table_plane.json').read_text())
    spec = Spec.for_task('real_' + REAL_TASKS[0])
    fake = types.SimpleNamespace(info=dict(table=table, table_up=table['up'], table_origin=table['origin']), _support=None)
    g = Geometry(types.SimpleNamespace(robot_model=robot))
    clearance, fingers = float(spec.planning_clearance), np.array([0.04, 0.04])
    paths = [(f, q) for f, q in ((f, np.array([r['q'] for r in (json.loads(Path(f).read_text()).get('trace') or []) if 'q' in r], float))
                                 for f in sorted(glob.glob(str(config.RESULTS / 'real' / 'hacs_*' / 'episode_*.json')))) if len(q) > 20]
    if not paths:
        print('3. detours: no recorded episodes (results/real/hacs_*): skipped')
        return True
    rng = np.random.default_rng(seed)

    arm = planner_class('hermes')(robot, tolerance=tuple(spec.detour_pose_tolerance), waypoint_rad=spec.detour_waypoint_rad,
                                  **planner_options(spec))
    arm.keep_controller = True
    arm.support = RealEnvironment.support_boxes(fake)
    ok, done, tried = True, 0, 0
    while done < n and tried < 10 * n:
        pr = make_problem(rng, paths, g, spec, fingers, moving=False)
        if pr is None:
            continue
        tried += 1
        link.control('goto', q_target=pr['q0'])
        try:
            link.wait_mode(('moving',), 1.)
        except RuntimeError:
            continue
        link.wait_mode(('hold',), 30.)
        link.control('start_joint')
        q0 = link.wait_mode(('joint',), 1.).q_ref.copy()
        if g.gap(q0, fingers, g.at(pr['shapes'], 0.), clearance) < 0.:
            link.control('stop')
            link.wait_mode(('hold',), 5.)
            continue
        arm.reset_seed()
        began = time.perf_counter()
        path, status, _ = arm.plan_pose(q0, [arm.hand_pose(dict(pr['plan'])[j], fingers) for j in pr['after']], fingers,
                                        pr['shapes']['a'], pr['shapes']['b'], pr['reach'], pr['need'],
                                        configs=pr['configs'])
        plan_s = time.perf_counter() - began
        if path is None:
            print('   plan: %s (%.2f s)' % (status, plan_s))
        else:
            link.symbolic(arm.controller(), int(round(arm.decision_s / PERIOD_S)))
            refs, meas, seen = [], [], -1
            end = time.perf_counter() + 15.
            while link.sym['status'] is None and time.perf_counter() < end:
                if busy:
                    for _ in range(5):
                        g.gap(link.latest().q, fingers, pr['sweep'], clearance)
                s = link.latest()
                if s.seq != seen:
                    seen = s.seq
                    refs.append(s.q_ref.copy())
                    meas.append(s.q.copy())
                if not busy:
                    time.sleep(0.002)
            time.sleep(0.3)
            s, d = link.latest(), link.sym
            m_ref = min(g.gap(q, fingers, pr['sweep'], clearance) for q in refs) - pr['allowed']
            m_arm = min(g.gap(q, fingers, pr['sweep'], clearance) for q in meas) - pr['allowed']
            good = d['status'] == 'done' and s.deadline_misses == 0 and m_ref >= -1e-4
            ok &= good
            print('   %s: plan %.2f s, ran %.2f s, %d decisions (max %.1f ms), misses %d; margin (m): planned %.4f, '
                  'reference %.4f, arm %.4f; arm from reference max %.4f rad; at the goal %.1e rad'
                  % (d['status'], plan_s, len(refs) * PERIOD_S, d['decisions'], d['decision_ms_max'], s.deadline_misses,
                     ((arm.stats[-1] if arm.stats else {}).get('gap_mm') or np.nan) / 1e3, m_ref, m_arm,
                     max(np.abs(a - b).max() for a, b in zip(refs, meas)), np.abs(s.q_ref - arm.dense[-1]).max()), flush=True)
            done += 1
            link.brake()
            time.sleep(0.2)
        link.control('stop')
        link.wait_mode(('hold',), 5.)
    print('3. detours (%s main thread): %d run: %s' % ('busy' if busy else 'idle', done, 'ok' if ok else 'FAILED'))
    return ok


def main(argv):
    p = argparse.ArgumentParser(prog='hacs real check server', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--detours', type=int, default=6)
    p.add_argument('--busy', action='store_true')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args(argv)
    binary = config.SERVER_BINARY
    server = config.spawn('host', ['-m', 'hacs', 'real', 'server', '--mock', '--mock-q', *map(str, HOME), '--seconds', '900'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    link = None
    try:
        time.sleep(1.)
        ok = protocol(binary)
        link = ServerLink()
        link.latest(3.)
        ok &= link_check(link)
        if a.detours:
            ok &= detours(link, a.detours, a.busy, a.seed)
    finally:
        if link is not None:
            link.close()
        server.terminate()
        server.wait(5)
    print('all checks passed' if ok else 'CHECKS FAILED')
    return 0 if ok else 1
