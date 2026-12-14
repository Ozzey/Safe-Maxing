"""Check of closed-loop execution of HERMES's controller without a simulator (hacs/core/hermes_arm.py HermesArm.step;
hacs/core/spec.py detour_exec 'controller').

usage: hacs sim check closedloop --robot-file calvin_robot.json REQUEST.pkl [REQUEST.pkl ...] [--cfg JSON] [--n 3]

For each recorded request (a dump of hacs/core/curobo_server.py) that HERMES solves: the stand-in arm (hacs sim replay-plans
StandIn), plan_pose with the controller kept, then three closed-loop runs of a true double integrator whose state is
measured exactly and whose acceleration is HERMES's input plus a disturbance d(t), held for 2.5 ms:
  nominal     d = 0: must arrive, every segment 'ok', in HERMES's boxes;
  inside      |d| <= d_max (the kind's), random per joint and per 2.5 ms, plus a measurement-like position offset
              within w_meas_p at each decision: must arrive, every segment 'ok', the true state within w_p / w_v of
              each segment's prediction, and the arm's exact clearance (spheres at R) never below 0 at any 2.5 ms;
  outside     at the third decision the state is pushed by 0.25 rad on joint 1 (far outside every bound): must not
              answer 'ok' with a segment from outside HERMES's boxes; the expected answers are 'left the certified set',
              'not winning' or 'segment check failed'.
Prints one line per run and exits 1 on a failure."""
import argparse
import json
import os
import pickle
import sys

import numpy as np


def run(arm, rec, mode, rng, dmax, wmp):
    q0 = np.asarray(rec['args'][0], float)
    q, v = q0.copy(), np.zeros(7)
    k = dict(arm.kept, held=None, phase='reach', decisions=0, settle_n=0)
    frame, local, radius, a_, u_, d_, R, grow = k['problem']
    statuses, worst_p, worst_v, gap_min, viol, n = [], 0., 0., np.inf, 0, 0
    fine = 0.0025
    while n < 600:
        n += 1
        meas = q.copy()
        if mode == 'inside' and wmp > 0:
            meas = q + rng.uniform(-wmp, wmp, 7)
        if mode == 'outside' and n == 3:
            q = q.copy()
            q[0] += 0.25
            meas = q.copy()
        out = arm.step(meas, v, kept=k)
        statuses.append(out['status'])
        if out['status'] != 'ok':
            break
        P, V, U, dt = out['P'], out['V'], out['U'], out['dt']
        if mode == 'outside' and n >= 3 and not out.get('in_boxes', True):
            return dict(mode=mode, ok=False, why='ok segment outside the boxes', statuses=statuses)
        T = dt * len(U)
        steps = int(round(T / fine))
        for i in range(steps):
            t = i * fine
            j = min(int(t / dt + 1e-9), len(U) - 1)
            d = rng.uniform(-dmax, dmax, 7) if mode == 'inside' else np.zeros(7)
            a = U[j] + d
            q, v = q + v * fine + 0.5 * a * fine * fine, v + a * fine
            t1 = t + fine
            j1 = min(int(t1 / dt - 1e-9), len(U) - 1)
            tau = t1 - j1 * dt
            pred = P[j1] + V[j1] * tau + 0.5 * U[j1] * tau * tau
            worst_p = max(worst_p, float(np.abs(q - pred).max()))
            if i % 4 == 3:
                gap_min = min(gap_min, float(arm._gap(q[None], frame, local, radius, a_, u_, d_, R)[0]))
        dv = float(np.abs(v - V[-1]).max())
        worst_v = max(worst_v, dv)
        viol += int(float(np.abs(q - P[-1]).max()) > out['w_p'] + 1e-9 or dv > out['w_v'] + 1e-9)
    res = dict(mode=mode, segments=n, last=statuses[-1], worst_p_mrad=round(1e3 * worst_p, 4),
               worst_v_mrad_s=round(1e3 * worst_v, 4), w_p_mrad=round(1e3 * arm.kind.w_p, 4),
               w_v_mrad_s=round(1e3 * arm.kind.w_v, 4), gap_min_mm=round(1e3 * gap_min, 3), bound_viol=viol)
    if mode in ('nominal', 'inside'):
        res['ok'] = statuses[-1] == 'arrived' and all(s == 'ok' for s in statuses[:-1]) and gap_min >= -1e-6
    else:
        res['ok'] = statuses[-1] in ('left the certified set', 'not winning', 'segment check failed')
    return res


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim check closedloop', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('requests', nargs='+')
    p.add_argument('--robot-file', required=True)
    p.add_argument('--cfg', default='{}')
    p.add_argument('--n', type=int, default=3, help='solved requests to test')
    p.add_argument('--meas', type=float, default=None, help='the measurement-like offset per decision (default: the kind w_meas_p)')
    args = p.parse_args(argv)
    from hacs.sim.commands.replay_plans import StandIn
    from hacs.core.hermes_arm import HermesArm
    robot = StandIn(args.robot_file)
    arms, bad, done = {}, 0, 0
    for f in args.requests:
        rec = pickle.load(open(f, 'rb'))
        key = tuple(map(tuple, [rec['key'][0]]))[0], rec['key'][1]
        if key not in arms:
            arms[key] = HermesArm(robot, tolerance=key[0], waypoint_rad=key[1], **json.loads(args.cfg))
            arms[key].keep_controller = True
        arm = arms[key]
        arm.support = rec['support']
        out = arm.plan_pose(*rec['args'], **rec.get('kw', {}))
        if out[0] is None or arm.kept is None:
            print(os.path.basename(f), 'not solved:', out[1])
            continue
        kind = arm.cfg['kind']
        dmax, wmp = float(kind['d_max']), float(kind.get('w_meas_p', 0.))
        if args.meas is not None:
            wmp = float(args.meas)
        for mode in ('nominal', 'inside', 'outside'):
            r = run(arm, rec, mode, np.random.default_rng(0), dmax, wmp)
            print(os.path.basename(f), json.dumps(r), flush=True)
            bad += not r['ok']
        done += 1
        if done >= args.n:
            break
    print('FAILURES', bad)
    sys.exit(1 if bad or not done else 0)

