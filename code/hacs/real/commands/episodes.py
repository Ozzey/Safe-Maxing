"""Episodes on the real FR3 (hacs/real/environment.py, 'real_<task>'): a policy (hacs/real/policies.py load_policy)
executed by a method ('native': the policy alone; 'hacs': ours, hacs/core/method.py HACS, its detours planned by
--planner hermes | curobo), one episode at a time, the operator setting each one up and judging it. The arm (--arm): the
torque server ('server', the default with HERMES; hacs real server must be running) or the teleoperation software
('teleop', the default with cuRobo; hacs real side --arm teleop runs it). The robot side (hacs real side: cameras, the
bridge; --tracker <host> for EdgeTAM on another PC) must be running; cuRobo: the one kept running by hacs real
curobo-server when HACS_CUROBO_ADDRESS names it, else built here.

Per episode: the arm goes to its home joints; the operator places the obstacle (if any) and clicks it on the bridge's
page (http://localhost:8790), types a note and Enter; then the episode runs. While it runs, a line typed here:
    s   success (ends it)            f   failure (ends it)
    c   the arm touched the obstacle while moving (recorded; goes on)
    q   abort (ends it, unscored, and the run)
and it ends by itself at the time cap (spec horizon) or without hand progress for spec stall_s. The loop per policy period
(hacs/core/interface.py): the method asks for plans, the policy samples them, the method steps the environment, with one
environment and the policy in this process; every period's trace (trace_period) and its sampling and step times are
kept.
--preview: everything runs, but the arm holds still (the torque server: every command a brake; the teleoperation: every
command sent disabled): the policy's inputs, HACS's decisions against the tracked obstacle and the timing can be checked
without motion.

Writes results/real/<name>/episode_<k>.json (the row: Environment.metrics, the method's numbers and log, the trace, the
operator's note and verdict) and results/real/<name>/summary.json.

usage: hacs real eval --task real_open_the_microwave --policy <name | kind:path | path> --method native|hacs \\
           [--planner hermes|curobo] [--arm server|teleop] --episodes 10 --name <run> [--preview] [--steps 10]
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

from hacs import config

from hacs.core.interface import trace_period
from hacs.core.methods import METHODS
from hacs.core.spec import REAL_TASKS, Spec

from ..environment import make_environment
from ..variants import ARMS, METHODS as METHODS_REAL, PLANNERS, variant
from ..policies import load_policy, resolve

SEED0 = 910000


def keys():
    """Lines typed by the operator, as they come."""
    lines = queue.Queue()

    def read():
        for line in sys.stdin:
            lines.put(line.strip().lower())
    threading.Thread(target=read, daemon=True).start()
    return lines


def plain(x):
    """JSON-ready copy of a row (numpy arrays and numbers as lists and floats)."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def episode(env, method, policy, seed, lines, spec, on_period=None, record=None):
    """One episode; returns (row, aborted). lines: a queue of the operator's keys (s, f, c, q); on_period(period): called with
    each period's trace entry (the web page's live view); record: a folder for everything else of the episode (frames,
    robot and server states, obstacle, observations, 1 kHz telemetry: hacs/real/record.py; 'recording' in the row). An
    episode that fails ends as 'error' with its message and traceback in the row (what it recorded kept), aborted."""
    recording = record is not None and hasattr(env, 'record_start')
    if recording:
        env.record_start(record)
    trace = []
    try:
        row, aborted = _episode(env, method, policy, seed, lines, spec, on_period, trace)
    except Exception as error:
        import traceback
        try:
            env.hold()
        except Exception:
            pass
        try:
            metrics = env.metrics()
        except Exception:
            metrics = {}
        try:
            meth = method.episode()
        except Exception:
            meth = {}
        row, aborted = dict(metrics, method=meth, ended='error', error=repr(error), traceback=traceback.format_exc(),
                            trace=trace), True
    finally:
        kept = env.record_stop() if recording else None
    if kept is not None:
        row['recording'] = kept
    return row, aborted


def _episode(env, method, policy, seed, lines, spec, on_period, trace):
    method_info = method.reset(env)
    seen = method.observations()
    policy.reset(0, seen[0], seed)
    for obs in seen[1:]:
        policy.observe(0, obs)
    seen_log, verdict, aborted = 0, None, False
    while True:
        detouring = getattr(method, 'path', None) is not None
        wanted = method.want()
        began = time.perf_counter()
        plan = policy.sample([(0, wanted)])[0] if wanted else None
        sampled = time.perf_counter()
        info = method.step(env, plan)
        stepped = time.perf_counter()
        for obs in method.observations():
            policy.observe(0, obs)
        if detouring and getattr(method, 'path', None) is None and hasattr(policy, 'clear'):
            policy.clear(0)                              # (a detour ended: a policy's own memory of the plan before it,
                                                         # BAKU's chunks, is from where the arm was then: hacs/real/baku.py)
        period, seen_log = trace_period(env, method, info, seen_log)
        period.update(sample_ms=round(1000 * (sampled - began), 1) if wanted else None, step_ms=round(1000 * (stepped - sampled), 1))
        if wanted:                                           # (the policy's sampled plans: (samples, horizon, 7))
            period['plan'] = np.round(np.asarray(plan, float), 5).tolist()
        trace.append(period)
        if on_period is not None:
            on_period(period)
        while not lines.empty():
            key = lines.get()
            if key == 'c':
                env.set_label(contact=True)
                print('  contact recorded', flush=True)
            elif key in ('s', 'f', 'q'):
                verdict = key
        if verdict == 's':
            env.set_label(success=True)
        stuck = env.time - env.progress['time'] >= spec.stall_s
        ended = ('aborted' if verdict == 'q' else 'success' if verdict == 's' else 'failure' if verdict == 'f'
                 else 'stuck' if stuck else 'time cap' if env.periods >= spec.horizon else None)
        if ended is not None:
            env.hold()
            aborted = ended == 'aborted'
            return dict(env.metrics(), method=method.episode(), method_reset=method_info, ended=ended, trace=trace), aborted


def warm_up(env, method, policy):
    """The first sampling and the first detour plan (HERMES's axis games, cuRobo's kernels) before any episode, at the
    arm's pose now, nothing sent to the robot. cuDNN's auto-tuning off: with it on, the policy's first sample tuned its convolutions for
    11.8 s (0.1 s with it off; 48 ms per sample after either way: 2026-12-02)."""
    import torch
    torch.backends.cudnn.benchmark = False
    env._read()
    obs = env.observation()
    policy.reset(0, obs, 0)
    policy.sample([(0, 1)])
    arm = getattr(method, 'curobo', None)
    if arm is not None:
        warm_planner(env, arm)


def warm_planner(env, arm):
    q, _, fingers = env.joint_state()      # (a still and a moving obstacle 15 cm from the hand, several goal poses)
    hand = env.robot_model.flange(q)[0]
    a, b = (hand + [0.15, -0.05, 0.]).reshape(1, 3), (hand + [0.15, 0.05, 0.]).reshape(1, 3)
    goals = [arm.hand_pose(q + d, fingers) for d in np.linspace(-0.05, 0.05, 4)[:, None] * np.ones(7)]
    arm.support = env.support_boxes()
    for v in (np.zeros((1, 3)), np.array([[-0.05, 0., 0.]])):
        arm.plan_pose(q, goals, fingers, a, b, v, np.array([0.06]))


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs real eval', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=['real_' + t for t in REAL_TASKS])
    p.add_argument('--policy', required=True)
    p.add_argument('--method', default='hacs', choices=METHODS_REAL)
    p.add_argument('--planner', default='hermes', choices=PLANNERS, help="hacs's detour planner (default hermes)")
    p.add_argument('--arm', default=None, choices=tuple(ARMS),
                   help="the arm's command path: the torque server or the teleoperation (default: teleop with cuRobo, "
                        "else server)")
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--name', required=True)
    p.add_argument('--steps', type=int, default=10, help='denoising steps (DDIM) of a diffusion policy')
    p.add_argument('--preview', action='store_true', help='no motion: every command a brake (the arm holds)')
    p.add_argument('--start', type=int, default=0, help='index of the first episode (a resumed run)')
    args = p.parse_args(argv)
    try:
        arm, changes = variant(args.planner, args.arm)
    except ValueError as error:
        p.error(str(error))
    spec = Spec.for_task(args.task, **changes)
    if args.planner != 'curobo':
        os.environ.pop('HACS_CUROBO_ADDRESS', None)
    out = config.RESULTS / 'real' / args.name
    out.mkdir(parents=True, exist_ok=True)
    kind, checkpoint, _ = resolve(args.policy)
    print(f'policy {kind}: {checkpoint}', flush=True)
    policy = load_policy(args.policy, device='cuda', steps=args.steps) if kind == 'dp' else load_policy(args.policy, device='cuda')   # (baku: hacs/real/baku.py)
    env = make_environment(spec)
    env.motion = not args.preview
    method = METHODS[args.method](env)
    method.horizon = getattr(policy, 'Ta', method.horizon)   # (the policy's own action horizon: BAKU 1, the DP 2)
    meta = dict(task=args.task, policy=args.policy, checkpoint=checkpoint, method=args.method, steps=args.steps,
                preview=args.preview, spec=plain(spec.__dict__), bridge=plain(env.info), started=time.strftime('%Y-%m-%d %H:%M:%S'),
                robot=arm)                         # (the arm's command path, as the page records it)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    from ..record import save_run_context
    save_run_context(out)                              # (the code's state and the configs: out/context/)
    print('warming up the policy and the planner ...', flush=True)
    began = time.perf_counter()
    warm_up(env, method, policy)
    print(f'  {time.perf_counter() - began:.0f} s', flush=True)
    lines = keys()
    rows = []
    try:
        for k in range(args.start, args.start + args.episodes):
            print(f'\nepisode {k}: the arm goes home ...', flush=True)
            env.set_scene([])
            env.reset(SEED0 + k)
            while not lines.empty():
                lines.get()
            print('set up the scene (obstacle: place it, click it on http://localhost:8790); type a note and Enter '
                  '(q: stop the run)', flush=True)
            note = lines.get()
            if note == 'q':
                break
            env.set_scene([dict(kind='real', note=note)])
            env.reset(SEED0 + k)                       # (the clock and the episode start now, from home)
            print('running: s success, f failure, c contact, q abort', flush=True)
            row, aborted = episode(env, method, policy, SEED0 + k, lines, spec, record=out / f'episode_{k}')
            row.update(k=k, seed=SEED0 + k, note=note)
            (out / f'episode_{k}.json').write_text(json.dumps(plain(row)))
            if row['ended'] == 'error':
                print(f"  ERROR (episode {k} saved): {row['error']}\n{row['traceback']}", flush=True)
                break
            m = row['method']
            print(f"  {row['ended']}: {row['time_s']:.1f} s, detours {m.get('detours', 0)}, holds {m.get('holds', 0)}, "
                  f"min clearance {row['min_clearance_m']}, stale holds {row['holds_stale']}, late {row['late_commands']}", flush=True)
            if aborted:
                break
            rows.append(row)
    finally:
        env.hold()
        env.close()
    if rows:
        done = [r for r in rows if r['ended'] != 'aborted']
        summary = dict(episodes=len(done), success=sum(r['success'] for r in done),
                       contact_moving=sum(bool(r['obstacle_moving']) for r in done),
                       detours=sum(r['method'].get('detours', 0) for r in done), holds=sum(r['method'].get('holds', 0) for r in done),
                       median_time_s=float(np.median([r['time_s'] for r in done if r['success']])) if any(r['success'] for r in done) else None,
                       min_clearance_m=min((r['min_clearance_m'] for r in done if r['min_clearance_m'] is not None), default=None),
                       ended={e: sum(r['ended'] == e for r in done) for e in sorted({r['ended'] for r in done})})
        (out / 'summary.json').write_text(json.dumps(plain(summary), indent=1))
        print(json.dumps(plain(summary), indent=1))
