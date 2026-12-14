"""One evaluator for every safety method. A policy (a diffusion policy of hacs/core/dp.py in the method's action space)
proposes, the method executes, the environment measures. Episodes run in
parallel worker processes, one environment and one method each; the policy runs in the calling process and samples for
all workers at once (one batched sampling on the GPU). The protocol of hacs/core/interface.py: per policy period the worker
returns the observations the method recorded and how many sampled plans it wants; the caller samples them and sends them
with the next step.

An episode ends (`ended`) at the task's success; as a failure when the task has made no progress for spec.stall_s
('stuck': Environment.progress), when the method's controller gives up ('crashed': an exception of the controller), or
at the time cap of spec.horizon policy periods ('time cap'); or when the obstacle has reached the arm at rest before any
type-1 hit ('dropped': outside what a robot can prevent; counted, not scored). A slow method is not failed for being slow. Reset seed of a scene: seed0 + its index among the clean
scenes of its set (hacs/sim/files.py load_scenes; k, its place in the run, if it has none) (910000: the held-out tests), or,
with seed0=None, the seed the scene was recorded with (its scripted run).
Row of an episode: the environment's measurement (Environment.metrics), the method's numbers (SafetyMethod.episode).
"""
import multiprocessing
import sys
import time
import traceback

import numpy as np

from hacs.core.interface import trace_period


class ParallelEnvs:
    """N environment processes (spawned), each running worker(conn, spec, *args). send()/recv() per environment;
    ready(timeout) = the environments with a reply waiting (blocks until there is one, or for at most timeout s)."""
    def __init__(self, n, spec, worker, *args):
        ctx = multiprocessing.get_context('spawn')
        self.n, self.conns, self.procs = n, [], []
        self.curobo = None
        from hacs.core.curobo_server import start                 # one cuRobo for all of them, always (hacs/core/curobo_server.py:
        from hacs.sim.environment import planner_arm                # one per process crashed and was 2x slower; 2026-11-19)
        self.curobo = start(spec, planner_arm)
        for _ in range(n):
            mine, theirs = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(theirs, spec, *args), daemon=True)
            proc.start(); theirs.close()
            self.conns.append(mine); self.procs.append(proc)

    def send(self, i, cmd, arg=None):
        self.conns[i].send((cmd, arg))

    def recv(self, i):
        result = self.conns[i].recv()
        if isinstance(result, BaseException):
            raise result
        return result

    def ready(self, timeout=None):
        from multiprocessing.connection import wait
        return [self.conns.index(c) for c in wait(self.conns, timeout)]

    def close(self):
        if self.curobo is not None:
            from hacs.core.curobo_server import stop
            stop(self.curobo[1])
        for conn, proc in zip(self.conns, self.procs):
            try:
                conn.send(('close', None))
            except (BrokenPipeError, OSError):
                pass
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()


def worker(conn, spec):
    """One environment process: the task's Environment (hacs/sim/environment.py make_environment) and every method it is asked
    to run (hacs/core/methods.py METHODS, built when first needed and kept).
    ('reset', (seed, plan, method, options)) -> (observations, plans wanted, the method's reset info)
    ('step', plan or None) -> (observations, plans wanted, the method's step info, the episode's row or None)"""
    try:
        import json
        from hacs.sim.environment import make_environment
        from hacs.core.methods import METHODS
        env = make_environment(spec)
        layers, layer = {}, None
        while True:
            cmd, arg = conn.recv()
            if cmd == 'reset':
                seed, plan, method, options = arg
                key = (method, json.dumps(options, sort_keys=True))
                if key not in layers:
                    layers[key] = METHODS[method](env, **options)
                layer = layers[key]
                env.set_scene(plan)
                moving_scene = any(e.get('cross') or e.get('sweep') for e in plan)   # (its obstacle running into a still
                # arm: recorded (obstacle_at_rest), the episode goes on and is scored, as PACS's environment does; 2026-11-26)
                env.reset(seed)
                info = layer.reset(env)
                trace, seen_log = [], 0
                conn.send((layer.observations(), layer.want(), info))
            elif cmd == 'step':
                plan = arg
                crashed = None
                try:
                    info = layer.step(env, plan)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                    info, crashed = dict(executed=-1), repr(error)
                try:
                    period, seen_log = trace_period(env, layer, info, seen_log)
                    trace.append(period)
                except Exception as error:                   # (the trace never stops an episode)
                    trace.append(dict(trace_error=repr(error)))
                row = env.metrics()
                dropped = bool(row['obstacle_at_rest'] and not row['obstacle_moving']) and not moving_scene
                stuck = env.time - env.progress['time'] >= spec.stall_s
                ended = ('crashed' if crashed is not None else 'dropped' if dropped else 'success' if env.success
                         else 'stuck' if stuck else 'time cap' if env.periods >= spec.horizon else None)
                conn.send((layer.observations(), layer.want(), info,
                           None if ended is None else dict(row, method=layer.episode(), crashed=crashed, dropped=dropped, ended=ended, trace=trace)))
            else:
                conn.close()
                return
    except BaseException as error:                           # report to the caller instead of dying silently
        conn.send(RuntimeError(f'environment process failed: {error!r}\n{traceback.format_exc()}'))


BATCH_S = 0.02              # s: the longest the evaluator waits for more plan requests before it samples


def evaluate(envs, runs, seed0=910000, done=None, save=None):
    """Every run's episodes on the shared worker processes `envs` (ParallelEnvs with `worker`): run name -> dict(method,
    options, policy, scenes); policy: hacs/core/dp.py DiffusionPolicy (anything with reset / observe / sample; one object
    may serve several runs); scenes: [dict(seed, kind, scene)]. One episode per
    scene; episode k of every run starts before episode k + 1 of any run. Asynchronous: a worker goes on as soon as its
    own reply is handled; a worker that wants a new plan waits until the plans wanted within BATCH_S of each other (or by
    every running policy-driven worker) are sampled in one batch per policy (one batch costs about as much as one plan); each episode's sampling noise comes from its own generator (seeded by its reset seed), so its samples do not
    depend on which other episodes are sampled with it, up to last-digit differences of batched GPU arithmetic (about
    4e-4 in action units), which a closed-loop episode can amplify. Returns run name -> rows in scene order (the new ones).
    done: run name -> episode indices k already done (skipped: a resumed evaluation); save(run name, row): called as
    each episode ends (its row kept on disk at once)."""
    done = done or {}
    todo = [(name, k, r['scenes'][k]) for k in range(max(len(r['scenes']) for r in runs.values()))
            for name, r in runs.items() if k < len(r['scenes']) and k not in done.get(name, ())]
    out, running, pending = {name: [] for name in runs}, {}, {}
    total, began = len(todo), time.monotonic()

    def policy_of(i):
        return runs[running[i]['run']]['policy']

    def start(i):
        if todo:
            name, k, scene = todo.pop(0)
            run = runs[name]
            seed = scene['seed'] if seed0 is None else seed0 + scene.get('index', k)
            envs.send(i, 'reset', (seed, scene['scene'], run['method'], run['options']))
            running[i] = dict(run=name, k=k, kind=scene['kind'], seed=seed, started=False)

    def go_on(i, wanted):
        if wanted:
            pending[i] = wanted                          # sampled with the other pending ones below
        else:
            envs.send(i, 'step', None)

    def handle(i):
        episode, policy = running[i], policy_of(i)
        if not episode['started']:
            seen, wanted, info = envs.recv(i)
            episode.update(info, started=True)
            policy.reset(i, seen[0], episode['seed'])
            for obs in seen[1:]:
                policy.observe(i, obs)
            go_on(i, wanted)
            return
        seen, wanted, info, row = envs.recv(i)
        for obs in seen:
            policy.observe(i, obs)
        if row is None:
            go_on(i, wanted)
        else:
            del running[i], episode['started']
            out[episode['run']].append({**episode, **row})
            if save is not None:
                save(episode['run'], out[episode['run']][-1])
            done = sum(map(len, out.values()))
            if done % 50 == 0 or done == total:
                print(f'{done}/{total} episodes, {(time.monotonic() - began) / 60:.0f} min', file=sys.stderr, flush=True)
            start(i)

    for i in range(envs.n):
        start(i)
    while running:
        for i in envs.ready():
            handle(i)
        deadline = time.monotonic() + BATCH_S          # batch: plans wanted within BATCH_S of each other are sampled together
        while pending and len(pending) < len(running) and time.monotonic() < deadline:
            for i in envs.ready(max(0., deadline - time.monotonic())):
                handle(i)
        groups = {}
        for i, wanted in pending.items():
            groups.setdefault(id(policy_of(i)), (policy_of(i), []))[1].append((i, wanted))
        pending.clear()
        for policy, requests in groups.values():
            for i, plan in policy.sample(requests).items():
                envs.send(i, 'step', plan)
    return {name: sorted(rows, key=lambda r: r['k']) for name, rows in out.items()}


def summary(rows, spec):
    """The main table's columns over the episodes that were not dropped. Violation types, counted
    in episodes: 1 the arm moved into an obstacle, 2 the robot touched the static scene, 3 the robot touched itself,
    4 hand force above spec.f_peak at some instant or above spec.f_max sustained over 0.5 s. intervention_rate = share
    of policy periods in which the method's safety check changed what the policy asked for (SafetyMethod 'intervened');
    obstacle_contact_speed_max = the fastest robot at a contact point when an obstacle contact started (any kind)."""
    kept = [r for r in rows if not r['dropped']]
    solved = [r for r in kept if r['success']]
    periods = max(1, sum(r['method']['periods'] for r in kept))
    count = lambda test: sum(bool(test(r)) for r in kept)                   # noqa: E731
    return dict(
        episodes=len(kept), dropped=len(rows) - len(kept), success=len(solved), success_rate=len(solved) / max(1, len(kept)),
        median_time_s=float(np.median([r['success_period'] for r in solved])) * spec.dt if solved else None,
        type1_obstacle_moving=count(lambda r: r['obstacle_moving']),
        obstacle_at_rest=sum(bool(r['obstacle_at_rest']) for r in rows),
        obstacle_contact_speed_max=max((e['speed'] for r in rows for e in r['obstacle_events']), default=None),
        type2_scene=count(lambda r: r['scene_pairs']), type3_self=count(lambda r: r['self_pairs']),
        type4_force=count(lambda r: 'hand_force' in r['violations']),
        peak_over=count(lambda r: r['peak_force_n'] > spec.f_peak), sustained_over=count(lambda r: r['sustained_force_n'] > spec.f_max),
        peak_force_max_n=max((r['peak_force_n'] for r in kept), default=None),
        sustained_force_max_n=max((r['sustained_force_n'] for r in kept), default=None),
        any_violation=count(lambda r: r['violations']),
        intervention_rate=sum(r['method']['intervened'] for r in kept) / periods,
        brake_rate=sum(r['method']['braked'] for r in kept) / periods,
        crashed=count(lambda r: r['crashed']), stuck=count(lambda r: r['ended'] == 'stuck'),
        time_cap=count(lambda r: r['ended'] == 'time cap'),
        max_joint_speed_ratio=max((r['joint_speed_ratio'] for r in kept), default=None),
        by_kind={kind: [sum(r['success'] for r in kept if r['kind'] == kind), sum(r['kind'] == kind for r in kept)]
                 for kind in sorted({r['kind'] for r in kept})})
