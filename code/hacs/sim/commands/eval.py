"""Safety methods with their policies on a scene set, one episode per scene, all runs at once on one pool of worker
processes (hacs/sim/evaluate.py: episode k of every run starts before episode k + 1 of any run, so every worker stays busy
until the last episodes).

usage: hacs sim eval SCENES (--method native|hacs|pacs --policy POLICY | --run NAME METHOD POLICY [--run ...])
                   --task calvin_<task>|isaac_<task> [--planner curobo|hermes]
                   [--out results/sim/<task>] [--seconds 180] [--envs N] [--kinds all] [--episodes N] [--samples 4]
                   [--seed0 910000 | scene] [--set NAME=VALUE ...] [--shard K/N | --merge N]
SCENES: scene-set tags, comma-separated (the clean rows of data/sim/scenes/<tag>.jsonl); --episodes: only the first N.
--method M --policy POLICY: one run named M (native = the policy alone, hacs = OUR METHOD, pacs = PACS with its SSM
shield), the same as --run M <its hacs/core/methods.py name> POLICY (native, hacs, pacs-ssm).
--planner: the detour's path planner of hacs (hacs/core/spec.py detour_planner; default curobo), the same as
--set detour_planner="<planner>" (recorded in meta 'spec' when it is not the default; --planner hermes: default --out
results/sim/<task>_hermes, so that its files do not replace cuRobo's). It changes only the planner: the other settings
of the reported variants (HERMES's closed-loop execution and own settings, cuRobo's and PACS's overrides, the guard's
speed margin on the moving sets) are hacs sim reproduce's (its SETS and HERMES_ENV), not applied here.
--run: NAME labels the run (its files are <out>/<SCENES>_<NAME>.jsonl and _summary.json, and it is added to
<out>/meta.json); METHOD is one of
hacs/core/methods.py METHODS (hacs = OUR METHOD, native = the policy alone, pacs-ssm); POLICY a checkpoint: a diffusion
policy's .pth or a name in data/sim/policies/POLICIES.json (hacs/core/policies.py load_policy; each
checkpoint is loaded once and samples for every run that uses it), 'demo' (CALVIN: each scene's own recorded
demonstration, hacs/sim/demo_policy.py: a perfect policy, for checking that scenes are solvable), 'planned' (the same with
the obstacle's stretch replaced by the placement's planned path).
Reset seed of the k-th clean scene of a set: seed0 + k (910000: the held-out tests; the same with any --kinds), or with
--seed0 scene the seed the scene was recorded with.
--samples: sequences per plan (our method; the baselines draw one). Every diffusion policy is sampled with 10 DDIM
steps (hacs/core/dp.py). --seconds: the time cap (a
slow method is not failed for being slow: an episode fails when its task stops progressing, hacs/sim/evaluate.py).
--envs: worker processes (default: every core this process may use, minus one for the policy's process).
--set NAME=VALUE: a hacs/core/spec.py setting changed for this evaluation (VALUE in JSON: 0.02, [0.01, 0.1]), e.g. the
detour's planning_clearance, detour_pose_tolerance, detour_waypoint_rad; repeatable; recorded with the run (meta 'spec').
--shard K/N (several allocations, then --merge N): only scenes K, K + N, ... (their reset seeds unchanged); rows to <SCENES>_<NAME>.part<K>of<N>.jsonl.
--merge N: no episodes; the N parts of each run into <SCENES>_<NAME>.jsonl (scene order) and its _summary.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from hacs.sim.commands import METHODS, PLANNERS
from hacs.sim.evaluate import ParallelEnvs, evaluate, summary, worker
from hacs.sim.files import DATA, RESULTS, jsonable, load_scenes, record_meta
from hacs.core.spec import SIM_TASKS, Spec


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim eval', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('scenes', help='scene-set tags, comma-separated')
    p.add_argument('--run', nargs=3, action='append', default=[], metavar=('NAME', 'METHOD', 'POLICY'))
    p.add_argument('--method', choices=tuple(METHODS), default=None, help='one run of this method (with --policy)')
    p.add_argument('--policy', default=None, help="the --method run's policy")
    p.add_argument('--planner', choices=PLANNERS, default=None, help="hacs's detour planner (default curobo)")
    p.add_argument('--task', required=True, choices=SIM_TASKS)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--seconds', type=float, default=180.)
    p.add_argument('--envs', type=int, default=max(1, len(os.sched_getaffinity(0)) - 1))
    p.add_argument('--kinds', default='all')
    p.add_argument('--episodes', type=int, default=None)
    p.add_argument('--samples', type=int, default=4, help='action sequences sampled per plan (our method)')
    p.add_argument('--seed0', default='910000')
    p.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', help='a hacs/core/spec.py setting for this run')
    p.add_argument('--shard', default=None, help='K/N: only every N-th scene from the K-th')
    p.add_argument('--merge', type=int, default=None, help='N: merge the N shards of every run')
    p.add_argument('--not-main', action='store_true',
                   help='allow a benchmark scene set that data/sim/scenes/MAIN.json does not list (checks, searches)')
    args = p.parse_args(argv)
    if (args.method is None) != (args.policy is None):
        p.error('--method and --policy go together')
    if args.method is not None:
        args.run.append([args.method, METHODS[args.method], args.policy])
    if not args.run:
        p.error('a run is needed: --method M --policy POLICY or --run NAME METHOD POLICY')
    from hacs.core.methods import METHODS as REGISTRY
    for run in args.run:
        run[1] = METHODS.get(run[1], run[1])
        if run[1] not in REGISTRY:
            p.error(f'--run {run[0]} {run[1]}: the method is one of {", ".join(sorted(set(METHODS) | set(REGISTRY)))}')
    names = [name for name, _, _ in args.run]
    if len(set(names)) != len(names):
        p.error(f'run names must differ: {names}')
    from hacs.sim.files import BENCHMARK_PREFIXES, main_sets
    other = [s for s in args.scenes.split(',') if s.startswith(BENCHMARK_PREFIXES) and s not in main_sets()]
    if other and not args.not_main:
        sys.exit(f'not a main scene set (data/sim/scenes/MAIN.json): {other}; pass --not-main for a check on another set')
    args.out = args.out or RESULTS / (args.task + ('' if args.planner in (None, 'curobo') else f'_{args.planner}'))
    changes = {}
    for item in args.set:
        name, value = item.split('=', 1)
        if name not in Spec.__dataclass_fields__:
            p.error(f'--set {name}: not a hacs/core/spec.py setting')
        value = json.loads(value)
        changes[name] = tuple(value) if isinstance(value, list) else value
    if args.planner is not None:                             # (as --set detour_planner=...; the default is not recorded)
        if changes.get('detour_planner', args.planner) != args.planner:
            p.error(f"--planner {args.planner} and --set detour_planner={changes['detour_planner']!r} differ")
        if args.planner != Spec.__dataclass_fields__['detour_planner'].default:
            changes['detour_planner'] = args.planner
    spec = Spec.for_task(args.task, horizon=int(round(args.seconds / Spec.dt)), **changes)
    scenes = load_scenes(args.scenes.split(','), None if args.kinds == 'all' else args.kinds.split(','))[:args.episodes]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.merge:                                            # the shards (--shard) -> the usual files
        for name, method, checkpoint in args.run:
            parts = [args.out / f'{args.scenes}_{name}.part{k}of{args.merge}.jsonl' for k in range(args.merge)]
            rows = [json.loads(line) for part in parts for line in part.read_text().splitlines()]
            rows.sort(key=lambda r: r['k'])
            meta = json.loads(parts[0].with_suffix('.meta.json').read_text())
            path = args.out / f'{args.scenes}_{name}.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            table = dict(meta, **summary(rows, spec))
            path.with_name(f'{path.stem}_summary.json').write_text(json.dumps(jsonable(table), indent=1) + '\n')
            record_meta(args.out, jsonable(table))
            for part in parts:
                part.unlink(); part.with_suffix('.meta.json').unlink()
            print(json.dumps(jsonable({k: table[k] for k in ('run', 'episodes', 'success', 'median_time_s', 'any_violation')})))
        return
    if args.shard:
        k, n = map(int, args.shard.split('/'))
        scenes = [dict(s, index=s.get('index', i)) for i, s in enumerate(scenes)][k::n]
    policies, runs = {}, {}
    for name, method, checkpoint in args.run:
        options = {}
        if checkpoint in ('demo', 'planned'):                # each CALVIN scene's own (planned) demonstration
            if checkpoint not in policies:
                from hacs.sim.demo_policy import DemoPolicy
                policies[checkpoint] = DemoPolicy(args.scenes.split(','), planned=checkpoint == 'planned')
            policy = policies[checkpoint]
        else:
            if checkpoint not in policies:
                from hacs.core.policies import load_policy
                policies[checkpoint] = load_policy(checkpoint, DATA, device=None, seed=0)
            policy = policies[checkpoint]
        runs[name] = dict(method=method, options=options, policy=policy, checkpoint=checkpoint, scenes=scenes)
    # every finished episode is appended at once to <out>/<scenes>_<run>[.part].episodes.jsonl; an evaluation started again
    # with the same arguments continues from it (the episodes there are not run again); removed when the run's files are written
    part = f'.part{args.shard.replace("/", "of")}' if args.shard else ''
    partial = {name: args.out / f'{args.scenes}_{name}{part}.episodes.jsonl' for name in runs}
    earlier = {name: [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else [] for name, p in partial.items()}
    # what a run's episodes depend on, kept beside its partial file: episodes of other settings are not continued
    # (2026-12-11: the files are named by scene set and run only, e.g. the same for either detour planner)
    planner = dict(kind=spec.detour_planner)
    if spec.detour_planner == 'hermes':
        from hacs.core.hermes_arm import settings
        planner.update(settings())
    for name, run in runs.items():
        now = jsonable(dict(method=run['method'], policy=run['checkpoint'], spec=changes, planner=planner, seconds=args.seconds,
                            seed0=args.seed0, task=args.task, samples=args.samples))
        side = partial[name].with_suffix('.args.json')
        if earlier[name] and side.exists() and json.loads(side.read_text()) != now:
            sys.exit(f'{partial[name]} holds episodes of other settings ({side.name}): another --out, or remove both files')
        side.write_text(json.dumps(now) + '\n')
    if any(earlier.values()):
        print(f'continuing: {sum(map(len, earlier.values()))} episodes already done', file=sys.stderr, flush=True)

    def save(name, row):
        trace = row.pop('trace', None)                    # (each episode's per-period trace: its own gzip file, 2026-11-27)
        if trace is not None:
            import gzip
            with gzip.open(args.out / f'{args.scenes}_{name}{part}.trace.jsonl.gz', 'at') as f:
                f.write(json.dumps(jsonable(dict(k=row.get('k'), seed=row.get('seed'), trace=trace))) + '\n')
        with partial[name].open('a') as f:
            f.write(json.dumps(jsonable(row)) + '\n')
    todo = sum(len(r['scenes']) - len(earlier[n]) for n, r in runs.items())
    envs = ParallelEnvs(max(1, min(args.envs, todo)), spec, worker)
    try:
        new = evaluate(envs, runs, None if args.seed0 == 'scene' else int(args.seed0),
                       done={n: {r['k'] for r in e} for n, e in earlier.items()}, save=save)
    finally:
        envs.close()
    rows = {n: sorted(earlier[n] + new[n], key=lambda r: r['k']) for n in runs}
    for name, run in runs.items():
        path = args.out / f'{args.scenes}_{name}{part}.jsonl'
        with path.open('w') as f:
            for row in rows[name]:
                if args.shard:                                # the scene's place in the whole set
                    row['k'] = k + row['k'] * n
                f.write(json.dumps(jsonable(row)) + '\n')
        meta = dict(run=name, method=run['method'], options=run['options'], policy=run['checkpoint'],
                    inputs=run['policy'].keys, scenes=args.scenes, kinds=args.kinds,
                    task=spec.task, samples=args.samples, steps=run['policy'].steps, seed0=args.seed0,
                    seconds=args.seconds, spec=changes, planner=planner, planning_clearance=spec.planning_clearance,
                    detour_pose_tolerance=list(spec.detour_pose_tolerance), detour_waypoint_rad=spec.detour_waypoint_rad)
        if args.shard:
            path.with_suffix('.meta.json').write_text(json.dumps(jsonable(meta)) + '\n')
            continue
        table = dict(meta, **summary(rows[name], spec))
        path.with_name(f'{path.stem}_summary.json').write_text(json.dumps(jsonable(table), indent=1) + '\n')
        record_meta(args.out, jsonable(table))
        print(json.dumps(jsonable({k: table[k] for k in ('run', 'episodes', 'success', 'median_time_s', 'any_violation')})))
    for p in partial.values():
        p.unlink(missing_ok=True)
        p.with_suffix('.args.json').unlink(missing_ok=True)
