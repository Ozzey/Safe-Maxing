"""The one entry point for the paper's evaluations: a benchmark and a policy with the three methods on every task's scene
sets (data/sim/scenes/MAIN.json), with the settings of the reported runs (SECONDS, SETS, HERMES_ENV below; the
exceptions are listed there).

usage: hacs sim reproduce <calvin|isaac> [dp] [--method hacs native pacs] [--sets none static moving]
                          [--planner curobo|hermes] [--out FOLDER] [--tasks a b ...] [--shard K/N] [--envs N] [--set NAME=VALUE ...]
  --method    hacs = OUR METHOD; native = the policy alone; pacs = PACS (SSM); one or more (also spelled --methods)
  --sets      none = no obstacle; static = a static obstacle; moving = the moving ball
  --out       where the rows go (default results/sim/runs/<benchmark>_<policy>[_<planner>]; relative = in the code folder);
              a set already there is skipped
  --tasks     only these tasks; --shard K/N: only every N-th scene from the K-th (a quick check)
  --envs      parallel environments (default 11 on CALVIN, 4 on Isaac Lab)
  --planner   the detour's path planner of hacs (hacs/core/spec.py detour_planner; default curobo). Another planner's default
              folder is results/sim/runs/<benchmark>_<policy>_<planner> (never cuRobo's: the files are named by set and
              method only). HERMES: the
              settings of its certified runs (closed-loop execution; SETS, HERMES_ENV); check it on recorded requests
              first (hacs sim replay-plans, HACS_PLAN_DUMP).
  --set       further hacs/core/spec.py fields for hacs (repeatable)
With --planner hermes the hacs runs get HERMES_ENV's HACS_HERMES_CFG and HERMES_THREADS=1, replacing any value of
those two variables in this environment (HERMES's settings of the recorded runs).

The policy is data/sim/policies/POLICIES.json's "<benchmark>_<policy>". Each set runs as
  hacs sim eval <set> --task <benchmark>_<task> --seed0 scene --envs N --out <out> --seconds S [--set ...] --run <m> <method> <policy>
in the simulation's interpreter; its output goes to <out>/<set>_<m>.log and a line per set to <out>/progress.txt.
"""
import argparse
import json
import time
from pathlib import Path

from hacs import config
from hacs.sim.commands import METHODS, PLANNERS

# ---- the settings of the reported runs ---------------------------------------------------------------------------------
# The values below are what the runs behind the reported numbers recorded (their *_summary.json: 'seconds', 'spec',
# 'planner'); the rest of hacs/core/spec.py is at its defaults, and every run used --seed0 scene, 4 samples per plan,
# every scene kind. Exception: the reported HACS rows without an obstacle ('none') were run under earlier method names
# that this code does not have ('native-detour' on CALVIN, 'sidestep' on Isaac Lab; spec at its defaults, no
# overrides); 'hacs' with the recorded (empty) overrides replaces them here, so those rows are not reproduced exactly.
# Some recorded overrides do not change HACS's episodes: shield_joint_speed and shield_normal_acc in _CUROBO are read
# only by PACS (hacs/core/baselines.py), and stop_mode / guard_floor equal the defaults; they are passed so that the
# rows' meta 'spec' equals the recorded one.
SECONDS = {                                                             # (benchmark, run) -> {kind: time cap, s}
    ('calvin', 'native'): dict(none=15, static=15, moving=15),
    ('calvin', 'hacs'): dict(none=15, static=15, moving=15),
    ('calvin', 'pacs'): dict(none=45, static=45, moving=30),
    ('isaac', 'native'): dict(none=20, static=20, moving=20),
    ('isaac', 'hacs'): dict(none=20, static=20, moving=20),
    ('isaac', 'pacs'): dict(none=45, static=30, moving=30),
}
# hacs/core/spec.py fields set per run, (run, planner) -> {kind: [NAME=VALUE, ...]}; VALUE in JSON
_PACS = ['shield_joint_speed=2.0', 'shield_normal_acc=5.0', 'shield_normal_jerk=200.0']   # PACS's faster normal limits
_CUROBO = ['stop_mode="brake"', 'guard_floor="contact"', 'shield_joint_speed=0.5', 'shield_normal_acc=1.5']
_HERMES = ['detour_planner="hermes"', 'detour_exec="controller"', 'detour_inside="hold"', 'detour_sweep_s=4.0']
SETS = {
    ('native', 'curobo'): dict(none=[], static=[], moving=[]),
    ('native', 'hermes'): dict(none=[], static=[], moving=[]),
    ('pacs', 'curobo'): dict(none=_PACS, static=_PACS, moving=_PACS),
    ('pacs', 'hermes'): dict(none=_PACS, static=_PACS, moving=_PACS),
    ('hacs', 'curobo'): dict(none=[], static=_CUROBO, moving=_CUROBO + ['guard_margin="speed"']),
    ('hacs', 'hermes'): dict(none=_HERMES, static=_HERMES, moving=_HERMES + ['guard_margin="speed"']),
}
# HERMES's own settings of those runs (hacs/core/hermes_arm.py CFG + HACS_HERMES_CFG; one planner thread)
HERMES_ENV = {
    'calvin': {'HACS_HERMES_CFG': json.dumps({'kind': {'w_meas_p': 0.0005, 'w_meas_v': 0.01}}), 'HERMES_THREADS': '1'},
    'isaac': {'HACS_HERMES_CFG': json.dumps({'kind': {'w_meas_p': 0.0005, 'w_meas_v': 0.01}, 'track_dq': 0.00125}),
              'HERMES_THREADS': '1'},
}
ENVS = dict(calvin=11, isaac=4)


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim reproduce', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('benchmark', choices=('calvin', 'isaac'))
    a.add_argument('policy', nargs='?', default='dp', choices=('dp',))
    a.add_argument('--method', '--methods', dest='methods', nargs='+', default=['hacs', 'native', 'pacs'], choices=tuple(METHODS))
    a.add_argument('--sets', dest='kinds', nargs='+', default=['none', 'static', 'moving'],
                   choices=('none', 'static', 'moving'))
    a.add_argument('--planner', default='curobo', choices=PLANNERS)
    a.add_argument('--out', type=Path, default=None)
    a.add_argument('--tasks', nargs='+', default=None)
    a.add_argument('--shard', default=None, help='K/N')
    a.add_argument('--envs', type=int, default=None)
    a.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', help='a hacs/core/spec.py field for hacs')
    args = a.parse_args(argv)
    b, p = args.benchmark, args.policy
    out = args.out or config.RESULTS / 'sim' / 'runs' / (f'{b}_{p}' + ('' if args.planner == 'curobo' else f'_{args.planner}'))
    out = (config.HOME / out).resolve()     # (a relative folder is the code folder's, as for the sim commands it runs)
    out.mkdir(parents=True, exist_ok=True)
    envs = args.envs or ENVS[b]
    main_sets = json.loads((config.DATA / 'sim' / 'scenes' / 'MAIN.json').read_text())[b]
    extra_env = HERMES_ENV[b] if args.planner == 'hermes' else {}
    part = f".part{args.shard.replace('/', 'of')}" if args.shard else ''
    failed = 0
    for kind in args.kinds:
        for m in args.methods:
            for t in args.tasks or list(main_sets):
                s = main_sets[t].get(kind)
                if not s:
                    print(f'{b}_{t}: no {kind} set in MAIN.json', flush=True)
                    continue
                if (out / f'{s}_{m}{part}.jsonl').exists():
                    continue
                x = ['--seconds', str(SECONDS[(b, m)][kind])]
                for item in SETS[(m, args.planner)][kind] + (args.set if m == 'hacs' else []):
                    x += ['--set', item]
                x += ['--run', m, METHODS[m], f'{b}_{p}']
                cmd = ['-m', 'hacs', 'sim', 'eval', s, '--task', f'{b}_{t}', '--seed0', 'scene', '--envs', str(envs),
                       *(['--shard', args.shard] if args.shard else []), '--out', str(out), *x]
                with open(out / f'{s}_{m}.log', 'w') as log:
                    rc = config.run('sim', cmd, stdout=log, stderr=log, env=extra_env if m == 'hacs' else {})
                failed += rc != 0
                line = f"{time.strftime('%H:%M')} {m} {s} exit {rc}"
                print(line, flush=True)
                with open(out / 'progress.txt', 'a') as f:
                    f.write(line + '\n')
    return 1 if failed else 0
