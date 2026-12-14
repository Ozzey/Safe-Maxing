"""Scripted demonstrations of our Isaac Lab tasks (hacs/sim/isaac_tasks.py --record): EPISODES scripted episodes per task
(seeds SEED0..., ENVS environments, 84 px cameras), the successful ones kept: data/sim/isaac/<demos>/<task>_demos.hdf5
(log: <task>.log beside it). Three tasks at a time, each in its own Isaac Lab process.

usage: hacs sim record-demos TASK [TASK ...] [--episodes 150] [--envs 15] [--seed0 1000] [--demos demos] [--parallel 3]
  (the training demonstrations: the defaults; the scenes' search, hacs sim isaac-search: 80 episodes, 16 environments,
  seeds 5000..., scene_demos)
"""
import argparse
import subprocess
import time

from hacs import config


def record(tasks, episodes=150, envs=15, seed0=1000, demos='demos', parallel=3):
    """Records the tasks, `parallel` at a time; prints a line per task. Returns the number of failed tasks."""
    out = config.DATA / 'sim' / 'isaac' / demos
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for i in range(0, len(tasks), parallel):
        running = []
        for task in tasks[i:i + parallel]:
            log = open(out / f'{task}.log', 'w')
            running.append((task, log, config.spawn('isaac', [
                '-m', 'hacs', 'sim', '_isaac', '--task', task, '--record', str(episodes), '--envs', str(envs),
                '--seed0', str(seed0), '--out', str(out)], stdout=log, stderr=subprocess.STDOUT)))
        for task, log, process in running:
            rc = process.wait()
            log.close()
            text = (out / f'{task}.log').read_text(errors='replace').splitlines()
            kept = next((x[:160] for x in text if '"kept"' in x), '')
            error = next((x[:160] for x in text if 'Error:' in x), '')
            failed += rc != 0
            print(f"{time.strftime('%H:%M')} {task}: {kept} {error}".rstrip(), flush=True)
    print(f"{time.strftime('%H:%M')} all recorded", flush=True)
    return failed


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim record-demos', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('tasks', nargs='+')
    a.add_argument('--episodes', type=int, default=150)
    a.add_argument('--envs', type=int, default=15)
    a.add_argument('--seed0', type=int, default=1000)
    a.add_argument('--demos', default='demos')
    a.add_argument('--parallel', type=int, default=3)
    args = a.parse_args(argv)
    return 1 if record(args.tasks, args.episodes, args.envs, args.seed0, args.demos, args.parallel) else 0
