"""Start-and-exit check of the Isaac Lab simulator on this node, and its warm-up (2026-12-11): the simulator of one task is
started as an evaluation starts it (hacs/sim/isaac_env.py, `hacs sim _isaac` in Isaac Lab's Python), one scene's episode is reset and stepped a
few periods, the simulator is closed, and what is left of it is counted. A node's first start fills Kit's caches
(HACS_ISAAC_KIT_ROOT) and takes minutes; run this once per node before an evaluation.

usage: hacs sim check isaac-start [isaac_can_tray] [--scene 0] [--steps 5]
prints one JSON line: node, start_s (until 'serving'), reset_s, step_s (per physics step), close_s, exit code of the
simulator, simulator processes of this user left on the node, GPU memory used while it ran (MiB), open-files limits.
"""
import argparse
import json
import os
import resource
import socket
import subprocess
import sys
import time

import numpy as np

from hacs.sim.files import load_scenes
from hacs.sim.environment import make_environment
from hacs.core.spec import Spec


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim check isaac-start', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', nargs='?', default='isaac_can_tray')
    p.add_argument('--scene', type=int, default=0)
    p.add_argument('--steps', type=int, default=5)
    args = p.parse_args(argv)


    def left():
        out = subprocess.run(['pgrep', '-u', str(os.getuid()), '-f', 'hacs sim _isaac'], capture_output=True, text=True).stdout.split()
        return len(out)


    def gpu():
        try:
            return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True,
                                      text=True).stdout.split()[0])
        except Exception:
            return None


    before, gpu0 = left(), gpu()
    t = time.perf_counter()
    env = make_environment(Spec.for_task(args.task))
    start_s = time.perf_counter() - t
    process = env.process
    scene = load_scenes([args.task])[args.scene]
    t = time.perf_counter()
    env.set_scene(scene['scene'])
    env.reset(scene['seed'])
    reset_s = time.perf_counter() - t
    q, _, fingers = env.joint_state()
    t = time.perf_counter()
    done = 0
    try:
        for _ in range(args.steps):
            env.native_joint_apply(np.asarray(q, float))                     # (one physics step holding the start)
            done += 1
    except Exception as error:                                               # (the stepping interface is not this check's subject)
        print(f'step: {error!r}', file=sys.stderr)
    step_s = (time.perf_counter() - t) / max(done, 1)
    gpu1 = gpu()
    t = time.perf_counter()
    env.close()
    close_s = time.perf_counter() - t
    time.sleep(2.)
    print(json.dumps(dict(node=socket.gethostname(), task=args.task, start_s=round(start_s, 1), reset_s=round(reset_s, 1),
                          step_s=round(step_s, 3), close_s=round(close_s, 1), simulator_exit=process.poll(),
                          simulators_before=before, simulators_left=left(), gpu_mib_before=gpu0, gpu_mib_with=gpu1,
                          nofile=resource.getrlimit(resource.RLIMIT_NOFILE), start_q=np.round(q, 4).tolist())), flush=True)
