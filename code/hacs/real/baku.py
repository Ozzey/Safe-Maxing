"""A BAKU snapshot (VQ-BeT, action chunks; trained on the teleoperated demonstrations by BAKU's train_franka.py) behind
the policy interface of hacs/real/policies.py, for the real FR3 (hacs/real/environment.py).

BAKU runs in its own process and Python (hacs/real/commands/baku_server.py, kind 'baku'). Its deployment does not execute its chunks: at every
step it averages every chunk predicted for that step (BAKU's agent/baku.py temporal_agg: weights exp(-0.01 i), the
oldest first). Here sample() returns that average for every one of the next num_queries steps, over the chunks
predicted so far (one per sample(): with HACS every 2 steps), so the plan a method checks is what it executes: its
first action is BAKU's own aggregated action, the rest the aggregation of the chunks so far (a new chunk joins it at
the next plan). clear() empties the chunks (after a detour: those predicted from where the arm was before it).
Units as BAKU's deployment (its deploy.py): the chunk de-normalized by BAKU, the position part clipped to
CLIP_POSITION_M (norm) and the rotation part to CLIP_ROTATION_RAD; the gripper (BAKU: 1 open, 0 closed, averaged)
as this project's +1 open / -1 closed (2 g - 1; hacs/real/environment.py turns it back into 0..1 for its
hysteresis).
Inputs: the whole camera frames by camera name ('frames' of the observation: hacs/real/environment.py) and the
instruction (BAKU's own task embedding, stored in the snapshot). No robot state, no observation history (the
snapshots here: use_proprio false, history false).
"""
import atexit
import os
import subprocess
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

from hacs import config

CLIP_POSITION_M, CLIP_ROTATION_RAD = 0.05, 0.3           # BAKU's deploy.py defaults (and its 'libero' normalization)
AGG_K = 0.01                                             # BAKU's temporal_agg weights exp(-k i)
START_S = 120.


class BakuPolicy:
    keys = ('frames', 'instruction')
    Ta = 1                                               # one action per plan: BAKU queried every step, as its deploy.py
    steps = None

    def __init__(self, checkpoint, device=None, seed=0):
        python = config.python('baku')
        if not python.exists():
            raise RuntimeError('%s: no Python of BAKU (torch 2.3, hydra 1.1): HACS_BAKU_PYTHON in configs/config.env, or '
                               'hacs real setup' % python)
        address = self.address = '/tmp/hacs_baku_%d_%d' % (os.getpid(), id(self))
        logs = Path(os.environ.get('HACS_LOG_DIR') or config.LOGS)             # (hacs real start: results/real/logs, kept)
        logs.mkdir(parents=True, exist_ok=True)
        self.log = logs / ('baku_server_%s_%d.log' % (time.strftime('%Y%m%d_%H%M%S'), os.getpid()))
        # (BAKU's Python with its own packages: the user's site directory not hidden from it, as before)
        self.process = config.spawn('baku', ['-m', 'hacs', 'real', '_baku-server', address], stdout=open(self.log, 'w'),
                                    stderr=subprocess.STDOUT, env={'PYTHONNOUSERSITE': '', 'VIRTUAL_ENV': ''})
        atexit.register(self.close)
        began = time.time()
        while 'serving' not in self.log.read_text(errors='ignore'):
            if self.process.poll() is not None or time.time() - began > START_S:
                raise RuntimeError('the BAKU server did not start (%s):\n%s' % (self.log, self.log.read_text(errors='ignore')[-1500:]))
            time.sleep(0.2)
        self.conn = Client(address, family='AF_UNIX', authkey=b'hacs-baku')
        self.info = self._call('load', str(Path(checkpoint).resolve()), device or 'cuda')
        self.Q = int(self.info['num_queries'])
        self.state = {}

    def _call(self, *request):
        self.conn.send(request)
        status, value = self.conn.recv()
        if status != 'ok':
            raise RuntimeError('BAKU server: %s' % value)
        return value

    def close(self):
        if getattr(self, 'process', None) is not None and self.process.poll() is None:
            try:
                self.conn.send(('close',))
                self.process.wait(timeout=10)
            except Exception:
                self.process.kill()
        self.process = None
        for path in (getattr(self, 'address', None), getattr(self, 'log', None)):
            try:
                Path(path).unlink()
            except (OSError, TypeError):
                pass

    def reset(self, i, obs, seed=None):
        if self.state and i not in self.state:
            raise ValueError('one BAKU process serves one environment')
        self._call('reset', obs['instruction'])
        self.state[i] = dict(t=0, chunks=[], obs=obs, last=None)

    def observe(self, i, obs):
        s = self.state[i]
        s['t'] += 1                                      # (one observation per 100 ms action: BAKU's step)
        s['obs'] = obs

    def clear(self, i=0):
        """Forget the chunks predicted so far (after a detour)."""
        if i in self.state:
            self.state[i]['chunks'] = []

    def sample(self, requests):
        out = {}
        for i, n in requests:
            if n <= 0:
                continue
            s = self.state[i]
            r = self._call('act', s['obs']['frames'])
            s['last'] = r
            s['chunks'] = [(start, c) for start, c in s['chunks'] if start + self.Q > s['t']] + [(s['t'], np.asarray(r['chunk']))]
            out[i] = np.repeat(self.plan(i)[None], int(n), axis=0)
        return out

    def plan(self, i=0):
        """(Q, 7): for each of the next Q steps the average of the chunks' predictions for it (BAKU's formula), in
        this project's units."""
        s, rows = self.state[i], []
        for step in range(s['t'], s['t'] + self.Q):
            preds = [c[step - start] for start, c in s['chunks'] if start <= step < start + self.Q]
            w = np.exp(-AGG_K * np.arange(len(preds)))
            rows.append((np.asarray(preds) * (w / w.sum())[:, None]).sum(0))
        return np.array([self.units(a) for a in rows])

    @staticmethod
    def units(a):
        a = np.array(a, float)
        norm = np.linalg.norm(a[:3])
        if norm > CLIP_POSITION_M:
            a[:3] *= CLIP_POSITION_M / norm
        a[3:6] = np.clip(a[3:6], -CLIP_ROTATION_RAD, CLIP_ROTATION_RAD)
        a[6] = 2. * a[6] - 1.
        return a
