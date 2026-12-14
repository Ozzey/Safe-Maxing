"""A BAKU snapshot (vendor/BAKU, its franka/policy.py FrankaPolicy) as a process of its own, for hacs/real/baku.py
(internal command `hacs real _baku-server <socket path>`, kind 'baku': vendor/BAKU/baku on its path).

BAKU runs in its own Python (torch 2.3, hydra 1.1, BAKU's robomimic: HACS_BAKU_PYTHON), not the real venv's: torch 2.11
there, and BAKU's robomimic would clash with PACS's robomimic of hacs/real/dp.py. Requests over a local socket
(multiprocessing connection):
    ('load', snapshot, device)   -> info: num_queries, rate_hz, task texts, the camera of each image key, image size
    ('reset', instruction)       -> the episode starts (BAKU's buffers emptied, its task set from the instruction)
    ('act', frames)              -> frames {camera name: H x W x 3 uint8 RGB, the whole frame}: BAKU's preprocessing
                                    (franka/images.py, as its dataset) and one inference; returns the predicted chunk
                                    (num_queries x 7, robot units: BAKU's de-normalization), BAKU's own temporally
                                    aggregated action of this call (for checks: hacs/real/baku.py aggregates the chunks
                                    itself) and the VQ-BeT entropy
    ('close',)
"""
import argparse
import sys
from multiprocessing.connection import Listener

import numpy as np

from hacs import config

AUTHKEY = b'hacs-baku'


def main(argv):
    p = argparse.ArgumentParser(prog='hacs real _baku-server', description='a BAKU snapshot served over a local socket')
    p.add_argument('address', help='the socket path (hacs/real/baku.py)')
    a = p.parse_args(argv)
    baku = str(config.HOME / 'vendor' / 'BAKU' / 'baku')        # (BAKU's own modules: franka, agent, ...; kind 'baku'
    if baku not in sys.path:                                    # has it on PYTHONPATH already)
        sys.path.insert(0, baku)
    import torch
    from franka.policy import FrankaPolicy
    listener = Listener(a.address, family='AF_UNIX', authkey=AUTHKEY)
    print('serving', flush=True)
    conn = listener.accept()
    policy = None
    while True:
        try:
            cmd, *args = conn.recv()
        except EOFError:
            return
        try:
            if cmd == 'load':
                snapshot, device = args
                device = device if device == 'cpu' or torch.cuda.is_available() else 'cpu'
                if device == 'cpu':                      # (checks without a GPU: BAKU's VQ-BeT head calls .cuda()
                    torch.Tensor.cuda = lambda self, *a, **k: self     # itself, agent/networks/policy_head.py)
                policy = FrankaPolicy(snapshot, device=device)
                out = dict(num_queries=int(policy.agent.num_queries), rate_hz=policy.rate_hz, device=device,
                           task_texts=list(policy.info['task_texts']), cameras=dict(policy.cameras), size=policy.size)
            elif cmd == 'reset':
                policy.set_task(args[0])
                policy.reset()
                out = True
            elif cmd == 'act':
                frames = {key: np.asarray(args[0][camera]) for key, camera in policy.cameras.items()}
                action = policy.act(frames)
                out = dict(chunk=np.asarray(policy.last['action_chunk'], np.float64), action=action,
                           entropy=policy.last.get('entropy_avg'))
            elif cmd == 'close':
                conn.send(('ok', True))
                return
            else:
                raise ValueError('unknown request %r' % cmd)
            conn.send(('ok', out))
        except Exception as error:
            conn.send(('error', repr(error)))
