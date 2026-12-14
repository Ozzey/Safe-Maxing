"""One cuRobo planner for all environment processes of an evaluation (2026-11-19). Every environment process used to build
its own cuRobo (hacs/core/curobo_arm.py CuroboArm) on the one GPU; several copies at once now and then crash with CUDA's
"illegal memory access" and each holds its own GPU memory. Always (the only way since 2026-11-19), hacs/sim/evaluate.py ParallelEnvs
starts one server process (serve) before the environments and tells them its address (HACS_CUROBO_ADDRESS); a method's
hacs/core/detour.py planner() then returns a CuroboClient, which has the planner's interface (plan_pose, hand_pose, support,
dense, dt, reset_seed) and sends each plan_pose to the server. The server answers the requests one at a time, in the order
they come, with cuRobo's random seeds reset before each one (so a request's answer does not depend on the requests before
it). hand_pose is kinematics only and stays in the environment's process. Measured 2026-11-19:
no crash in 11 runs at 6-16 environments; 11 environments, 22 scenes: 283 s against 612 s with one cuRobo per
process; beyond 11 no faster."""
import json
import os
import sys
import threading
import time
from multiprocessing.connection import Client, Listener, wait

import numpy as np

from hacs.config import CUROBO_AUTHKEY as AUTHKEY


def serve(address, spec, arm, keys=()):
    """The server: the task's environment (for its arm model), one CuroboArm per (tolerance, waypoint spacing), requests
    from every connected environment process answered in turn until 'close'."""
    from .detour import planner_class, planner_options
    env, robot = arm(spec)
    Arm = planner_class(spec.detour_planner)                       # (hacs/core/spec.py detour_planner: cuRobo or HERMES)
    options = planner_options(spec)
    dump, count = os.environ.get('HACS_PLAN_DUMP'), 0           # every request and its answer, for hacs sim replay-plans
    if dump:
        import pickle
        os.makedirs(dump, exist_ok=True)
        with open(os.path.join(dump, f'spec_{os.getpid()}.pkl'), 'wb') as f:
            pickle.dump(spec, f)
    arms, conns = {key: Arm(robot, tolerance=key[0], waypoint_rad=key[1], **options) for key in keys}, []
    # prepare-then-hand-over (hacs/core/spec.py detour_prepare, HERMES only): what a planner's prepare() kept for a client, by
    # (the client's name = its requests' names without their count, the planner's key); the client's next plan_pose takes
    # it (once). A planner without prepare (cuRobo) answers 'unsupported' and its plan_pose is called as before.
    store, prepares = {}, 0
    # closed-loop execution (hacs/core/spec.py detour_exec 'controller', HERMES only): the controller of each client's last
    # accepted answer (HermesArm.kept), by the same name as `store`; the client's 'step' commands run it
    ctrl, closed = {}, getattr(spec, 'detour_exec', 'path') == 'controller'
    listener = Listener(address, family='AF_UNIX', authkey=AUTHKEY)

    def accept():
        while True:
            try:
                conns.append(listener.accept())
            except OSError:
                return
    threading.Thread(target=accept, daemon=True).start()
    while True:
        for c in wait(list(conns), timeout=0.05):
            try:
                cmd, arg = c.recv()
            except (EOFError, OSError):
                conns.remove(c)
                continue
            if cmd == 'close':
                listener.close()
                return
            key, support, args = arg[:3]
            kw = arg[3] if len(arg) > 3 else {}
            tag = arg[4] if len(arg) > 4 else None                       # (who asked: CuroboClient.plan_pose; dump, store)
            who = (str(tag['req']).rsplit(':', 1)[0] if tag and tag.get('req') else None, key)
            used = None
            try:
                if key not in arms:
                    arms[key] = Arm(robot, tolerance=key[0], waypoint_rad=key[1], **options)
                    if dump and hasattr(arms[key], 'cfg'):               # (HERMES: the settings this planner runs with)
                        try:
                            with open(os.path.join(dump, f'planner_{os.getpid()}_{len(arms)}.json'), 'w') as f:
                                json.dump(dict(key=key, planner=spec.detour_planner, cfg=arms[key].cfg,
                                               threads=os.environ.get('HERMES_THREADS')), f, indent=1, default=str)
                        except OSError as error:
                            print(f'HACS_PLAN_DUMP: planner settings not written ({error!r})', file=sys.stderr, flush=True)
                arm = arms[key]
                if cmd == 'step':                                        # (closed loop: no seed reset, no dump)
                    began = time.perf_counter()
                    out = arm.step(*args, kept=ctrl.get(who)) if hasattr(arm, 'step') else dict(status='no controller')
                    c.send(('ok', out, None, arm.dt, (time.perf_counter() - began, None)))
                    continue
                if closed:
                    arm.keep_controller = True
                arm.reset_seed()
                arm.support = support
                began = time.perf_counter()
                if cmd == 'prepare':                                     # work ahead of need: kept, no path answered
                    if not hasattr(arm, 'prepare'):
                        c.send(('ok', (None, 'unsupported', None), None, arm.dt, (0., None)))
                        continue
                    store.pop(who, None)
                    kept = arm.prepare(*args, **kw)
                    if kept is not None:
                        store[who] = kept
                    stats = getattr(arm, 'stats', None)
                    out = (None, stats[-1]['status'] if stats else ('ok' if kept is not None else 'no path'), None)
                else:
                    if hasattr(arm, 'handover'):                         # (HERMES; cuRobo's call is as it always was)
                        used = store.pop(who, None)
                        out = arm.plan_pose(*args, **kw) if used is None else arm.plan_pose(*args, prepared=used, **kw)
                    else:
                        out = arm.plan_pose(*args, **kw)
                    if closed:                                           # (a new request ends the client's controller)
                        ctrl.pop(who, None)
                        if getattr(arm, 'kept', None) is not None and out[0] is not None:
                            ctrl[who] = arm.kept
                        arm.kept = None
                took = time.perf_counter() - began
                stats = getattr(arm, 'stats', None)                      # (HERMES: the attempts of this request)
                last = stats[-1] if stats else None
                if stats:
                    del stats[:]                                         # (a server answers thousands of requests)
                brief = None if last is None else {k: last[k] for k in ('prepared', 'handover', 'handover_s', 'refresh_s', 'drive_s',
                                                                         'check_s', 'dropped', 'boxes_added', 'relax', 's') if k in last}
                if closed and cmd != 'prepare' and who in ctrl:          # (the client may follow the controller:
                    k = ctrl[who]                                        # what its certificate was made at)
                    brief = dict(brief or {}, controller=True, relax_mm=round(1e3 * float(k['relax']), 1), tier=k['tier'],
                                 level=k['level'])
                # the fifth element (2026-12-11): the server's own seconds for this request (without the wait for the
                # server) and, for HERMES, what became of a prepared world
                c.send(('ok', out, getattr(arm, 'dense', None) if cmd != 'prepare' else None, arm.dt, (took, brief)))
            except Exception as error:                                   # (the request's own failure, sent back)
                c.send(('error', repr(error), None, None))
                continue
            if dump:                # after the answer, and never answered on the connection: a failed write used to be sent
                try:                # as a second reply, which the client read as its next request's answer (2026-12-11)
                    # (a prepare: its own file names, '.prep', so that the tools that read every .pkl see requests only)
                    name = f'{os.getpid()}_{count:06d}.pkl' if cmd != 'prepare' else f'{os.getpid()}_p{prepares:06d}.prep'
                    with open(os.path.join(dump, name), 'wb') as f:
                        pickle.dump(dict(key=key, support=support, args=args, kw=kw, status=out[1], index=out[2], seconds=took,
                                         dense=getattr(arm, 'dense', None) if out[0] is not None else None, dt=arm.dt,
                                         planner=spec.detour_planner, stats=last, tag=tag,
                                         answered=time.time(), cmd=cmd, prepared=used is not None,
                                         kept=cmd == 'prepare' and who in store), f)
                    count, prepares = count + (cmd != 'prepare'), prepares + (cmd == 'prepare')
                except Exception as error:
                    print(f'HACS_PLAN_DUMP: request {count} not written ({error!r}); no more dumps', file=sys.stderr, flush=True)
                    dump = None


class CuroboClient:
    """CuroboArm's interface in an environment process, its plan_pose answered by the server."""

    def __init__(self, robot, tolerance, waypoint_rad, address):
        self.robot, self.key = robot, (tuple(map(float, tolerance)), float(waypoint_rad))
        self.hand_index = robot.link_names.index(robot.hand_link) if robot.hand_link is not None else None
        self.support, self.dt, self.dense = [], 0.025, None
        # every request's name, '<server address>:<this process>:<its count>': sent with the request (written to the dump,
        # HACS_PLAN_DUMP) and kept in `last` for the caller's log (hacs/core/method.py: entry 'req'), so that a dumped request can
        # be found from its episode's row (2026-12-11). `note`: anything else for the dump.
        self.name, self.sent, self.last, self.note = f'{os.path.basename(address)}:{os.getpid()}', 0, None, None
        self.served, self.prepared = None, 0      # the last answer's (server seconds, HERMES's handover note); prepares sent
        for _ in range(600):                                             # (the server may still be starting)
            try:
                self.conn = Client(address, family='AF_UNIX', authkey=AUTHKEY)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.5)
        else:
            raise RuntimeError(f'no cuRobo server at {address}')

    def reset_seed(self):
        """(The server resets cuRobo's seeds before every request.)"""

    def hand_pose(self, q, fingers):
        """World pose (position, rotation) of the hand link (cuRobo's tool frame) at arm joints q."""
        pos, rot = self.robot.link_poses(np.r_[q, fingers])
        return pos[self.hand_index], rot[self.hand_index]

    def plan_pose(self, *args, **kw):
        self.last, self.sent = f'{self.name}:{self.sent}', self.sent + 1
        self.conn.send(('plan_pose', (self.key, [tuple(map(np.asarray, b)) for b in self.support],
                                      tuple(np.asarray(a) if isinstance(a, np.ndarray) else a for a in args), kw,
                                      dict(req=self.last, note=self.note))))
        status, out, dense, dt, *rest = self.conn.recv()
        if status != 'ok':
            raise RuntimeError(f'cuRobo server: {out}')
        self.dense, self.dt, self.served = dense, dt, (rest[0] if rest else None)
        return out

    def step(self, q, dq):
        """Closed-loop execution (hacs/core/spec.py detour_exec 'controller'): the kept controller's next segment from the
        measured state (hacs/core/hermes_arm.py HermesArm.step's dict), and the server's seconds."""
        self.conn.send(('step', (self.key, [tuple(map(np.asarray, b)) for b in self.support],
                                 (np.asarray(q, float), np.asarray(dq, float)), {}, dict(req=f'{self.name}:s'))))
        status, out, _, _, *rest = self.conn.recv()
        if status != 'ok':
            raise RuntimeError(f'cuRobo server: {out}')
        return out, (rest[0][0] if rest else None)

    def prepare(self, *args, **kw):
        """Work ahead of need (hacs/core/method.py _prepare): the planner's prepare() for the request this process expects to
        make; the server keeps the result for this process's next plan_pose. (status, the server's seconds); 'unsupported'
        from a planner without it (cuRobo). self.dense and self.last are not touched."""
        self.prepared += 1
        self.conn.send(('prepare', (self.key, [tuple(map(np.asarray, b)) for b in self.support],
                                    tuple(np.asarray(a) if isinstance(a, np.ndarray) else a for a in args), kw,
                                    dict(req=f'{self.name}:p{self.prepared}', note=self.note))))
        status, out, _, _, *rest = self.conn.recv()
        if status != 'ok':
            raise RuntimeError(f'cuRobo server: {out}')
        return out[1], (rest[0][0] if rest else None)


def start(spec, arm):
    """Starts the server process for `spec` (spawned) and returns (process, address); the address also goes into
    os.environ['HACS_CUROBO_ADDRESS'] for the environment processes spawned after it."""
    import multiprocessing
    address = f'/tmp/hacs_curobo_{os.getpid()}_{int(time.time() * 1000)}'
    proc = multiprocessing.get_context('spawn').Process(target=serve, args=(address, spec, arm), daemon=True)
    proc.start()
    os.environ['HACS_CUROBO_ADDRESS'] = address
    return proc, address


def stop(address):
    try:
        c = Client(address, family='AF_UNIX', authkey=AUTHKEY)
        c.send(('close', None))
        c.close()
    except (FileNotFoundError, ConnectionRefusedError, OSError):
        pass
