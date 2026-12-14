"""The real FR3's deployment page (http://localhost:8800), started by `hacs real start` after the torque server and the
robot side (`hacs real side`: cameras, the bridge; EdgeTAM here or on the tracking PC).

One page for a session:
  checklist what must run and whether it does: the robot side (the bridge), the robot (the torque server's state), both
            cameras, the tracker on the tracking PC (ping), the policy, the detour planner, the obstacle, the table, the
            session
  setup     task (hacs/core/spec.py REAL_TASKS), policy (a checkpoint under data/real/dp/*/*/models or
            data/real/baku/*/snapshot), method ('native': the policy alone; 'hacs'), preview (no motion), moving obstacle
            (guard_margin 'speed' and the moving bounds, as the simulations' moving sets), run name. The robot connection
            (hacs/real/environment.py) and, in mode hacs, the detour planner are prepared when the page starts (~30 s;
            they run whatever the policy); Load loads the chosen policy (~4 s: its instruction's CLIP embedding is
            cached), builds the method and warms up (hacs/real/commands/episodes.py warm_up)
  cameras   the static camera (the bridge's view with EdgeTAM's mask) and the wrist camera; drawn on the static view: the
            policy's plan horizon while an episode runs (the hand every 100 ms: green clear, red in conflict as HACS last
            judged it), a running detour (cyan), the obstacle's voxels (red) and the capsules
            HACS checks (translucent), the table (and the
            corners being picked), the hand now. A click on it: the obstacle (EdgeTAM) or a table corner (click mode)
  3D        the arm (its collision spheres and links, from the torque server's joints), the obstacle (its voxels, as
            hacs/real/environment.py measures them; during an episode also HACS's model of it, hacs/core/detour.py
            Geometry: the capsules at the filter's estimate with the planning clearance, and its velocity as an arrow,
            1 s long), the table, the workspace box, the plan horizon and the detour; drag to turn, wheel to zoom, preset
            views
  now       who drives the arm (homing / policy / detour / hold / guard stop / idle), the episode's time, a timeline of the
            last 20 s, the numbers that matter (detours, holds, guard stops, smallest clearance, detour joint error, late
            commands, sampling and step times); the last episode's outcome
  obstacle  (mode hacs) the camera's obstacle (clicked on the static view), or none
  table     corners clicked on the static view (>= 3, the depth under each click) -> configs/cell/table_plane.json (the
            bridge's); used from the next episode on (HACS gives the planner the table at every episode's start: nothing
            to rebuild)
  episode   note, Start (home, then the episode: hacs/real/commands/episodes.py episode), End, Home. When an episode ends
            (End, or the time cap) the obstacle selection, the plan, the detour and the live state are cleared and its row
            is added to the sheet results/real/episodes.csv (obstacle: none, static, or dynamic for a moving-obstacle run;
            closest: 'contact' when the arm's spheres overlapped the obstacle's capsules)
  results   the sheet, newest first; obstacle, outcome (success / failed / not countable) and note edited in place
  trials    a campaign (hacs/real/commands/trials.py; Setup: Campaign; --mode hacs with --planner hermes only): 10
            counted trials per task and method (the policy alone, HACS + HERMES); Success / Failure / Not countable
            end an episode with its outcome; HACS's trial n with the obstacle placed as in the policy alone's trial n
            (its start image shown); the campaign's tables (success, collision, safe success rates) rewritten after every episode
            and outcome edit
All work on the GPU (Load, Home, episodes) runs on one worker thread: run on a new thread each time, every episode's
first policy sample took 11.6 s (2026-12-02; 52 ms on one thread).
Episodes are written as `hacs real eval` writes them (the details: results/real/<run>/episode_<k>.json, meta.json); the
results are the sheet.

Modes (--mode, set by hacs real start): 'hacs' (obstacles: tracking runs, either method may be chosen, HACS builds its
planner) or 'alone' (the policy alone without obstacles: no tracking, no planner; the method is 'native', the obstacle
panel is off). The variant, for the whole session (set by hacs real start): --planner hermes | curobo (HACS's detour
planner; cuRobo: the one kept running by hacs real curobo-server when HACS_CUROBO_ADDRESS names it, else built here) and
--arm server | teleop (the arm's command path: the torque server, or the teleoperation software, whose state the robot
check and the 3D arm then read from the bridge; default: teleop with cuRobo, else server); --method native | hacs: the
method chosen first in Setup.

    hacs real page --mode hacs|alone [--planner hermes|curobo] [--arm server|teleop] [--method native|hacs]
                   [--tracker-host <ssh host>] [--port 8800]
"""
import argparse
import atexit
import csv
import json
import os
import queue
import re
import subprocess
import threading
import time
import traceback
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from hacs import config

from hacs.core.detour import Geometry
from hacs.core.spec import REAL_TASKS, Spec

from ..arm import TCP_OFFSET
from ..environment import VOXEL_M, camera_voxels
from ..variants import ARMS, METHODS, PLANNERS, variant
from ..policies import KINDS
from . import trials as real_trials
from .episodes import SEED0, episode, plain, warm_planner, warm_up

PLANNER = 'HERMES'               # the detour's planner's name (spec detour_planner, hacs/core/detour.py; main sets it)
BRIDGE_PAGE = 'http://127.0.0.1:8790'                                           # the bridge's page (bridge/bridge.py)
RESULTS = config.RESULTS / 'real'
SHEET = RESULTS / 'episodes.csv'    # one row per episode
SHEET_COLUMNS = ('time', 'task', 'policy', 'method', 'obstacle', 'outcome', 'duration_s', 'detours', 'closest_cm', 'note',
                 'run', 'episode')
LABELS = dict(obstacle=('none', 'static', 'dynamic'), outcome=('success', 'failed', 'not countable'))
GREEN, RED, CYAN, WHITE, GREY, YELLOW = (80, 200, 80), (60, 60, 230), (230, 200, 40), (240, 240, 240), (120, 120, 120), (60, 220, 240)


def http(path, body=None, timeout=1.0):
    """The bridge's page API (GET, or POST with a JSON body)."""
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(BRIDGE_PAGE + path, data=data), timeout=timeout) as r:
        return r.read()


def http_json(path, body=None, timeout=1.0):
    return json.loads(http(path, body, timeout))


class Scene:
    """What the drawings show (the camera overlay, the 3D view), from the robot's joints (the torque server's newest
    state, through the environment's link: the page never opens a second one), the arm's model and, while an episode
    runs, the method's plan and detour. The camera's intrinsics, its pose, the table and the workspace are the bridge's
    (refreshed when the table is saved)."""

    def __init__(self, session):
        self.session = session
        self.camera, self.model = None, None

    def refresh_camera(self):
        self.camera = http_json('/api/camera')

    def _model(self):
        if self.model is None:
            from ..arm import RealFranka
            self.model = RealFranka(self.camera['T_ee_cam'])
        return self.model

    def _camera_voxels(self):
        """The tracked obstacle's voxels as the environment would measure them now (before an episode)."""
        o = http_json('/api/obstacle')
        return None if not o.get('points') else camera_voxels(o['points'])

    def snapshot(self):
        s = self.session
        if self.camera is None or self.camera.get('K') is None:
            self.refresh_camera()
        out = dict(tcp=None, links=[], spheres=[], voxels=None, hacs=None, plan=[], clear=[], detour=[], table=None,
                   picks=[np.asarray(p, float) for p in s.table_picks], workspace=np.array(self.camera['workspace'], float).T,
                   camera=np.asarray(self.camera['T_base_cam'], float)[:3, 3])
        t = self.camera.get('table')
        if t and len(t.get('clicked', [])) >= 3:
            out['table'] = np.asarray(t['clicked'], float)
        r = robot_state(s)
        if r is not None:
            model = self._model()
            half = 0.5 * float(r.width)
            q9 = np.r_[r.q, half, half]
            pos, _ = model.link_poses(q9)
            centres, radii = model.spheres.centres(q9), model.spheres.radius
            out.update(tcp=np.asarray(r.O_T_EE, float)[:3, 3], links=np.vstack([np.zeros(3), pos[:8]]),
                       spheres=np.c_[centres, radii])
        else:
            centres, radii = np.zeros((0, 3)), np.zeros(0)
        o, env = s.obstacle, s.env
        if s.state == 'running' and env is not None and env.measured:          # the measurement and HACS's model of it
            m = env.measured[0]
            out['voxels'] = m['pos'] + m['voxels']
            if getattr(self, '_geometry', (None,))[0] is not env:
                self._geometry = (env, Geometry(env))
            shapes = self._geometry[1].obstacles()
            if shapes is not None:
                out['hacs'] = dict(a=shapes['a'], b=shapes['b'], r=shapes['r'] + env.spec_.planning_clearance, v=shapes['v'][0])
        elif o['mode'] == 'camera':
            out['voxels'] = self._camera_voxels()
        method = s.method
        if s.state == 'running' and method is not None and env is not None:
            rm = env.robot_model
            path = getattr(method, 'path', None)
            view = getattr(method, 'view', None) or {}
            if path is not None:
                out['detour'] = [rm.tcp(qk)[:3, 3] for qk in path[::max(1, len(path) // 40)]]
            elif view.get('plan'):                                             # HACS: the plan's arm configurations
                out['plan'] = [rm.tcp(qk)[:3, 3] for qk in view['plan']]
                out['clear'] = list(view.get('clear') or [True] * len(out['plan']))
            elif getattr(method, 'plan', None) is not None:                    # the policy alone: where its actions aim
                poses = env.native_targets(method.plan[0, method.at:])[0]
                out['plan'] = [pf + TCP_OFFSET * Rf[:, 2] for pf, Rf in poses]
                out['clear'] = [True] * len(out['plan'])
        return out

    def json(self):
        """The 3D view's data (base frame, m)."""
        s = self.snapshot()
        r = lambda x: None if x is None else np.round(np.asarray(x, float), 4).tolist()      # noqa: E731
        return dict(tcp=r(s['tcp']), links=r(s['links']), spheres=r(s['spheres']),
                    voxels=r(s['voxels']), voxel=VOXEL_M,
                    hacs=None if s['hacs'] is None else {k: r(v) for k, v in s['hacs'].items()},
                    plan=[r(p) + [bool(c)] for p, c in zip(s['plan'], s['clear'])], detour=[r(p) for p in s['detour']],
                    table=r(s['table']), picks=[r(p) for p in s['picks']], workspace=r(s['workspace']), camera=r(s['camera']))

    def view(self, jpg):
        """The static camera's frame with the snapshot projected on it."""
        import cv2
        s = self.snapshot()
        if self.camera.get('K') is None:
            return jpg
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        K, T = np.asarray(self.camera['K'], float), np.linalg.inv(np.asarray(self.camera['T_base_cam'], float))

        def px(points):
            p = np.asarray(points, float).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
            ok = p[:, 2] > 0.05
            uv = np.c_[K[0, 0] * p[:, 0] / np.maximum(p[:, 2], 1e-6) + K[0, 2], K[1, 1] * p[:, 1] / np.maximum(p[:, 2], 1e-6) + K[1, 2]]
            return [tuple(int(round(c)) for c in x) if o else None for x, o in zip(uv, ok)]

        def polyline(points, color, closed=False, width=2):
            pts = [x for x in px(points) if x is not None]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], closed, color, width, cv2.LINE_AA)
        if s['table'] is not None:
            c = s['table']
            polyline(c[np.argsort(np.arctan2(c[:, 1] - c[:, 1].mean(), c[:, 0] - c[:, 0].mean()))], GREY, closed=True, width=1)
        for x in px(s['picks']) if s['picks'] else []:
            if x is not None:
                cv2.drawMarker(img, x, YELLOW, cv2.MARKER_CROSS, 14, 2)
        if s['voxels'] is not None:                                        # the voxels, filled; HACS's capsules, translucent
            layer = img.copy()
            for c in s['voxels']:
                q = [x for x in px(box_corners(c, np.full(3, VOXEL_M / 2))) if x is not None]
                if len(q) > 2:
                    cv2.fillConvexPoly(layer, cv2.convexHull(np.array(q, np.int32)), RED, cv2.LINE_AA)
            img = cv2.addWeighted(layer, 0.6, img, 0.4, 0)
        if s['hacs'] is not None:
            layer = img.copy()
            for a, b, r in zip(s['hacs']['a'], s['hacs']['b'], s['hacs']['r']):
                d = ((a + b) / 2 @ T[:3, :3].T + T[:3, 3])[2]               # (its depth from the camera: the width)
                pa, pb = px([a, b])
                if pa and pb and d > 0.05:
                    cv2.line(layer, pa, pb, YELLOW, max(1, int(2 * r * K[0, 0] / d)), cv2.LINE_AA)
            img = cv2.addWeighted(layer, 0.3, img, 0.7, 0)
        if s['detour']:
            polyline(s['detour'], CYAN, width=3)
        if s['plan']:
            polyline(([s['tcp']] if s['tcp'] is not None else []) + list(s['plan']), WHITE, width=1)
            for x, ok in zip(px(s['plan']), s['clear']):
                if x is not None:
                    cv2.circle(img, x, 4, GREEN if ok else RED, -1, cv2.LINE_AA)
        if s['tcp'] is not None and px(s['tcp'])[0] is not None:
            cv2.circle(img, px(s['tcp'])[0], 6, WHITE, 2, cv2.LINE_AA)
        return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def robot_state(session):
    """The torque server's newest state (hacs/real/torque_server.py State) through the environment's link, or None
    (no environment yet, or the server silent). The teleoperation (--arm teleop): its state from the bridge's page
    (/teleop/state; q, width, O_T_EE as the server's), or None."""
    if session.arm == 'teleop':
        try:
            r = http_json('/api/robot')
        except (OSError, ValueError):
            return None
        if not r.get('q'):
            return None
        return types.SimpleNamespace(q=np.asarray(r['q'], float), width=float(r['gripper_width']),
                                     O_T_EE=np.asarray(r['o_t_ee'], float))
    link = getattr(session.env, 'link', None)
    if link is None:
        return None
    try:
        return link.latest()
    except RuntimeError:
        return None


def box_corners(pos, half):
    return np.array([pos + half * np.array(s) for s in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                                       (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))])


BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def policies():
    """The checkpoint files: data/real/baku/<run>/snapshot/<step>.pt or <name>_<steps>k.pt (microwave_40k.pt) and
    data/real/dp/<name>/<time>/models/*.pth, by folder, then by step (relative to the code folder, where the page runs)."""
    def step(p):
        k = re.search(r'(\d+(?:\.\d+)?)k$', p.stem)
        return str(p.parent), float(k.group(1)) * 1000 if k else int(''.join(c for c in p.stem if c.isdigit()) or 0)
    data = config.DATA / 'real'
    baku = sorted((data / 'baku').glob('*/snapshot/*.pt'), key=step)
    dp = sorted((data / 'dp').glob('*/*/models/*.pth'), key=step)
    return [f'baku:{p.relative_to(config.HOME)}' for p in baku] + [f'dp:{p.relative_to(config.HOME)}' for p in dp]


class Monitor:
    """Both PCs' status in the background: nvidia-smi here; on the tracking PC one long-lived ssh connection streaming
    its nvidia-smi every 3 s (reopened if it drops; not a new ssh login per check), its tracker's health from the bridge
    (masks arriving, rate, errors) and the network's round trip by ping."""

    QUERY = ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits']

    def __init__(self, tracker_host):
        self.tracker_host = tracker_host
        self.lock = threading.Lock()
        self.data, self.remote_gpu = {}, None
        threading.Thread(target=self._loop, daemon=True).start()
        if tracker_host not in (None, 'local', 'none'):
            threading.Thread(target=self._remote_gpu, daemon=True).start()

    @staticmethod
    def _parse(line):
        name, util, used, total = [x.strip() for x in line.strip().split(',')]
        return dict(name=name, util=int(util), used_mb=int(used), total_mb=int(total))

    def _remote_gpu(self):
        while True:
            try:
                proc = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3', '-o', 'ServerAliveInterval=5',
                                         self.tracker_host] + self.QUERY + ['-l', '3'],
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
                atexit.register(proc.terminate)                      # (the stream ends with the page)
                for line in proc.stdout:
                    self.remote_gpu = dict(self._parse(line), time=time.monotonic())
            except Exception:
                pass
            self.remote_gpu = None
            time.sleep(5)                                            # (the connection dropped: try again)

    def _ping(self):
        """The network's round trip to the tracking PC (ping; an ssh connection's setup, ~200 ms, is not the link)."""
        if not hasattr(self, 'address'):
            out = subprocess.run(['ssh', '-G', self.tracker_host], capture_output=True, text=True, timeout=5).stdout
            self.address = next((x.split()[1] for x in out.splitlines() if x.startswith('hostname ')), self.tracker_host)
        out = subprocess.run(['ping', '-c', '3', '-i', '0.2', '-W', '1', self.address], capture_output=True, text=True, timeout=5).stdout
        times = [float(x.split('time=')[1].split()[0]) for x in out.splitlines() if 'time=' in x]
        return round(float(np.median(times)), 2) if times else None

    def _loop(self):
        while True:
            here = dict(gpu=None, bridge=None)
            try:
                here['gpu'] = self._parse(subprocess.run(self.QUERY, capture_output=True, text=True, timeout=6).stdout.splitlines()[0])
            except Exception:
                pass
            try:
                here['bridge'] = json.loads(http('/api/status'))
            except Exception as error:
                here['bridge'] = dict(error='bridge page not reachable: %s' % error)
            other = None
            if self.tracker_host not in (None, 'local', 'none'):
                gpu = self.remote_gpu
                fresh = gpu is not None and time.monotonic() - gpu['time'] < 10
                b = here['bridge'] or {}
                tracker = ('error: %s' % b['error'] if b.get('error') else 'tracking %.0f fps' % b['tracker_fps']
                           if b.get('tracker_fps') else 'connected, idle (nothing selected)' if 'tracker' in b else None)
                try:
                    ping = self._ping()
                except Exception:
                    ping = None
                other = dict(host=self.tracker_host, reachable=ping is not None, gpu=gpu if fresh else None,
                             tracker=tracker, ping_ms=ping)
            with self.lock:
                self.data = dict(here=here, other=other, time=time.strftime('%H:%M:%S'))
            time.sleep(3)

    def status(self):
        with self.lock:
            return dict(self.data)


class Session:
    """The environment, method and policy of this page, and the episode running (one at a time). All of it runs on one
    worker thread (module docstring)."""

    def __init__(self, mode, planner='hermes', arm=None, method=None):
        self.mode = mode
        self.arm, self.changes = variant(planner, arm)    # (the session's spec changes: hacs/real/variants.py variant)
        self.method_default = method
        self.lock = threading.Lock()
        self.state, self.message, self.since, self.config = 'empty', 'Load a policy.', time.monotonic(), None
        self.env = self.method = self.policy = self.spec = None
        self.policy_key = None
        self.keys = queue.Queue()
        self.live, self.last = None, None
        self.sheet_lock = threading.Lock()     # (rows added by the worker thread, edited by the page's)
        self.obstacle = dict(mode='none')
        self.table_picks = []
        self.jobs = queue.Queue()
        self.planner_state = 'building' if mode == 'hacs' else 'off'
        self.scene = None                         # (the page's Scene: the start image's overlay)
        self.trial, self.summary = None, None     # a campaign's next trial and its tables (hacs/real/commands/trials.py)
        threading.Thread(target=self._jobs, daemon=True).start()
        self._worker(self._prepare)                 # (the robot and the planner before any Load: they do not depend on the policy)

    def _set(self, state, message):
        with self.lock:
            self.state, self.message, self.since = state, message, time.monotonic()
        print('[%s] %s: %s' % (time.strftime('%H:%M:%S'), state, message), flush=True)

    def _require(self, *states):
        if self.state not in states:
            raise RuntimeError('not now: %s (%s)' % (self.state, self.message))

    def _jobs(self):
        while True:
            job, args = self.jobs.get()
            try:
                job(*args)
            except Exception as error:
                traceback.print_exc()
                if self.env is not None:
                    try:
                        self.env.hold()
                    except Exception:
                        pass
                self._set('error' if self.method is None else 'ready', 'Error: %s' % error)

    def _worker(self, job, *args):
        self.jobs.put((job, args))

    # ----------------------------------------------------------------------------------------------- setup
    def _prepare(self):
        """At the page's start: the environment (the robot bridge and the torque server; retried until both are up)
        and, in mode hacs, the detour planner (spec detour_planner: HERMES, or cuRobo) built and warmed up
        (hacs/core/detour.py planner: cached per arm model and settings, so HACS's Load reuses it)."""
        from ..environment import make_environment
        self._set('loading', 'Preparing: connecting to the robot ...')
        spec = Spec.for_task('real_' + REAL_TASKS[0], **self.changes)
        while self.env is None:
            try:
                self.env = make_environment(spec)
            except RuntimeError as error:
                self.message = 'Preparing: waiting for the robot side%s (%s)' % (
                    ' and the torque server' if self.arm == 'server' else '', error)
                time.sleep(2)
        for _ in range(30):                               # (the arm's first state: the teleoperation connects to the
                                                          # arm for a few seconds after the bridge is up)
            try:
                self.env._read()
                break
            except RuntimeError as error:
                self.message = 'Preparing: waiting for the robot (%s)' % error
                time.sleep(1)
        else:
            self.env._read()
        if self.mode == 'hacs':
            self._set('loading', 'Preparing: building the detour planner (%s, once) ...' % PLANNER)
            from hacs.core.detour import planner, planner_options
            arm = planner(self.env.robot_model, spec.detour_pose_tolerance, spec.detour_waypoint_rad, spec.detour_planner,
                          **planner_options(spec))
            warm_planner(self.env, arm)
            self.planner_state = 'ready'
        self._set('empty', 'Robot connected%s. Choose the task and policy, then Load.'
                  % ((', %s ready, tracking running' % PLANNER) if self.mode == 'hacs' else ''))

    def load(self, cfg):
        self._require('empty', 'ready', 'error')
        if cfg['task'] not in REAL_TASKS or cfg['method'] not in METHODS:
            raise ValueError('task and method are needed')
        campaign = (cfg.get('campaign') or '').strip()
        if campaign:                                  # trials (hacs/real/commands/trials.py): the run is
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', campaign):           # campaign/<task>_<method>
                raise ValueError('campaign: letters, digits and _ . - only')
            if self.mode != 'hacs':
                raise ValueError('trials need --mode hacs (their obstacle is tracked by the camera)')
            if self.changes['detour_planner'] != 'hermes':
                raise ValueError('trials need --planner hermes')
            key = real_trials.TASK_KEY.get(cfg['task'])
            if key is None:
                raise ValueError('trial tasks: %s' % ', '.join(v[2] for v in real_trials.TASKS.values()))
            if cfg.get('preview') or cfg.get('moving'):
                raise ValueError('trials: no preview, no moving obstacle')
            cfg['name'] = real_trials.run_name(campaign, key, cfg['method'])
            meta = RESULTS / cfg['name'] / 'meta.json'
            if meta.exists():                         # (one policy per run: its episodes are counted together)
                used = json.loads(meta.read_text()).get('policy')
                if used != cfg['policy']:
                    raise ValueError('%s ran with %s: choose that policy, or another campaign' % (cfg['name'], used))
        cfg['campaign'] = campaign
        if not cfg.get('name'):
            raise ValueError('a run name is needed')
        if self.mode == 'alone' and (cfg['method'] != 'native' or cfg.get('moving')):
            raise ValueError("--mode alone: the policy alone ('native'), no obstacle (start with --mode hacs for HACS)")
        self._set('loading', 'Loading (1/4) ...')
        self._worker(self._load, dict(cfg))

    def _load(self, cfg):
        from hacs.core.methods import METHODS as REGISTRY
        from ..environment import make_environment
        from ..policies import load_policy, resolve
        spec = Spec.for_task('real_' + cfg['task'], guard_margin='speed' if cfg.get('moving') else 'fixed', **self.changes)
        if self.env is None:
            self._set('loading', 'Loading 1/4: connecting to the robot bridge ...')
            self.env = make_environment(spec)
        else:                                       # (one environment and arm model per page: the planner is built once)
            from ..environment import MOVING_BOUNDS, OBSTACLE_BOUNDS
            env = self.env
            env.spec_, env.task, env.instruction = spec, cfg['task'], cfg['task'].replace('_', ' ')
            env.bounds = MOVING_BOUNDS if spec.guard_margin != 'fixed' else OBSTACLE_BOUNDS
        self.env.motion = not cfg.get('preview')
        if self.policy_key != cfg['policy']:
            if self.policy is not None and hasattr(self.policy, 'close'):
                self.policy.close()                     # (a BAKU server: its process)
            self._set('loading', 'Loading 2/4: the policy ...')
            kind = resolve(cfg['policy'])[0]
            self.policy = load_policy(cfg['policy'], device='cuda', **({'steps': 10} if kind == 'dp' else {}))
            self.policy_key = cfg['policy']
        self._set('loading', 'Loading 3/4: the method ...')
        if self.method is not None:
            self.method.close()                       # (the last one's: HACS's check process on the real arm)
        self.method = REGISTRY[cfg['method']](self.env)
        self.method.horizon = getattr(self.policy, 'Ta', self.method.horizon)   # (the policy's own: BAKU 1, the DP 2)
        self.spec = spec
        self._set('loading', 'Loading 4/4: warming up the policy%s ...' % ((' and ' + PLANNER) if cfg['method'] == 'hacs' else ''))
        warm_up(self.env, self.method, self.policy)
        out = RESULTS / cfg['name']
        out.mkdir(parents=True, exist_ok=True)
        meta = dict(task=spec.task, policy=cfg['policy'], method=cfg['method'], steps=10, preview=bool(cfg.get('preview')),
                    moving=bool(cfg.get('moving')), spec=plain(spec.__dict__), bridge=plain(self.env.info),
                    started=time.strftime('%Y-%m-%d %H:%M:%S'), page=True, campaign=cfg['campaign'] or None,
                    robot=self.arm)
        (out / 'meta.json').write_text(json.dumps(meta, indent=1))
        from ..record import save_run_context
        save_run_context(out)                         # (the code's state and the configs: out/context/)
        self.config = cfg
        self._trial_setup()
        self._set('ready', 'Ready: %s, %s, %s%s. Set up the scene, then Start.%s' % (
            cfg['task'].replace('_', ' '), real_trials.method_label(cfg['method'], self.changes['detour_planner']), cfg['policy'].split('/')[-1],
            ' (preview: no motion)' if cfg.get('preview') else '', self._trial_text()))

    # ----------------------------------------------------------------------------------------------- trials
    def _trial_setup(self):
        """In a campaign (hacs/real/commands/trials.py): the next trial's number and, for HACS, the start image of the
        policy alone's trial with the same number (the obstacle and the objects to place as there); the campaign's
        tables rewritten."""
        c = self.config
        if not c or not c.get('campaign'):
            self.trial = self.summary = None
            return
        key = real_trials.TASK_KEY[c['task']]
        n = real_trials.next_trial(RESULTS / c['name'])
        paired, image = False, None
        if c['method'] == 'hacs':
            paired, image = real_trials.paired_start(RESULTS / c['campaign'], key, n)
        self.trial = dict(campaign=c['campaign'], key=key, label=real_trials.TASKS[key][2], method=c['method'], n=n,
                          of=real_trials.TRIALS, paired=paired, image=None if image is None else str(image))
        self._summarize(c['campaign'])

    def _summarize(self, campaign):
        try:
            with self.sheet_lock:
                rows = real_trials.summarize(campaign)
            if self.trial is not None and self.trial['campaign'] == campaign:
                self.summary = rows
        except Exception:
            traceback.print_exc()

    def _trial_text(self):
        t = self.trial
        if t is None:
            return ''
        label = real_trials.method_label(t['method'], self.changes['detour_planner'])
        if t['n'] > t['of']:
            return ' %d trials done for %s, %s: load the next setup.' % (t['of'], t['label'], label)
        return ' Trial %d of %d (%s, %s)%s.' % (t['n'], t['of'], t['label'], label,
                                               ": place the obstacle and the objects as in the policy alone's start of "
                                               'this trial' if t['paired'] else '')

    def _start_image(self, path):
        """The static camera's view at an episode's start (the arm home, the scene and the obstacle set up): the
        scene to set up again for HACS's trial with the same number."""
        try:
            jpg = http('/view.jpg', timeout=2)
            try:
                jpg = self.scene.view(jpg) if self.scene is not None else jpg
            except Exception:
                pass
            path.write_bytes(jpg)
        except Exception as error:
            print('start image not saved: %r' % error, flush=True)

    def set_obstacle(self, mode):
        if mode not in ('camera', 'none'):
            raise ValueError(mode)
        if self.mode == 'alone' and mode != 'none':
            raise RuntimeError('--mode alone: no obstacles (no tracking, no planner)')
        self._require('empty', 'ready', 'error', 'running')          # (during an episode too: added, switched or cleared)
        if mode != 'camera' and self.mode == 'hacs':
            http('/api/clear', {})
        self.obstacle = dict(mode=mode)
        if self.env is not None:
            self.env.obstacle_source += 1

    def select(self, fx, fy):
        """A click on the static view: the obstacle (EdgeTAM starts on it), during an episode too."""
        self._require('empty', 'ready', 'error', 'running')
        if self.mode != 'hacs':
            raise RuntimeError('--mode alone: no obstacles')
        http('/api/clear', {})                                       # (the last object's points gone before the new one's)
        http('/api/select', dict(fx=fx, fy=fy))
        self.obstacle = dict(mode='camera')
        if self.env is not None:
            self.env.obstacle_source += 1

    # ----------------------------------------------------------------------------------------------- the table
    def table_pick(self, fx, fy):
        self._require('empty', 'ready', 'error')
        point = http_json('/api/table_point', dict(fx=fx, fy=fy), timeout=3)['point']
        self.table_picks.append(point)
        return point

    def table_save(self, scene):
        self._require('empty', 'ready', 'error')
        if len(self.table_picks) < 3:
            raise ValueError('click at least 3 table corners first')
        table = http_json('/api/table_save', dict(points=self.table_picks), timeout=3)['table']
        self.table_picks = []
        scene.refresh_camera()
        if self.env is not None:                    # (the environment's table: from the next episode on)
            self.env.info = self.env._call('info')
            self.env._support = None
        return table

    def table_clear(self):
        self.table_picks = []

    # ----------------------------------------------------------------------------------------------- episodes
    def home(self):
        self._require('ready')
        self._set('homing', 'Going home ...')
        self._worker(self._home)

    def _home(self):
        self.env.reset(0)
        self._set('ready', 'At home.')

    def gripper(self, open_):
        """Opens or closes the gripper while no episode runs (the arm still), on the worker that owns the robot link."""
        self._require('empty', 'ready')
        self._worker(self._gripper, bool(open_))

    def _gripper(self, open_):
        state = self.state
        self.env.gripper(open_)
        self._set(state, 'Gripper %s.' % ('opening' if open_ else 'closing'))

    def start(self, note):
        self._require('ready')
        if self.trial is not None:
            if self.obstacle['mode'] != 'camera':
                raise RuntimeError('trials: place the obstacle and click it on the static view first')
            if self.trial['n'] > self.trial['of']:
                raise RuntimeError('%d trials done for this setup: load the next one (or mark one not countable)' % self.trial['of'])
        if self.mode == 'hacs' and self.config['method'] == 'hacs' and self.obstacle['mode'] == 'camera':
            b = http_json('/api/status')
            if not b.get('points'):
                raise RuntimeError('obstacle "camera" but nothing tracked: click it on the static view, or choose none')
        self._set('homing', 'Starting: going home ...')
        self._worker(self._episode, note)

    def _episode(self, note):
        c = self.config
        out = RESULTS / c['name']
        k = len(list(out.glob('episode_*.json')))
        seed = SEED0 + k
        trial = self.trial['n'] if self.trial is not None else None
        env, o = self.env, dict(self.obstacle)
        env.set_scene([dict(kind='real', note=note, obstacle=o['mode'], trial=trial)])
        env.reset(seed)
        self._start_image(out / f'episode_{k}_start.jpg')
        while not self.keys.empty():
            self.keys.get()
        self.live = dict(k=k, t=0., driver='starting', timeline=[], numbers={})
        self._set('running', 'Episode %d: first plan ...' % k)
        try:
            row, aborted = episode(env, self.method, self.policy, seed, self.keys, self.spec, on_period=self._period,
                                   record=out / f'episode_{k}')
        finally:
            self._clear()
        ended = row['ended']                          # (a campaign's: every end an outcome, hacs/real/commands/trials.py;
        outcome = (real_trials.OUTCOME.get(ended, '') if trial is not None     # else only the operator's verdict)
                   else {'success': 'success', 'failure': 'failed'}.get(ended, ''))
        row.update(k=k, seed=seed, note=note, obstacle=o['mode'], trial=trial, outcome=outcome,
                   policy=c['policy'], campaign=c.get('campaign') or None, time=time.strftime('%Y-%m-%d %H:%M:%S'))
        (out / f'episode_{k}.json').write_text(json.dumps(plain(row)))
        self.last = self._row_summary(row)
        gap = row.get('min_clearance_m')
        kind, _, path = c['policy'].partition(':')
        error = ' | error: %s' % row['error'][:200] if ended == 'error' else ''
        sheet = dict(time=row['time'], task=c['task'].replace('_', ' '),
                     policy=path if kind in KINDS else c['policy'],                 # (its checkpoint file)
                     method=real_trials.method_label(c['method'], self.changes['detour_planner']),
                     obstacle='none' if o['mode'] == 'none' else 'dynamic' if c.get('moving') else 'static', outcome=outcome,
                     duration_s=round(row.get('time_s') or 0., 1), detours=self.last['detours'],
                     closest_cm='' if gap is None else 'contact' if gap < 0. else round(100 * gap, 1),
                     note=('trial %d: ' % trial if trial is not None else '') + note + error, run=c['name'], episode=k)
        with self.sheet_lock:
            new = not SHEET.exists()
            with SHEET.open('a', newline='') as f:
                w = csv.DictWriter(f, SHEET_COLUMNS)
                if new:
                    w.writeheader()
                w.writerow(sheet)
        self._trial_setup()                           # (the next trial)
        if ended == 'error':                          # (saved with what it recorded; the page shows the error)
            raise RuntimeError('episode %d failed (saved%s): %s' % (k, ', outcome failed: change it on the sheet if it was '
                                                                    'not the method' if outcome else '', row['error']))
        self._set('ready', 'Episode %d ended after %.1f s (%s)%s.%s' % (
            k, row.get('time_s') or 0., ended, ', outcome %s' % outcome if outcome else '; set its outcome on the sheet',
            self._trial_text() or ' Set up the next one.'))

    def edit(self, run, episode, field, value):
        """A sheet cell edited on the page: obstacle, outcome or note of the row of run / episode."""
        if field not in ('obstacle', 'outcome', 'note'):
            raise ValueError('only obstacle, outcome and note are edited (the rest is measured)')
        if field in LABELS and value not in LABELS[field] + ('',):
            raise ValueError('%s: one of %s' % (field, ', '.join(LABELS[field])))
        with self.sheet_lock:
            with SHEET.open(newline='') as f:
                rows = list(csv.DictReader(f))
            hit = [r for r in rows if r['run'] == run and r['episode'] == str(episode)]
            if not hit:
                raise ValueError('no row %s / %s' % (run, episode))
            hit[0][field] = value
            tmp = SHEET.with_suffix('.tmp')
            with tmp.open('w', newline='') as f:
                w = csv.DictWriter(f, SHEET_COLUMNS)
                w.writeheader()
                w.writerows(rows)
            tmp.replace(SHEET)
            p = RESULTS / run / f'episode_{episode}.json'
            if field in ('outcome', 'note') and p.exists():          # (the episode's file too: the trials' tables read it)
                row = json.loads(p.read_text())
                row[field] = value
                tmp = p.with_suffix('.tmp')
                tmp.write_text(json.dumps(row))
                tmp.replace(p)
        if '/' in run and field == 'outcome':                       # a campaign's run: its counts and tables again
            campaign = run.split('/')[0]
            if self.state in ('empty', 'ready', 'error') and self.trial is not None and self.config['name'] == run:
                self._trial_setup()
            else:
                self._summarize(campaign)

    def _clear(self):
        """After an episode, whatever its end: no obstacle selected (EdgeTAM stopped), no plan, detour or
        live state; the arm holds."""
        try:
            self.env.hold()
        except Exception:
            pass
        if self.mode == 'hacs':
            try:
                http('/api/clear', {})
            except Exception:
                pass
        self.obstacle = dict(mode='none')
        self.env.measured = []
        m = self.method
        for name, value in (('view', None), ('path', None), ('plan', None)):
            if hasattr(m, name):
                setattr(m, name, value)
        self.live = None

    def _period(self, period):
        """The live state after each 100 ms period: who drives, the timeline, the numbers."""
        m, e, live = self.method, self.env.episode, self.live
        log = getattr(m, 'log', None) or []
        events = [x.get('sent') or '' for x in period.get('events', [])]
        if getattr(m, 'path', None) is not None:
            driver = 'detour'
        elif any(x.startswith('guard') for x in events):
            driver = 'guard stop'
        elif period.get('step', {}).get('executed') == -1:
            driver = 'hold'
        else:
            driver = 'policy'
        conflict = next((x for x in reversed(log) if 'conflict' in x), None)
        detour = next((x for x in reversed(log) if x.get('sent') == 'detour'), None)
        live['timeline'] = (live['timeline'] + [[round(period['t'], 2), driver]])[-200:]
        live.update(t=period['t'], driver=driver, decision=log[-1].get('sent') if log else None,
                    conflict_s=None if conflict is None or conflict.get('conflict') is None else round(0.1 * conflict['conflict'], 1),
                    numbers={'detours': sum(x.get('sent') == 'detour' for x in log),
                             'holds (no path)': sum(x.get('sent') == 'hold: no path' for x in log),
                             'guard stops': sum(x.get('sent') == 'guard: stop' for x in log),
                             'closest to obstacle (cm)': None if e.get('min_clearance_m') is None else round(100 * e['min_clearance_m'], 1),
                             'gap now (cm)': period.get('gap_cm'),
                             'obstacle speed (cm/s)': (None if not self.env.measured else
                                                       round(100 * float(np.linalg.norm(self.env.measured[0]['vel'])), 1)),
                             'detour joint error (rad)': None if detour is None else detour.get('track_rad'),
                             'stale-obstacle holds': e.get('holds_stale'), 'late commands': e.get('late_commands'),
                             'sample / step (ms)': '%s / %s' % (period.get('sample_ms'), period.get('step_ms'))})
        self.message = 'Episode %d running: %s' % (live['k'], {'policy': 'the policy drives', 'detour': 'detour (%s) drives' % PLANNER,
                                                               'hold': 'held: no path around', 'guard stop': 'guard stop'}[driver])

    @staticmethod
    def _row_summary(r):
        m = r.get('method') or {}
        return dict(k=r.get('k'), ended=r['ended'], time_s=r.get('time_s') or 0., success=r.get('success'),
                    contact=bool(r.get('obstacle_moving')), detours=m.get('detours', 0), holds=m.get('holds', 0),
                    min_clearance_m=r.get('min_clearance_m'), holds_stale=r.get('holds_stale'),
                    late_commands=r.get('late_commands'), note=r.get('note'), obstacle=r.get('obstacle'),
                    outcome=r.get('outcome'), trial=r.get('trial'))

    def key(self, k):
        self._require('running')
        self.keys.put(k)

    def status(self):
        with self.lock:
            message, state = self.message, self.state
            if state in ('loading', 'homing'):
                message += ' (%.0f s)' % (time.monotonic() - self.since)
            return dict(mode=self.mode, state=state, message=message, config=self.config, obstacle=self.obstacle,
                        live=self.live, last=self.last, table_picks=len(self.table_picks), trial=self.trial,
                        summary=self.summary)


def checks(session, pcs, scene):
    """What must run, and whether it does: [(name, 'ok' | 'bad' | 'off' | 'wait', detail)]."""
    here, other = pcs.get('here') or {}, pcs.get('other')
    b = here.get('bridge') or {}
    out = []
    if 'static_age_ms' not in b:                                  # (the bridge's page did not answer)
        out.append(('robot side', 'bad', b.get('error', 'starting ...')))
    if session.arm == 'teleop' and 'static_age_ms' in b:          # the teleoperation's state (the bridge's /teleop/state)
        errors = b.get('robot_errors')
        fine = b.get('robot') and errors in (None, '[]')
        out.append(('robot', 'ok' if fine else 'bad', 'connected' if fine else errors if b.get('robot')
                    else 'no /teleop/state: the teleoperation is not running'))
    elif session.arm == 'teleop':
        pass
    elif (r := robot_state(session)) is not None:                # the arm: the torque server's state (the link's)
        fine = r.fault is None and r.mode != 'fault'
        out.append(('robot', 'ok' if fine else 'bad', 'torque server: %s' % r.mode if fine else 'torque server: %s, fault %s'
                    % (r.mode, r.fault)))
    elif session.env is None:
        out.append(('robot', 'wait', 'connecting to the torque server'))
    else:
        out.append(('robot', 'bad', 'no state from the torque server (hacs real server)'))
    if 'static_age_ms' in b:
        for cam, name in (('static', 'static camera'), ('wrist', 'wrist camera')):
            age = b.get(cam + '_age_ms')
            out.append((name, 'ok' if age is not None and age < 500 else 'bad', 'no frames' if age is None else '%d ms old' % age))
    if session.mode == 'alone':
        out.append(('tracking', 'off', 'policy alone'))
    elif other is not None:
        state = 'ok' if other.get('reachable') and other.get('tracker') and not str(other.get('tracker')).startswith('error') else 'bad'
        out.append(('tracker on ' + other['host'], state, '%s, ping %s ms' % (other.get('tracker'), other.get('ping_ms'))))
    else:
        out.append(('tracker (this PC)', 'bad' if b.get('error') else 'ok', b.get('error') or 'local'))
    t = (scene.camera or {}).get('table')
    out.append(('table', 'ok' if t else 'bad', ('saved %s' % t.get('saved', '')) if t else 'none: pick its corners'))
    out.append(('policy', 'ok' if session.policy is not None else 'wait', (session.policy_key or 'not loaded').split('/')[-1]))
    if session.mode == 'hacs':
        ps = session.planner_state
        out.append(('planner (%s)' % PLANNER, 'ok' if ps == 'ready' else 'wait', 'ready' if ps == 'ready' else 'building (once)'))
        o = session.obstacle
        detail = ('none' if o['mode'] == 'none'
                  else '%s points' % b['points'] if b.get('points') else 'camera: nothing tracked')
        out.append(('obstacle', 'ok' if o['mode'] != 'camera' or b.get('points') else 'bad', detail))
    out.append(('session', {'ready': 'ok', 'running': 'ok', 'error': 'bad'}.get(session.state, 'wait'), session.state))
    return out


def results():
    """The sheet's rows, newest first."""
    if not SHEET.exists():
        return []
    with SHEET.open(newline='') as f:
        return list(csv.DictReader(f))[::-1]


PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><title>HACS on the Franka</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fafafa;--fg:#1d1d1f;--mute:#6b6b70;--card:#fff;--line:#e2e2e6;--ok:#1a7f37;--bad:#c62828;--warn:#b26a00;--acc:#2457c5;--det:#0e8fa8}
@media (prefers-color-scheme: dark){:root{--bg:#141416;--fg:#ececf0;--mute:#9a9aa2;--card:#1d1d21;--line:#33333a;--ok:#4cc26a;--bad:#ff6b6b;--warn:#f0a030;--acc:#7aa2ff;--det:#3cc8e6}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}
h1{font-size:18px;margin:0 0 10px}h2{font-size:13px;margin:0 0 8px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}
.wide{grid-column:span 2}@media (max-width:760px){.wide{grid-column:auto}}
label{display:block;margin:6px 0 2px;color:var(--mute);font-size:12px}select,input{width:100%;box-sizing:border-box;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
button{padding:7px 12px;margin:6px 6px 0 0;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);cursor:pointer}
button:disabled{opacity:.4;cursor:default}button.p{background:var(--acc);color:#fff;border-color:var(--acc)}
button.ok{border-color:var(--ok);color:var(--ok)}button.bad{border-color:var(--bad);color:var(--bad)}button.on{background:var(--fg);color:var(--bg)}
img{width:100%;border-radius:6px;display:block}#view{cursor:crosshair}canvas{width:100%;border-radius:6px;display:block;touch-action:none}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;font-variant-numeric:tabular-nums;font-size:13px}.kv div:nth-child(odd){color:var(--mute)}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid var(--line);padding:3px 4px;text-align:left}
.row{display:flex;gap:6px}.row>*{flex:1;min-width:0}.mute{color:var(--mute);font-size:12px}
.chip{border:1px solid var(--line);border-radius:14px;padding:3px 10px;font-size:12px;background:var(--card)}
.chip b{margin-right:4px}.chip.ok b{color:var(--ok)}.chip.bad b{color:var(--bad)}.chip.wait b{color:var(--warn)}.chip.off b{color:var(--mute)}
#driver{font-size:30px;font-weight:700;letter-spacing:.02em}
</style></head><body>
<h1>HACS on the Franka <span id="mode" style="color:var(--mute);font-weight:400"></span></h1>
<div id="checks" style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px"></div>
<div class="grid">
 <div class="card"><h2>Now</h2>
  <div id="driver">&ndash;</div><div id="msg" class="mute" style="font-size:13px;margin:2px 0 8px"></div>
  <canvas id="timeline" width="600" height="34"></canvas>
  <div class="mute" style="display:flex;justify-content:space-between"><span>&minus;20 s</span>
   <span><span style="color:#2e9d4f">&#9632;</span> policy <span style="color:#1aa7c4">&#9632;</span> detour <span style="color:#d64545">&#9632;</span> hold / guard</span><span>now</span></div>
  <div class="kv" id="numbers" style="margin-top:8px"></div>
  <div id="last" class="mute" style="margin-top:8px"></div>
 </div>
 <div class="card wide"><h2>Cameras</h2>
  <div class="row" style="align-items:flex-start"><img id="view" src="/view.jpg" alt="static camera" style="flex:2">
   <img id="wrist" src="/wrist.jpg" alt="wrist camera" style="flex:1"></div>
  <div class="row" style="align-items:center;margin-top:4px"><span class="mute" style="flex:0 0 auto">A click on the static view:</span>
   <span style="flex:0 0 auto"><button id="cm_obstacle" onclick="clickMode('obstacle')">selects the obstacle</button><button id="cm_table" onclick="clickMode('table')">adds a table corner</button></span></div>
  <div class="mute">plan horizon <span class=ok>&#9679; clear</span> <span class=bad>&#9679; conflict</span> &middot; <span style="color:var(--det)">detour</span> &middot;
   <span class=bad>obstacle</span> &middot; <span style="color:#d8c020">+</span> table corners &middot; &#9675; hand</div>
 </div>
 <div class="card wide"><h2>3D view</h2>
  <canvas id="scene3d" width="900" height="520"></canvas>
  <div class="row" style="align-items:center"><span class="mute" style="flex:0 0 auto">drag to turn, wheel to zoom</span>
   <span style="flex:0 0 auto"><button onclick="preset('iso')">Iso</button><button onclick="preset('top')">Top</button><button onclick="preset('front')">Front</button><button onclick="preset('side')">Side</button></span></div>
 </div>
 <div class="card"><h2>Setup</h2>
  <label>Campaign (trials, 10 per task and method: results/real/&lt;campaign&gt;/; empty: a free run)</label>
  <input id="campaign" oninput="trialMode()">
  <label>Task</label><select id="task" onchange="trialPolicy()"></select>
  <label>Policy</label><select id="policy"></select>
  <div class="row"><div><label>Method</label><select id="method"><option value="hacs">HACS</option><option value="native">policy alone</option></select></div>
  <div><label>Run name</label><input id="name"></div></div>
  <div class="mute" id="trialhint"></div>
  <label><input type="checkbox" id="preview" style="width:auto"> preview (no motion)</label>
  <label><input type="checkbox" id="moving" style="width:auto"> moving obstacle (speed margin, 10 m/s&sup2; bound)</label>
  <button class="p" id="b_load" onclick="load()">Load</button>
 </div>
 <div class="card"><h2>Episode</h2>
  <label>Note</label><input id="note" placeholder="scene, obstacle placement">
  <button class="p" id="b_start" onclick="post('/api/start',{note:val('note')})">Start</button><button id="b_home" onclick="post('/api/home',{})">Home</button><button id="b_gopen" onclick="post('/api/gripper',{open:true})">Open gripper</button><button id="b_gclose" onclick="post('/api/gripper',{open:false})">Close gripper</button><br>
  <button class="k ok" onclick="key('s')">Success</button><button class="k bad" onclick="key('f')">Failure</button><button class="k" onclick="key('q')">Not countable</button>
  <div class="mute" style="margin-top:8px">Start: the arm goes home (no wait if it is there), the first plan is made, the episode runs.
   Success / Failure end it with that outcome; the time cap (60 s) or 20 s without progress end it failed; Not countable ends it
   uncounted (in a campaign the trial is run again). Its row goes to the sheet below (the outcome can be changed there).</div>
 </div>
 <div class="card" id="trcard"><h2>Trials</h2>
  <div id="trinfo" style="font-size:15px;font-weight:600">No campaign loaded (Setup: Campaign).</div>
  <div id="trsub" class="mute" style="margin:2px 0 6px"></div>
  <div id="trref" style="display:none"><div class="mute">The policy alone's start of this trial: place the obstacle and the objects as here</div>
   <img id="trimg" alt="reference"></div>
  <table id="trsum" style="margin-top:6px"></table>
 </div>
 <div class="card" id="ocard"><h2>Obstacle</h2>
  <div id="omode" class="mute"></div>
  <div class="row"><button onclick="clickMode('obstacle')">Camera (click it)</button><button onclick="obst('none')">None</button></div>
 </div>
 <div class="card"><h2>Table</h2>
  <div id="tinfo" class="mute"></div>
  <button onclick="clickMode('table')">Pick corners</button><button class="p" onclick="post('/api/table_save',{})">Save table</button><button onclick="post('/api/table_clear',{})">Clear picks</button>
  <div class="mute" style="margin-top:6px">Click 3 or more table corners on the static view (the depth under each click), then Save. Used from the next episode on; the planner needs no restart (it gets the table at every episode's start).</div>
 </div>
 <div class="card wide"><h2>Results (results/real/episodes.csv)</h2><table id="results"></table></div>
</div>
<script>
const $=id=>document.getElementById(id), val=id=>$(id).value;
let MODE='hacs', CLICK='obstacle', STATE='empty';
function post(u,b){return fetch(u,{method:'POST',body:JSON.stringify(b)}).then(r=>r.json()).then(j=>{if(j.error)alert(j.error);tick();return j})}
function key(k){post('/api/key',{key:k})}
function obst(m){post('/api/obstacle',{mode:m})}
function load(){post('/api/load',{task:val('task'),policy:val('policy'),method:val('method'),name:val('name'),campaign:val('campaign'),preview:$('preview').checked,moving:$('moving').checked})}
let OPT=null,REF='';
// a campaign: the trial tasks only (in their order), each with its policy; the run name is campaign/<task>_<method>
function trialMode(){if(!OPT)return;const on=val('campaign').trim()!=''&&OPT.mode!='alone',cur=val('task');
 const list=on?OPT.trials.tasks.map((t,i)=>[t.task,(i+1)+'. '+t.label]):OPT.tasks.map(t=>[t,t.replaceAll('_',' ')]);
 $('task').innerHTML=list.map(([v,l])=>`<option value="${v}">${l}</option>`).join('');if(list.some(([v])=>v==cur))$('task').value=cur;
 $('name').disabled=on;$('preview').disabled=$('moving').disabled=on||OPT.mode=='alone';if(on){$('preview').checked=$('moving').checked=false}
 trialPolicy()}
function trialPolicy(){if(!OPT)return;const c=val('campaign').trim(),t=OPT.trials.tasks.find(x=>x.task==val('task'));
 if(c&&t){if(![...$('policy').options].some(o=>o.value==t.policy))$('policy').insertAdjacentHTML('afterbegin',`<option>${t.policy}</option>`);
  $('policy').value=t.policy;$('name').value=c+'/'+t.key+'_'+val('method');
  $('trialhint').textContent='Trials: '+OPT.trials.of+' per task and method, the policy alone first, then HACS on the same boxes. Run: '+val('name')}
 else $('trialhint').textContent=''}
$('method').onchange=trialPolicy;
const PCT=x=>x==null?'–':Math.round(100*x)+'%',ML={native:'policy alone',hacs:'HACS + HERMES'};   // (hacs: the planner's, /api/options)
function trials(st){const t=st.trial,sum=st.summary;
 if(!t){$('trinfo').textContent='No campaign loaded (Setup: Campaign).';$('trsub').textContent='';$('trref').style.display='none';$('trsum').innerHTML='';REF='';return}
 $('trinfo').textContent=t.n>t.of?`${t.label}, ${ML[t.method]}: all ${t.of} trials done`:`Trial ${t.n} of ${t.of}: ${t.label}, ${ML[t.method]}`;
 $('trsub').textContent=`campaign ${t.campaign}`+(t.method=='hacs'?(t.paired?' · as the policy alone\'s trial '+t.n:' · no policy-alone trial '+t.n):'');
 const ref=t.image?t.campaign+t.key+t.n:'';if(ref!==REF){REF=ref;$('trref').style.display=ref?'':'none';if(ref)$('trimg').src='/api/reference.jpg?'+Date.now()}
 const lab=k=>k=='all'?'all tasks':(OPT?OPT.trials.tasks.findIndex(x=>x.key==k)+1+'. '+OPT.trials.tasks.find(x=>x.key==k).label:k);
 $('trsum').innerHTML='<tr><th>task</th><th>method</th><th>trials</th><th>success</th><th>collisions</th><th>safe success</th><th>mean time</th><th>min gap</th><th>detours</th></tr>'+
  (sum||[]).map(r=>`<tr${r.task=='all'?' style="font-weight:600"':''}><td>${lab(r.task)}</td><td>${ML[r.method]}</td><td>${r.trials}</td><td>${r.success} (${PCT(r.success_rate)})</td><td>${r.collisions} (${PCT(r.collision_rate)})</td>`+
  `<td>${r.safe_success} (${PCT(r.safe_success_rate)})</td><td>${r.mean_time_success_s??'–'} s</td><td>${r.min_clearance_cm??'–'} cm</td><td>${r.detours_per_trial??'–'}</td></tr>`).join('')}
function clickMode(m){if(MODE=='alone'&&m=='obstacle')m='table';CLICK=m;$('cm_obstacle').className=m=='obstacle'?'on':'';$('cm_table').className=m=='table'?'on':''}
function kv(el,o){el.innerHTML=Object.entries(o).map(([k,v])=>`<div>${k}</div><div>${v===null||v===undefined?'&ndash;':v}</div>`).join('')}
$('view').onclick=e=>{const r=$('view').getBoundingClientRect(),fx=(e.clientX-r.left)/r.width,fy=(e.clientY-r.top)/r.height;
 post(CLICK=='table'?'/api/table_point':'/api/select',{fx:fx,fy:fy})};
function refresh(id,url,ms){const el=$(id);const next=()=>setTimeout(()=>{el.src=url+'?'+Date.now()},ms);
 el.onload=next;el.onerror=()=>setTimeout(next,1000);el.src=url+'?'+Date.now()}
refresh('view','/view.jpg',150);refresh('wrist','/wrist.jpg',300);
fetch('/api/options').then(r=>r.json()).then(o=>{MODE=o.mode;OPT=o;ML.hacs='HACS + '+o.planner;DRIVER.detour[0]='DETOUR ('+o.planner+')';
 $('mode').textContent=o.mode=='alone'?'(policy alone, no obstacles)':'(obstacles: tracking + '+o.planner+')';
 if(o.mode=='alone'){$('method').innerHTML='<option value="native">policy alone</option>';$('moving').disabled=true;$('ocard').style.display='none';$('cm_obstacle').style.display='none'}
 clickMode(o.mode=='alone'?'table':'obstacle');
 $('task').innerHTML=o.tasks.map(t=>`<option value="${t}">${t.replaceAll('_',' ')}</option>`).join('');
 $('policy').innerHTML=o.policies.map(p=>`<option>${p}</option>`).join('');$('name').value=o.name;
 if(o.mode!='alone'){if(o.planner=='HERMES')$('campaign').value=o.trials.campaign;else $('campaign').disabled=true;   // (trials: HERMES only)
  $('method').value=o.method||'native';$('task').innerHTML=''}else{$('campaign').disabled=true}trialMode();
 fetch('/api/status').then(r=>r.json()).then(s=>{const c=s.session.config;if(!c)return;   // (a reload: the loaded setup shown)
  $('campaign').value=c.campaign||'';trialMode();$('task').value=c.task;$('method').value=c.method;trialPolicy();
  if(![...$('policy').options].some(x=>x.value==c.policy))$('policy').insertAdjacentHTML('afterbegin',`<option>${c.policy}</option>`);
  $('policy').value=c.policy;if(!c.campaign)$('name').value=c.name})});
const DRIVER={policy:['POLICY','#2e9d4f'],detour:['DETOUR (HERMES)','#1aa7c4'],hold:['HOLD: no path','#d64545'],'guard stop':['GUARD STOP','#d64545'],starting:['STARTING','#d68a1c']};
const STATE_LABEL={empty:['CHOOSE A POLICY, THEN LOAD','#8a8a90'],loading:['LOADING','#d68a1c'],homing:['GOING HOME','#d68a1c'],ready:['READY','#8a8a90'],error:['ERROR','#d64545']};
function timeline(l){const c=$('timeline'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
 x.fillStyle='rgba(128,128,128,.15)';x.fillRect(0,0,c.width,c.height);if(!l||!l.timeline.length)return;
 const now=l.t,t0=now-20,col={policy:'#2e9d4f',detour:'#1aa7c4',hold:'#d64545','guard stop':'#d64545'};
 l.timeline.forEach(([t,d],i)=>{const t1=i+1<l.timeline.length?l.timeline[i+1][0]:now+0.1;if(t1<t0)return;
  const a=Math.max(0,(Math.max(t,t0)-t0)/20*c.width),b=(t1-t0)/20*c.width;x.fillStyle=col[d]||'#888';x.fillRect(a,0,Math.max(1,b-a),c.height)})}
function tick(){fetch('/api/status').then(r=>r.json()).then(s=>{
 const sym={ok:'&#10003;',bad:'&#10007;',wait:'&#8230;',off:'&ndash;'};
 $('checks').innerHTML=s.checks.map(([n,st,d])=>`<span class="chip ${st}"><b>${sym[st]}</b>${n}: <span style="color:var(--mute)">${d}</span></span>`).join('');
 const st=s.session;STATE=st.state;const l=st.live;
 const [lab,colr]=st.state=='running'&&l?(DRIVER[l.driver]||[l.driver,'#888']):(STATE_LABEL[st.state]||[st.state,'#888']);
 $('driver').textContent=lab+(st.state=='running'&&l?'  '+l.t.toFixed(1)+' s':'');$('driver').style.color=colr;
 $('msg').textContent=st.message+(l&&l.conflict_s!=null&&l.driver=='policy'?' · conflict predicted '+l.conflict_s+' s ahead':'');
 timeline(l);kv($('numbers'),l?l.numbers:{});
 $('last').textContent=st.last?`Last episode ${st.last.k}${st.last.trial?' (trial '+st.last.trial+')':''}: ${st.last.ended}${st.last.outcome?' → '+st.last.outcome:''}, ${st.last.time_s.toFixed(1)} s, detours ${st.last.detours}, closest ${st.last.min_clearance_m==null?'–':(100*st.last.min_clearance_m).toFixed(1)+' cm'}${st.last.note?' · '+st.last.note:''}`:'';
 trials(st);
 const idle=['empty','ready','error'].includes(st.state);
 $('b_load').disabled=!idle;$('b_start').disabled=st.state!='ready';$('b_home').disabled=st.state!='ready';$('b_gopen').disabled=$('b_gclose').disabled=!['empty','ready'].includes(st.state);
 document.querySelectorAll('button.k').forEach(b=>b.disabled=st.state!='running');
 $('omode').textContent='now: '+(st.obstacle.mode=='camera'?'the camera\'s (EdgeTAM)':'none');
 $('tinfo').textContent=`${st.table_picks} corner(s) picked`+(CLICK=='table'?' · clicks on the static view add corners':'');
 const sheet=JSON.stringify(s.results);if(sheet!==SHEET){SHEET=sheet;drawSheet(s.results)}   // (redrawn only when it changes: edits keep focus)
})}
setInterval(tick,500);tick();
// ---------------------------------------------------------------- 3D view: base frame, orbit about a point over the table
const cv=$('scene3d'),g=cv.getContext('2d');let V={yaw:-0.785,pitch:0.5,dist:1.7},TGT=[0.4,0,0.3],SC=null;
const PRE={iso:[-0.785,0.55],top:[0,1.55],front:[-1.5708,0.05],side:[0,0.05]};
function preset(n){V.yaw=PRE[n][0];V.pitch=PRE[n][1]}
function P(p){const x=p[0]-TGT[0],y=p[1]-TGT[1],z=p[2]-TGT[2],cy=Math.cos(V.yaw),sy=Math.sin(V.yaw),cp=Math.cos(V.pitch),sp=Math.sin(V.pitch);
 const xr=cy*x-sy*y,yr=sy*x+cy*y,up=yr*sp+z*cp,d=-yr*cp+z*sp,f=cv.height*1.15/Math.max(0.2,V.dist-d);return [cv.width/2+xr*f,cv.height/2-up*f,d,f]}
function line(a,b,col,w){const p=P(a),q=P(b);g.strokeStyle=col;g.lineWidth=w||1;g.beginPath();g.moveTo(p[0],p[1]);g.lineTo(q[0],q[1]);g.stroke()}
function poly(pts,col,w,close,fill){if(pts.length<2)return;g.beginPath();pts.map(P).forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));
 if(close)g.closePath();if(fill){g.fillStyle=fill;g.fill()}if(col){g.strokeStyle=col;g.lineWidth=w||1;g.stroke()}}
function boxEdges(lo,hi,col,w){const c=[];for(const z of[lo[2],hi[2]])for(const [x,y] of[[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])c.push([x,y,z]);
 [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(([a,b])=>line(c[a],c[b],col,w))}
// voxels (centres, half size h) as filled cubes, every face drawn far to near
// the sheet: obstacle and outcome as menus, the note as text, each change saved to results/real/episodes.csv
const COLS=['time','task','policy','method','obstacle','outcome','duration_s','detours','closest_cm','note'],
 OPTS={obstacle:['none','static','dynamic'],outcome:['','success','failed','not countable']};let SHEET=null;
function cell(r,c){const id=`data-run="${r.run}" data-ep="${r.episode}" data-f="${c}"`,v=(r[c]??'').replaceAll('"','&quot;');
 if(OPTS[c])return `<select ${id} onchange="edit(this)">${OPTS[c].map(o=>`<option${o==r[c]?' selected':''} value="${o}">${o||'–'}</option>`).join('')}</select>`;
 if(c=='note')return `<input ${id} value="${v}" onchange="edit(this)">`;return r[c]??''}
function drawSheet(rows){$('results').innerHTML='<tr>'+COLS.map(c=>`<th>${c.replace('_',' ')}</th>`).join('')+'</tr>'+
 rows.map(r=>'<tr>'+COLS.map(c=>`<td>${cell(r,c)}</td>`).join('')+'</tr>').join('')}
function edit(e){post('/api/sheet',{run:e.dataset.run,episode:e.dataset.ep,field:e.dataset.f,value:e.value})}
const FACES=[[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
function cubes(cs,h,col){const fs=[];cs.forEach(c=>{const k=[];for(const z of[-h,h])for(const [x,y] of[[-h,-h],[h,-h],[h,h],[-h,h]])k.push(P([c[0]+x,c[1]+y,c[2]+z]));
 FACES.forEach(f=>fs.push([f.map(i=>k[i]),(k[f[0]][2]+k[f[1]][2]+k[f[2]][2]+k[f[3]][2])/4]))});
 g.fillStyle=col;g.strokeStyle='rgba(0,0,0,.35)';g.lineWidth=0.6;
 fs.sort((a,b)=>a[1]-b[1]).forEach(([q])=>{g.beginPath();q.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.closePath();g.fill();g.stroke()})}
function draw3d(){const dark=matchMedia('(prefers-color-scheme: dark)').matches,fg=dark?'#d8d8de':'#333',mute=dark?'#55555c':'#c4c4ca';
 g.clearRect(0,0,cv.width,cv.height);
 for(let i=-2;i<=6;i++){line([i*0.25,-1,0],[i*0.25,1,0],mute,1)}for(let j=-4;j<=4;j++){line([-0.5,j*0.25,0],[1.5,j*0.25,0],mute,1)}
 line([0,0,0],[0.15,0,0],'#d64545',3);line([0,0,0],[0,0.15,0],'#2e9d4f',3);line([0,0,0],[0,0,0.15],'#2457c5',3);
 if(!SC)return;const s=SC;
 if(s.table&&s.table.length>=3){const c=s.table.slice(),m=c.reduce((a,p)=>[a[0]+p[0]/c.length,a[1]+p[1]/c.length],[0,0]);
  c.sort((a,b)=>Math.atan2(a[1]-m[1],a[0]-m[0])-Math.atan2(b[1]-m[1],b[0]-m[0]));poly(c,fg,1,true,dark?'rgba(160,140,100,.18)':'rgba(160,130,90,.18)')}
 if(s.workspace)boxEdges(s.workspace[0],s.workspace[1],dark?'#6a6a72':'#a8a8b0',1);
 if(s.voxels)cubes(s.voxels,s.voxel/2,'#e04040');
 if(s.hacs){const h=s.hacs;g.lineCap='round';g.strokeStyle=dark?'rgba(255,220,60,.22)':'rgba(220,160,0,.22)';
  h.a.forEach((a,i)=>{const p=P(a),q=P(h.b[i]);g.lineWidth=Math.max(2,h.r[i]*(p[3]+q[3]));g.beginPath();g.moveTo(p[0],p[1]);g.lineTo(q[0],q[1]);g.stroke()});
  g.lineCap='butt';const c=[0,1,2].map(k=>h.a.reduce((t,a,i)=>t+(a[k]+h.b[i][k])/2,0)/h.a.length),e=c.map((x,k)=>x+h.v[k]),q=P(e);
  line(c,e,'#c040d0',3);g.beginPath();g.arc(q[0],q[1],4,0,2*Math.PI);g.fillStyle='#c040d0';g.fill()}
 (s.picks||[]).forEach(p=>{const q=P(p);g.fillStyle='#d8c020';g.fillRect(q[0]-4,q[1]-4,8,8)});
 if(s.camera){const q=P(s.camera);g.fillStyle=fg;g.font='11px system-ui';g.fillText('static camera',q[0]+6,q[1]);g.fillRect(q[0]-3,q[1]-3,6,6)}
 const sp=(s.spheres||[]).map(c=>[c,P(c)]).sort((a,b)=>a[1][2]-b[1][2]);
 sp.forEach(([c,p])=>{g.beginPath();g.arc(p[0],p[1],Math.max(1,c[3]*p[3]),0,2*Math.PI);g.fillStyle=dark?'rgba(200,200,210,.22)':'rgba(90,90,100,.18)';g.fill();g.strokeStyle=dark?'rgba(220,220,230,.45)':'rgba(60,60,70,.35)';g.lineWidth=1;g.stroke()});
 if(s.links&&s.links.length)poly(s.links,fg,4);
 if(s.detour&&s.detour.length)poly(s.detour,'#1aa7c4',4);
 if(s.plan&&s.plan.length){if(s.tcp)poly([s.tcp].concat(s.plan.map(p=>p.slice(0,3))),dark?'#ffffff88':'#00000066',1);
  s.plan.forEach(p=>{const q=P(p);g.beginPath();g.arc(q[0],q[1],4.5,0,2*Math.PI);g.fillStyle=p[3]?'#2e9d4f':'#e04040';g.fill()})}
 if(s.tcp){const q=P(s.tcp);g.beginPath();g.arc(q[0],q[1],7,0,2*Math.PI);g.strokeStyle=fg;g.lineWidth=2;g.stroke()}}
let drag=null;
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
cv.onpointerup=()=>{drag=null};
cv.onpointermove=e=>{if(!drag)return;
 V.yaw-=(e.clientX-drag[0])*0.008;V.pitch=Math.min(1.55,Math.max(-0.2,V.pitch+(e.clientY-drag[1])*0.008));drag=[e.clientX,e.clientY];draw3d()};
cv.onwheel=e=>{e.preventDefault();V.dist=Math.min(7,Math.max(0.8,V.dist*Math.exp(e.deltaY*0.001)));draw3d()};cv.ondblclick=()=>{preset('iso');V.dist=1.7;draw3d()};
function scene(){fetch('/api/scene').then(r=>r.json()).then(s=>{if(!s.error)SC=s;draw3d()}).catch(()=>{}).finally(()=>setTimeout(scene,200))}
scene();
</script></body></html>'''


def serve(session, monitor, scene, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, kind='application/json', code=200):
            try:
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):  # (the browser dropped a refresh it no longer wanted)
                pass

        def _json(self, data, code=200):
            self._send(json.dumps(plain(data)).encode(), code=code)

        def do_GET(self):
            try:
                if self.path.startswith('/view.jpg'):
                    jpg = http('/view.jpg')
                    try:
                        jpg = scene.view(jpg)
                    except Exception:                       # (the plain view rather than none)
                        traceback.print_exc()
                    self._send(jpg, 'image/jpeg')
                elif self.path.startswith('/wrist.jpg'):
                    self._send(http('/wrist.jpg'), 'image/jpeg')
                elif self.path.startswith('/api/reference.jpg'):       # (the policy alone's start of this HACS trial)
                    t = session.trial
                    if t is None or not t.get('image'):
                        self._json({'error': 'no reference'}, 404)
                    else:
                        self._send(Path(t['image']).read_bytes(), 'image/jpeg')
                elif self.path.startswith('/api/scene'):
                    self._json(scene.json())
                elif self.path == '/api/status':
                    pcs = monitor.status()
                    self._json(dict(session=session.status(), pcs=pcs, checks=checks(session, pcs, scene), results=results()))
                elif self.path == '/api/options':
                    self._json(dict(mode=session.mode, planner=PLANNER, arm=session.arm, method=session.method_default,
                                    tasks=list(REAL_TASKS), policies=policies(),
                                    name=time.strftime(session.mode + '_%Y%m%d_%H%M'),
                                    trials=dict(campaign=time.strftime('trials_%Y%m%d'), of=real_trials.TRIALS,
                                                tasks=[dict(key=k, task=v[0], policy=v[1], label=v[2])
                                                       for k, v in real_trials.TASKS.items()])))
                else:
                    self._send(PAGE.encode(), 'text/html')
            except Exception as error:
                self._json({'error': str(error)}, 503)

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                route, out = self.path, {'ok': True}
                if route == '/api/load':
                    session.load(body)
                elif route == '/api/start':
                    session.start(body.get('note', ''))
                elif route == '/api/home':
                    session.home()
                elif route == '/api/gripper':
                    session.gripper(body.get('open', True))
                elif route == '/api/key':
                    session.key(body['key'])
                elif route == '/api/sheet':
                    session.edit(body['run'], body['episode'], body['field'], body['value'])
                elif route == '/api/obstacle':
                    session.set_obstacle(body['mode'])
                elif route == '/api/select':
                    session.select(float(body['fx']), float(body['fy']))
                elif route == '/api/table_point':
                    out = {'point': session.table_pick(float(body['fx']), float(body['fy']))}
                elif route == '/api/table_save':
                    out = {'table': session.table_save(scene)}
                elif route == '/api/table_clear':
                    session.table_clear()
                else:
                    raise ValueError('unknown route %s' % route)
                self._json(out)
            except Exception as error:
                self._json({'error': str(error)}, 400)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print('HACS page: http://localhost:%d' % port, flush=True)
    server.serve_forever()


def main(argv=None):
    global PLANNER
    p = argparse.ArgumentParser(prog='hacs real page', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=8800)
    p.add_argument('--mode', choices=['hacs', 'alone'], default='hacs')
    p.add_argument('--planner', default='hermes', choices=PLANNERS, help="HACS's detour planner (default hermes)")
    p.add_argument('--arm', default=None, choices=tuple(ARMS),
                   help="the arm's command path: the torque server or the teleoperation (default: teleop with cuRobo, "
                        "else server)")
    p.add_argument('--method', default=None, choices=METHODS, help='the method chosen first in Setup')
    p.add_argument('--tracker-host', default='local', help="the tracking PC's ssh host (status only); 'local' / 'none'")
    args = p.parse_args(argv)
    try:
        variant(args.planner, args.arm)
    except ValueError as error:
        p.error(str(error))
    if args.mode == 'alone' and args.method == 'hacs':
        p.error("--mode alone: the policy alone ('native')")
    PLANNER = real_trials.PLANNER_NAME[args.planner]
    if args.planner != 'curobo':
        os.environ.pop('HACS_CUROBO_ADDRESS', None)
    session = Session(args.mode, args.planner, args.arm, args.method)
    scene = Scene(session)
    session.scene = scene
    try:
        serve(session, Monitor(args.tracker_host), scene, args.port)
    finally:
        if session.env is not None:
            session.env.hold()
            session.env.close()
