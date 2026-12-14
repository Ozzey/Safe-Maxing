"""Everything of a real episode kept, in results/real/<run>/episode_<k>/ beside episode_<k>.json (the row, the per-period trace with the
policy's every plan, HACS's log with each detour's nominal path, the error and its traceback if the episode failed):

  <camera>.mp4       every frame of each camera as the environment received it from the bridge (~30 fps), H.264 at
                     crf 17 (visually lossless; ffmpeg); frames.npz: per frame its camera stamp (unix s), the episode clock
                     when it came, and whether the policy was given it (observations.npz)
  robot.npz          every robot state the environment read (every 20 ms command: q, dq, O_T_EE, the Hand's width)
  server.npz         the torque server (hacs/real/torque_server.py): every snapshot (t, seq, tick, mode, q, dq, q_ref, dq_ref,
                     tau_cmd, f_ext, width, counters) and every answer (kind, flags, u, path points, ms after its snapshot)
  telemetry.bin      the server's 1 kHz record over the episode (float32; columns in telemetry.json), when it runs with
                     --log (hacs real server starts it with one, into results/real/logs)
  obstacle.npz       every new obstacle measurement (the clock, the camera stamp, its voxels, the centre)
  observations.npz   every observation given to the policy (the clock, the frames' stamp, robot_obs, the obstacle box)

At the episode's start the free disk space is checked: below MIN_FREE_GB no videos and no telemetry (the rest is
small). A run folder also gets the code's state (save_run_context: commit, changes, the configs used).
"""
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

import hacs.core
from hacs import config

LOGS = config.LOGS                  # the server's --log folder
MIN_FREE_GB = 3.0                   # GB: less free disk at an episode's start: no videos, no 1 kHz telemetry
CRF = 17                            # H.264 quality (lower: better; 17 ~ visually lossless)
TELEMETRY_WAIT_S = 10.              # s: the server's writer saves an episode's ticks within this


class Video:
    """One camera's frames to an H.264 file through ffmpeg (its own process), in a thread of its own."""

    def __init__(self, path, shape):
        h, w = shape[:2]
        self.path = path
        self.process = subprocess.Popen(
            ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h), '-r', '30',
             '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(CRF), '-pix_fmt', 'yuv420p', str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.queue, self.written, self.dropped, self.error = queue.Queue(maxsize=90), 0, 0, None
        self.shape = tuple(shape)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def put(self, frame):
        if frame.shape != self.shape:
            self.dropped += 1
            return
        try:
            self.queue.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def _loop(self):
        while True:
            frame = self.queue.get()
            if frame is None:
                break
            try:
                self.process.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
                self.written += 1
            except (BrokenPipeError, OSError) as error:
                self.error = repr(error)
                break

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=10.)
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=30.)
        except subprocess.TimeoutExpired:
            self.process.kill()
        err = self.process.stderr.read().decode(errors='ignore').strip() if self.process.stderr else ''
        return dict(file=self.path.name, frames=self.written, dropped=self.dropped,
                    error=self.error or (err[-300:] if self.process.returncode else None))


class Recorder:
    """An episode's recording (module docstring); the environment calls its hooks, close() writes the rest."""

    def __init__(self, env, folder):
        self.env, self.folder = env, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.folder).free / 1e9
        self.heavy = free >= MIN_FREE_GB and shutil.which('ffmpeg') is not None
        self.notes = [] if self.heavy else ['%.1f GB free (or no ffmpeg): no videos, no 1 kHz telemetry' % free]
        self.lock = threading.Lock()
        self.videos, self.frames, self.seen = {}, [], None
        self.robot, self.obstacle, self.observations = [], [], []
        self.began = time.time()
        link = getattr(env, 'link', None)
        self.link = link
        if link is not None:
            link.record = []
            self.first_tick = link.latest().tick

    # ----------------------------------------------------------------------------------------------- hooks
    def frame(self, fr, clock):
        """A frame set from the bridge (dict(frames={camera: RGB}, stamp)); the stream thread's."""
        if fr is None or fr.get('stamp') == self.seen:
            return
        self.seen = fr['stamp']
        with self.lock:
            self.frames.append((float(fr['stamp']), float(clock)))
        if not self.heavy:
            return
        for cam, img in fr['frames'].items():
            if img is None:
                continue
            v = self.videos.get(cam)
            if v is None:
                try:
                    v = self.videos[cam] = Video(self.folder / ('%s.mp4' % cam), img.shape)
                except OSError as error:
                    self.notes.append('video %s: %r' % (cam, error))
                    self.heavy = False
                    return
            v.put(img)

    def state(self, clock, s):
        self.robot.append((float(clock), np.asarray(s['q'], float), np.asarray(s['dq'], float),
                           np.asarray(s['o_t_ee'], float).reshape(4, 4), float(s['gripper_width'])))

    def measurement(self, clock, stamp, voxels, pos):
        self.obstacle.append((float(clock), float(stamp), np.asarray(voxels, np.float32), np.asarray(pos, float)))

    def observation(self, clock, stamp, robot_obs, obstacle):
        self.observations.append((float(clock), float(stamp), np.asarray(robot_obs, np.float32), np.asarray(obstacle, np.float32)))

    # ----------------------------------------------------------------------------------------------- the end
    def close(self):
        """Everything written; returns what was kept (dict, for the episode's row)."""
        out = dict(folder=str(self.folder), notes=self.notes)
        videos = {cam: v.close() for cam, v in self.videos.items()}
        out['videos'] = videos
        with self.lock:
            frames = list(self.frames)
        used = {round(o[1], 6) for o in self.observations}
        if frames:
            stamps = np.array(frames)
            np.savez_compressed(self.folder / 'frames.npz', stamp=stamps[:, 0], clock=stamps[:, 1],
                                observed=np.array([round(s, 6) in used for s in stamps[:, 0]]))
        if self.robot:
            r = self.robot
            np.savez_compressed(self.folder / 'robot.npz', clock=np.array([x[0] for x in r]), q=np.array([x[1] for x in r]),
                                dq=np.array([x[2] for x in r]), O_T_EE=np.array([x[3] for x in r]),
                                width=np.array([x[4] for x in r]))
        if self.obstacle:
            o = self.obstacle
            counts = np.array([len(x[2]) for x in o])
            np.savez_compressed(self.folder / 'obstacle.npz', clock=np.array([x[0] for x in o]), stamp=np.array([x[1] for x in o]),
                                pos=np.array([x[3] for x in o]),
                                voxel_count=counts, voxels=np.concatenate([x[2] for x in o]) if counts.sum() else np.zeros((0, 3)))
        if self.observations:
            b = self.observations
            np.savez_compressed(self.folder / 'observations.npz', clock=np.array([x[0] for x in b]),
                                frame_stamp=np.array([x[1] for x in b]), robot_obs=np.array([x[2] for x in b]),
                                obstacle=np.array([x[3] for x in b]))
        out.update(frames=len(frames), robot_states=len(self.robot), obstacle_measurements=len(self.obstacle),
                   observations=len(self.observations))
        if self.link is not None:
            out.update(self._server())
        return out

    def _server(self):
        link, out = self.link, {}
        rec, link.record = link.record or [], None
        snaps = [x for x in rec if x[0] == 's']
        answers = [x for x in rec if x[0] == 'a']
        if snaps:
            S = [x[1] for x in snaps]
            arr = lambda f: np.array([f(s) for s in S])          # noqa: E731
            np.savez_compressed(
                self.folder / 'server.npz', received=np.array([x[2] for x in snaps]), t=arr(lambda s: s.t), seq=arr(lambda s: s.seq),
                tick=arr(lambda s: s.tick), mode=arr(lambda s: s.mode_code), fault=arr(lambda s: s.fault_code),
                q=arr(lambda s: s.q), dq=arr(lambda s: s.dq), q_ref=arr(lambda s: s.q_ref), dq_ref=arr(lambda s: s.dq_ref),
                O_T_EE=arr(lambda s: s.O_T_EE), tau_cmd=arr(lambda s: s.tau_cmd), f_ext=arr(lambda s: s.f_ext),
                width=arr(lambda s: s.width), grip_target=arr(lambda s: s.grip_target), jv_ratio_max=arr(lambda s: s.jv_ratio_max),
                deadline_misses=arr(lambda s: s.deadline_misses), stale_commands=arr(lambda s: s.stale_commands),
                rejected_commands=arr(lambda s: s.rejected_commands), torque_sat_ticks=arr(lambda s: s.torque_sat_ticks),
                rate_limited_ticks=arr(lambda s: s.rate_limited_ticks), last_latency_ticks=arr(lambda s: s.last_latency_ticks),
                answer_seq=np.array([x[1] for x in answers]), answer_kind=np.array([x[2] for x in answers]),
                answer_flags=np.array([x[3] for x in answers]), answer_u=np.array([x[4] for x in answers]).reshape(-1, 7),
                answer_n=np.array([x[5] for x in answers]), answer_first=np.array([x[6] for x in answers]).reshape(-1, 7),
                answer_last=np.array([x[7] for x in answers]).reshape(-1, 7), answer_ms=np.array([x[8] for x in answers]),
                answer_intent=np.array([x[9] for x in answers]))
            out['server_snapshots'] = len(snaps)
        if self.heavy and snaps:
            out['telemetry'] = self._telemetry(self.first_tick, int(snaps[-1][1].tick))
        return out

    def _telemetry(self, first, last):
        """The server's 1 kHz record of ticks first … last (ControlOp SaveLog), moved here."""
        ident = int(time.time() * 1000) % (1 << 40)
        try:
            self.link.control('save_log', posture=[float(first), float(last), float(ident)] + [0.] * 4)
        except OSError as error:
            return 'not requested: %r' % error
        src = LOGS / ('telemetry_%d.bin' % ident)
        end = time.time() + TELEMETRY_WAIT_S
        while time.time() < end and not Path(str(src) + '.json').exists():
            time.sleep(0.1)
        if not Path(str(src) + '.json').exists():
            return 'none (the server runs without --log, or an older build: hacs real server starts it with one)'
        time.sleep(0.1)
        shutil.move(str(src), self.folder / 'telemetry.bin')
        shutil.move(str(src) + '.json', self.folder / 'telemetry.json')
        head = json.loads((self.folder / 'telemetry.json').read_text())
        return dict(rows=head['rows'], complete=head['complete'], first_tick=first, last_tick=last)


def save_run_context(out, extra_files=()):
    """The code's state (commit, branch, the uncommitted changes as a patch) and the configuration files used, into the
    run folder `out` (once per run; files kept from an earlier start are left as they are)."""
    out = Path(out)
    ctx = out / 'context'
    ctx.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')

    def git(*args, cwd=config.HOME):
        try:
            return subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ''
    info = dict(time=stamp, repository=str(config.HOME), commit=git('rev-parse', 'HEAD').strip(),
                branch=git('rev-parse', '--abbrev-ref', 'HEAD').strip(), status=git('status', '--porcelain').splitlines())
    (ctx / ('code_%s.json' % stamp)).write_text(json.dumps(info, indent=1))
    (ctx / ('code_%s.diff' % stamp)).write_text(git('diff', 'HEAD'))
    here = Path(__file__).resolve().parent
    core = Path(hacs.core.__file__).resolve().parent
    files = [core / 'spec.py', config.SERVER_CONFIG, os.environ.get('HACS_MOTION_CONFIG')] + list(extra_files)
    for f in files:
        if f and Path(f).exists():
            shutil.copy2(f, ctx / ('%s_%s' % (stamp, Path(f).name)))
    # (also inside the diff when changed; teleop.py: the teleop's environment, --arm teleop)
    for f in (core / 'hermes_arm.py', here / 'torque_server.py', here / 'environment.py', here / 'teleop.py', core / 'method.py'):
        if f.exists():
            shutil.copy2(f, ctx / ('%s_%s' % (stamp, f.name)))
