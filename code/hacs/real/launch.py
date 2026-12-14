"""The real FR3's launchers (kind 'host': the standard library and hacs.config only).

    hacs real setup                               the robot PC's environments and the torque server's build
    hacs real fetch-models [name ...]             the real policies' weights (rsync + sha256 check)
    hacs real server [--real | --mock | --check-connection] [server arguments]
    hacs real side [--tracker local | none | <ssh host>] [--arm server | teleop] [bridge arguments]
    hacs real start --mode hacs | alone [--tracker local | none | <ssh host>] [--planner hermes | curobo]
                    [--arm server | teleop] [--method native | hacs]

A session on the robot PC is ``hacs real start``: the torque server (the one running, else started here), the robot
side (``side``: the cameras, the bridge, EdgeTAM here or on the tracking PC), then the page (``hacs real page``,
http://localhost:8800). Ctrl-C ends everything this started; the arm is stopped and held first. With --arm teleop
(the default with --planner curobo) the arm is the franka_teleop package's gamepad_teleop --input policy
(HACS_TELEOP_DIR: a built workspace of it), started by the robot side, instead of the torque server.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from hacs import config
from hacs.core.spec import PLANNERS
from hacs.real.commands.curobo_server import REAL_ADDRESS as CUROBO_ADDRESS
from hacs.real.variants import ARMS, METHODS, variant

SERVER_SOURCES = ('CMakeLists.txt', 'include', 'src')
MODEL_SOURCE_HELP = 'an rsync source (host:/path or a folder) laid out as data/real (the same relative paths)'
EDGETAM = 'hub/models--yonigozlan--EdgeTAM-hf'
TRACKER_DIR = 'hacs_tracker'                   # the tracking PC's folder (under its home) for the tracker's two files
REMOTE_SETTINGS = ('HACS_TRACKER_PYTHON', 'HACS_TRACKER_HF_HOME')   # paths on the tracking PC (``~``: its home there)
BRIDGE_PAGE = 'http://127.0.0.1:8790/api/status'   # (the bridge started here, on its fixed ports)
PORTS = ('t:8800', 't:8790', 't:47930')        # the page, the bridge's page and its socket
ARM_PORTS = {'server': 'u:47011',              # the torque server's state port (the link of a page or hacs real eval)
             'teleop': 'u:47820'}              # the teleop's policy port
ORPHANS = ('*cameras.launch.py*', '*realsense2_camera_node*', '*bridge/bridge.py*', '*hacs real side*',
           '*franka_teleop/gamepad_teleop*')
TELEOP_BINARY = 'install/franka_teleop/lib/franka_teleop/gamepad_teleop'   # (in HACS_TELEOP_DIR)
PAGE_NOISE = re.compile(rb'^(Module |Warp |   )')


class _Stop(Exception):
    """SIGINT / SIGTERM while a launcher waits: its cleanup runs."""


def _raise_stop(*_):
    raise _Stop()


def _stamp() -> str:
    return time.strftime('%Y%m%d_%H%M%S')


def _check(argv, **kwargs) -> None:
    code = subprocess.run([str(a) for a in argv], **kwargs).returncode
    if code:
        raise SystemExit(code)


def _tail(path: Path, n: int = 20) -> None:
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return
    print('\n'.join(lines[-n:]))


def _remote(name: str) -> str | None:
    """A setting that is a path on another host: not expanded here (``~`` is the tracking PC's home there)."""
    return config.raw(name)


# ---- setup ------------------------------------------------------------------------------------------------------------

def setup(argv: list[str]) -> int:
    """One-time setup of the robot PC (Ubuntu 22.04 with ROS 2 Humble, libfranka, the RealSense ROS driver, an NVIDIA
    GPU): the HACS environment .venv-real (requirements/real.txt, and cuRobo for the arm's assets), BAKU's .venv-baku
    (requirements/baku.txt), unless HACS_REAL_PYTHON / HACS_BAKU_PYTHON name other Pythons; the torque server's build;
    a check that everything imports. The policies' weights: hacs real fetch-models."""
    argparse.ArgumentParser(prog='hacs real setup', description=setup.__doc__).parse_args(argv)
    requirements = config.HOME / 'requirements'
    if config.get('HACS_REAL_PYTHON') is None and not config.python('real').exists():
        venv = config.python('real').parents[1]
        print(f'== the HACS environment ({venv}: torch, cuRobo, transformers, diffusers; several GB)')
        _check(['python3.10', '-m', 'venv', venv])
        _check([config.python('real'), '-m', 'pip', 'install', '-q', '-r', requirements / 'real.txt'])
        curobo = config.need('HACS_CUROBO_DIR')       # a cuRobo 0.9.0 checkout
        _check([config.python('real'), '-m', 'pip', 'install', '-q', f'{curobo}[cu12]'])
    if config.get('HACS_BAKU_PYTHON') is None and not config.python('baku').exists():
        venv = config.python('baku').parents[1]
        print(f"== BAKU's environment ({venv}: torch 2.3, hydra 1.1; several GB)")
        _check(['python3.10', '-m', 'venv', venv])
        _check([config.python('baku'), '-m', 'pip', 'install', '-q', '-r', requirements / 'baku.txt'])
    print('== the torque server')
    _build_server()
    print('== check')
    if config.get('HACS_ROBOMIMIC_DIR') is None:
        print('HACS_ROBOMIMIC_DIR is not set (configs/config.env): the diffusion policy needs robomimic (PACS fork)')
    code = config.run('real', ['-c', 'import curobo, robomimic, hacs.real.environment, hacs.real.arm, hacs.real.dp, '
                                     "hacs.real.baku; print('HACS environment: ok')"])
    if code:
        return code
    # (cv2: BAKU's franka/images.py; OpenCV is not in requirements/baku.txt, see its header)
    code = config.run('baku', ['-c', "import torch, hydra, omegaconf, cv2; print('BAKU environment: ok')"])
    if code:
        print("BAKU's environment needs torch, hydra, omegaconf and OpenCV (cv2): OpenCV is not in requirements/baku.txt "
              '(install a version that works with numpy 1.26 there, or use a Python that has it: HACS_BAKU_PYTHON)')
        return code
    print('Done. Weights: hacs real fetch-models; run: hacs real start --mode alone|hacs.')
    return 0


# ---- fetch-models -----------------------------------------------------------------------------------------------------

def fetch_models(argv: list[str]) -> int:
    """The weights of the real FR3's policies (data/real/policies/POLICIES.json, entries real_*: checkpoint, sha256),
    copied from HACS_MODELS_SOURCE into data/real (not shipped) and checked. A BAKU snapshot needs its run's
    .hydra/config.yaml too (shipped in data/real/baku/<run>/.hydra)."""
    p = argparse.ArgumentParser(prog='hacs real fetch-models', description=fetch_models.__doc__)
    p.add_argument('names', nargs='*', help='registry entries (default: every real_* entry)')
    args = p.parse_args(argv)
    source = config.get('HACS_MODELS_SOURCE')
    if source is None:
        raise SystemExit(f'hacs: HACS_MODELS_SOURCE is not set: {MODEL_SOURCE_HELP} (configs/config.env)')
    data = config.DATA / 'real'
    registry = json.loads((data / 'policies' / 'POLICIES.json').read_text())
    for name in args.names or [k for k in registry if k.startswith('real_')]:
        entry = registry[name]
        rel, sha = entry['checkpoint'], entry.get('sha256')
        path = data / rel
        if not path.is_file():
            print(f'fetching {rel}')
            path.parent.mkdir(parents=True, exist_ok=True)
            _check(['rsync', '-a', '--partial', f'{source.rstrip("/")}/{rel}', path])
        if sha:
            _check(['sha256sum', '-c', '--quiet'], input=f'{sha}  {path}\n', text=True)
            print(f'ok   {rel}')
    return 0


# ---- server -----------------------------------------------------------------------------------------------------------

def _server_stale() -> bool:
    binary = config.SERVER_BINARY
    if not os.access(binary, os.X_OK):
        return True
    built = binary.stat().st_mtime
    for name in SERVER_SOURCES:
        root = config.SERVER / name
        for f in ([root] if root.is_file() else root.rglob('*')):
            if f.is_file() and f.stat().st_mtime > built:
                return True
    return False


def _build_server() -> None:
    """cmake (Release, libfranka from ROS Humble; without it a mock-only build) when the binary is missing or older than
    any of its sources. The binary is marked current after a build (a change that does not relink it, e.g. to
    CMakeLists.txt alone, then does not rebuild on every start)."""
    if not _server_stale():
        return
    build = config.SERVER_BINARY.parent
    print(f'Building sm_franka_server in {build} ...', flush=True)
    _check(['cmake', '-S', config.SERVER, '-B', build, '-DCMAKE_BUILD_TYPE=Release'], stdout=subprocess.DEVNULL)
    _check(['cmake', '--build', build, f'-j{os.cpu_count() or 1}'], stdout=subprocess.DEVNULL)
    os.utime(config.SERVER_BINARY)


def server(argv: list[str]) -> int:
    """The 1 kHz torque server for HACS (server/, server/fr3_hacs.yaml), built on first use and after a source change.
    --real starts the torque loop on the robot: a motion command, run only by the operator at the enable / E-stop
    device; the arm holds its pose until HACS (hacs real start, hacs real eval) starts an episode. Ctrl-C: the arm
    is stopped, held, and control ends. Its 1 kHz telemetry: each episode's ticks saved on request to
    <logs>/telemetry_<id>.bin (the environment moves them into the episode's folder), the last 3 minutes at exit to
    <logs>/sm_server_<time>.bin."""
    p = argparse.ArgumentParser(prog='hacs real server', description=server.__doc__, allow_abbrev=False,
                                epilog='Other arguments go to sm_franka_server (e.g. --robot-ip IP, --mock-q q1 ... q7).')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--real', dest='mode', action='store_const', const='--real',
                      help='the robot (FCI at fr3_hacs.yaml robot.ip; the default)')
    mode.add_argument('--mock', dest='mode', action='store_const', const='--mock', help='no robot: a simulated arm')
    mode.add_argument('--check-connection', dest='mode', action='store_const', const='--check-connection',
                      help='read-only: the robot answers, its O_T_EE matches the model')
    args, rest = p.parse_known_args(argv)
    mode = args.mode or '--real'
    _build_server()
    log = None
    if mode != '--check-connection' and '--log' not in rest:
        config.LOGS.mkdir(parents=True, exist_ok=True)
        stamp = _stamp()
        rest += ['--log', str(config.LOGS / f'sm_server_{stamp}.bin')]
        if sys.stdout.isatty():                 # in a terminal: its output kept too (hacs real start keeps it itself)
            log = config.LOGS / f'sm_server_{stamp}.log'
    if mode == '--real':
        print('MOTION: the torque loop starts on the robot. Keep the enable / E-stop device in hand.', flush=True)
    argv_ = [str(config.SERVER_BINARY), '--config', str(config.SERVER_CONFIG), mode, *rest]
    os.chdir(config.SERVER)
    if log is None:
        os.execv(argv_[0], argv_)
    # (as tee -i: Ctrl-C reaches the server, which stops, holds and ends; this copies its output until then)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    child = subprocess.Popen(argv_, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    with open(log, 'ab') as out:
        for line in child.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            out.write(line)
            out.flush()
    return child.wait()


# ---- side -------------------------------------------------------------------------------------------------------------

def side(argv: list[str]) -> int:
    """The robot side for the torque server: the cameras (bridge/cameras.launch.py with the cell's cameras.yaml) and the
    bridge (bridge/bridge.py: local socket 127.0.0.1:47930, obstacle page http://localhost:8790); EdgeTAM in the
    bridge (--tracker local), nowhere (none) or on the tracking PC (an ssh host: bridge/tracker_server.py and
    tracker.py copied there and started with HACS_TRACKER_PYTHON, HACS_TRACKER_HF_HOME). The bridge reads the arm-motion
    settings (HACS_MOTION_CONFIG, set by hacs real start; else the cell's arm_motion.conf) for the home joints, gains,
    speeds and workspace. Ctrl-C ends everything.
    --arm teleop: the arm is the franka_teleop package's gamepad_teleop --input policy instead of the torque server:
    the bridge runs with --teleop (its /teleop/state, its commands to the teleop) with that workspace sourced
    (HACS_TELEOP_DIR), and the teleop itself is started here (its settings: HACS_MOTION_CONFIG, else the workspace's
    config/teleop.conf, for the teleop and the bridge alike); the robot side ends when the teleop ends. The keys HACS
    reads (MOTION_KEYS) must agree between the cell's arm_motion.conf and the teleop's teleop.conf (hacs real start
    warns when they do not)."""
    p = argparse.ArgumentParser(prog='hacs real side', description=side.__doc__, allow_abbrev=False,
                                epilog='Other arguments go to bridge.py.')
    p.add_argument('--tracker', default='local', help="'local', 'none' or the tracking PC's ssh host")
    p.add_argument('--arm', default='server', choices=tuple(ARMS), help="the arm's driver: the torque server (hacs real server) "
                                                                  "or the teleop (gamepad_teleop --input policy)")
    args, rest = p.parse_known_args(argv)
    teleop = Path(config.need('HACS_TELEOP_DIR')) if args.arm == 'teleop' else None
    tracker = args.tracker
    logs = Path(os.environ.get('HACS_LOG_DIR') or config.LOGS)
    logs.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    env = {}
    hf_home = Path(config.environment('bridge')['HF_HOME'])
    if (hf_home / EDGETAM).is_dir():
        env['HF_HUB_OFFLINE'] = '1'
    motion = os.environ.get('HACS_MOTION_CONFIG') or str(config.CELL / 'arm_motion.conf' if teleop is None
                                                          else teleop / 'config' / 'teleop.conf')
    remote = cameras = bridge = teleop_ = None
    previous = {s: signal.signal(s, _raise_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        if tracker not in ('local', 'none'):
            remote = tracker
            _start_tracker(remote)
            out = subprocess.run(['ssh', '-G', remote], capture_output=True, text=True, check=True).stdout
            tracker = next((line.split()[1] for line in out.splitlines() if line.startswith('hostname ')), '')
        setup_ros = config.get('HACS_ROS_SETUP', '/opt/ros/humble/setup.bash')
        with open(logs / f'bridge_cameras_{stamp}.log', 'wb') as log:
            cameras = subprocess.Popen(
                ['bash', '-c', f'source {shlex.quote(setup_ros)} && exec ros2 launch "$@"', 'hacs',
                 str(config.BRIDGE / 'cameras.launch.py'), f'config:={config.CELL / "cameras.yaml"}'],
                env={**config.environment('bridge'), **env}, cwd=config.folder('bridge'), stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        bridge_args = [str(config.BRIDGE / 'bridge.py'), '--tracker', tracker,
                       '--calibration', str(config.CELL / 'camera_calibration.json'),
                       '--table', str(config.CELL / 'table_plane.json'), '--motion-config', motion,
                       *(['--teleop'] if teleop is not None else []), *rest]
        with open(logs / f'bridge_{stamp}.log', 'wb') as log:
            if teleop is None:
                bridge = config.spawn('bridge', bridge_args,
                                      env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            else:                                  # (ROS, then the teleop's workspace: its messages for the bridge)
                bridge = subprocess.Popen(
                    ['bash', '-c', f'source {shlex.quote(setup_ros)} && source '
                                   f'{shlex.quote(str(teleop / "install" / "setup.bash"))} && exec "$@"', 'hacs',
                     str(config.python('bridge')), *bridge_args],
                    env={**config.environment('bridge'), **env}, cwd=config.folder('bridge'), stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
        if teleop is None:
            print(f'Bridge: 127.0.0.1:47930, obstacle page http://localhost:8790 (logs: {logs}/bridge*_{stamp}.log).',
                  flush=True)
            return bridge.wait()
        print(f'Bridge: 127.0.0.1:47930, obstacle page http://localhost:8790 (logs: {logs}/bridge*_{stamp}.log). '
              "Keep the robot's stop button in reach.", flush=True)
        # the teleop in this process's group (Ctrl-C reaches it), listening for the bridge's actions
        teleop_ = subprocess.Popen(
            ['bash', '-c', f'source {shlex.quote(setup_ros)} && source install/setup.bash && exec "$@"', 'hacs',
             TELEOP_BINARY, '--config', motion, '--input', 'policy', '--enable-motion'], cwd=teleop)
        return teleop_.wait()
    except _Stop:
        return 130
    finally:
        for s in previous:                         # (not interrupted halfway: the cameras must be stopped)
            signal.signal(s, signal.SIG_IGN)
        if teleop_ is not None and teleop_.poll() is None:   # (stopped by the same signal; else TERM after 10 s)
            _wait(teleop_, 10.0)
            _signal(teleop_.pid, signal.SIGTERM)
        if bridge is not None:
            _signal(bridge.pid, signal.SIGTERM)
        if cameras is not None:
            # TERM, not INT: started in the background, the camera launch ignores SIGINT; whatever is left after 10 s:
            # KILL
            _signal_group(cameras.pid, signal.SIGTERM)
            _wait(cameras, 10.0)
            _signal_group(cameras.pid, signal.SIGKILL)
        if remote is not None:                     # (the tracking PC's log kept here too)
            subprocess.run(['ssh', remote, f'kill $(cat ~/{TRACKER_DIR}/server.pid) 2> /dev/null; '
                                           f'rm -f ~/{TRACKER_DIR}/server.pid'],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(['scp', '-q', f'{remote}:{TRACKER_DIR}/tracker_server.log',
                            str(logs / f'tracker_server_{stamp}.log')],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _start_tracker(host: str) -> None:
    """EdgeTAM on the tracking PC: the tracker's two files copied to ~/hacs_tracker there and started in the background
    (its last run stopped first); waits until it serves (60 s)."""
    python = _remote('HACS_TRACKER_PYTHON')
    if python is None:
        raise SystemExit('hacs: HACS_TRACKER_PYTHON is not set: the Python on the tracking PC (configs/config.env)')
    hf_home = _remote('HACS_TRACKER_HF_HOME')
    hf = f'HF_HOME={hf_home} ' if hf_home else ''
    _check(['ssh', host, f'mkdir -p ~/{TRACKER_DIR}'])
    _check(['scp', '-q', config.BRIDGE / 'tracker_server.py', config.BRIDGE / 'tracker.py', f'{host}:{TRACKER_DIR}/'])
    _check(['ssh', host, f'cd ~/{TRACKER_DIR} || exit 1; [ -f server.pid ] && kill $(cat server.pid) 2> /dev/null; '
                         f'rm -f tracker_server.log; {hf}HF_HUB_OFFLINE=1 nohup {python} tracker_server.py '
                         f'> tracker_server.log 2>&1 < /dev/null & echo $! > server.pid'],
           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def serving() -> bool:
        return subprocess.run(['ssh', host, f'grep -q serving ~/{TRACKER_DIR}/tracker_server.log']).returncode == 0
    for _ in range(60):
        if serving():
            return
        time.sleep(1)
    if not serving():
        subprocess.run(['ssh', host, f'tail -5 ~/{TRACKER_DIR}/tracker_server.log'])
        raise SystemExit(1)


# ---- processes --------------------------------------------------------------------------------------------------------

def _signal(pid: int, sig) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _signal_group(pgid: int, sig) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _wait(process: subprocess.Popen, seconds: float) -> None:
    end = time.monotonic() + seconds
    while process.poll() is None and time.monotonic() < end:
        time.sleep(0.2)


def _comm(pid: int | str) -> str:
    return subprocess.run(['ps', '-o', 'comm=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()


def _holders(spec: str) -> list[int]:
    proto, port = spec.split(':')
    out = subprocess.run(['ss', '-H', '-l', '-n', '-p', f'-{proto}', f'sport = :{port}'],
                         capture_output=True, text=True).stdout
    return sorted({int(x) for x in re.findall(r'pid=(\d+)', out)})


def _free_ports(specs) -> None:
    """The session's ports freed first: whatever holds one now (typically a page or a robot side left from an earlier
    session) is stopped: TERM, KILL after 5 s. Never the torque server (it holds only its command port, not freed here)
    nor this process."""
    for spec in specs:
        for pid in _holders(spec):
            if pid == os.getpid() or fnmatch.fnmatch(_comm(pid), 'sm_franka_serve*'):
                continue
            args = subprocess.run(['ps', '-o', 'pid=,args=', '-p', str(pid)], capture_output=True, text=True).stdout
            print(f'port {spec.split(":")[1]} ({spec.split(":")[0]}) held by: {args.strip()[:150]}; stopping it')
            _signal(pid, signal.SIGTERM)
    for _ in range(25):
        if not any(_holders(spec) for spec in specs):
            return
        time.sleep(0.2)
    for spec in specs:
        for pid in _holders(spec):
            if fnmatch.fnmatch(_comm(pid), 'sm_franka_serve*'):
                continue
            print(f'port {spec.split(":")[1]} still held by {pid} after 5 s: killing it')
            _signal(pid, signal.SIGKILL)
    time.sleep(0.5)


def _kill_orphans() -> None:
    """Orphans of earlier sessions: a robot side whose launcher was gone left its camera launch running, and every new
    session's cameras then reset the USB cameras under it (both kept disconnecting). Every camera launch, RealSense
    node, bridge or robot side whose parent is gone (reparented to init / systemd) is stopped with its process group:
    TERM, KILL after 5 s. A live session's (its launcher still running) is left alone."""
    for _ in range(3):                             # (a launch's nodes may be orphans of their own once it is gone)
        groups = []
        for line in subprocess.run(['ps', '-eo', 'pid=,ppid=,args='], capture_output=True, text=True).stdout.splitlines():
            fields = line.split(None, 2)
            if len(fields) < 3 or not any(fnmatch.fnmatch(fields[2], pattern) for pattern in ORPHANS):
                continue
            pid, ppid, args = fields
            if ppid != '1' and _comm(ppid) != 'systemd':
                continue
            pg = subprocess.run(['ps', '-o', 'pgid=', '-p', pid], capture_output=True, text=True).stdout.strip()
            if not pg:
                continue
            print(f'orphan of an earlier session: {pid} {args[:110]}; stopping it (process group {pg})')
            groups.append(int(pg))
        if not groups:
            return
        for pg in groups:
            _signal_group(pg, signal.SIGTERM)
        for _ in range(25):
            if not any(subprocess.run(['pgrep', '-g', str(pg)], capture_output=True).returncode == 0 for pg in groups):
                break
            time.sleep(0.2)
        for pg in groups:
            _signal_group(pg, signal.SIGKILL)
        time.sleep(0.5)


def _ping(quiet: bool = True) -> tuple[bool, str]:
    """The torque server's state answers a ping (hacs real ping)."""
    argv, env, cwd = config.command('real', ['-m', 'hacs', 'real', 'ping'])
    out = subprocess.run(argv, env=env, cwd=cwd, capture_output=quiet, text=True)
    lines = ((out.stdout or '') + (out.stderr or '')).strip().splitlines()
    return out.returncode == 0, lines[-1] if lines else ''


def _bridge_up() -> bool:
    """The bridge's page answers (it serves with the socket)."""
    try:
        urllib.request.urlopen(BRIDGE_PAGE, timeout=1).close()
    except urllib.error.HTTPError:
        return True
    except (OSError, ValueError):
        return False
    return True


def _motion_config(path: Path, source: Path) -> None:
    """The arm-motion settings `source` (the cell's arm_motion.conf; --arm teleop: the teleop's config/teleop.conf)
    with the workspace's -y wall (the robot's right) moved out to HACS_WORKSPACE_Y_MIN (default -1.0): detours went
    there and the demonstrations' box stopped them. Line for line as
    awk -F'[=,]' '/^workspace_y_m *=/ {print "workspace_y_m = " y "," $3; next} {print}'."""
    y = config.get('HACS_WORKSPACE_Y_MIN', '-1.0')
    out = []
    for line in source.read_text().splitlines():
        if re.match(r'workspace_y_m *=', line):
            fields = re.split('[=,]', line)
            line = 'workspace_y_m = ' + y + ',' + (fields[2] if len(fields) > 2 else '')
        out.append(line + '\n')
    path.write_text(''.join(out))


# The arm-motion keys HACS reads (bridge/bridge.py info and home: the motion model's gains, speed caps and workspace,
# the home joints, the teleop's policy port and timeout). The torque server's path reads them from the cell's
# arm_motion.conf, the teleop's from its own config/teleop.conf: the two files must agree on them, or HACS's forecasts
# and home pose differ between --arm server and --arm teleop.
MOTION_KEYS = ('quest_position_gain', 'quest_rotation_gain', 'max_linear_speed_m_s', 'max_angular_speed_rad_s',
               'workspace_x_m', 'workspace_y_m', 'workspace_z_m', 'home_joints', 'policy_port', 'policy_timeout_ms')


def _motion_differences(a: Path, b: Path) -> list[str]:
    """The MOTION_KEYS whose values differ between two arm-motion files (key = value lines, as bridge.py reads them;
    numbers compared as numbers)."""
    def read(path):
        out = {}
        for line in path.read_text().splitlines():
            line = line.split('#', 1)[0].strip()
            if '=' in line:
                key, value = (s.strip() for s in line.split('=', 1))
                try:
                    out[key] = [float(v) for v in value.replace(',', ' ').split()]
                except ValueError:
                    out[key] = value
        return out
    ra, rb = read(a), read(b)
    return [k for k in MOTION_KEYS if ra.get(k) != rb.get(k)]


def _curobo_up() -> bool:
    """cuRobo kept running (hacs real curobo-server) answers."""
    from multiprocessing.connection import Client
    try:
        Client(CUROBO_ADDRESS, family='AF_UNIX', authkey=config.CUROBO_AUTHKEY).close()
    except Exception:                              # (none there, or not answering)
        return False
    return True


# ---- start ------------------------------------------------------------------------------------------------------------

def start(argv: list[str]) -> int:
    """A session on the real FR3, everything from the robot PC: the torque server (the one running if it answers a
    ping; else started here with HACS_SERVER_MODE, default --real, and stopped at the end), the robot side (hacs real
    side: cameras and the bridge; EdgeTAM here or on the tracking PC, stopped at the end), then the deployment page
    (hacs real page, http://localhost:8800). Ctrl-C ends everything. The policy's steps go to the server as joint
    paths, the detours to HERMES's controller. With --arm teleop (the default with --planner curobo) no torque
    server: the robot side also starts the teleop (gamepad_teleop --input policy, HACS_TELEOP_DIR), which plays the
    policy's actions and the detours' timed joint paths. cuRobo kept running (hacs real curobo-server) is used when it
    answers (the page is told its address); else the page builds its own (only with --planner curobo).
      --mode hacs                    HACS (or the policy alone) with obstacles: EdgeTAM on the tracking PC
                                     (HACS_TRACKER_HOST) or here, HERMES here
      --mode hacs --tracker local    ... with EdgeTAM on this PC
      --mode hacs --planner curobo   ... the detours planned by cuRobo, played by the teleop (--arm teleop)
      --mode alone                   the policy alone, no obstacles: no tracking, no planner"""
    p = argparse.ArgumentParser(prog='hacs real start', description=start.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', default='hacs', choices=['hacs', 'alone'])
    p.add_argument('--tracker', default='', help="'local', 'none' or the tracking PC's ssh host")
    p.add_argument('--planner', default='hermes', choices=PLANNERS, help="HACS's detour planner (default hermes)")
    p.add_argument('--arm', default=None, choices=tuple(ARMS), help="the arm's driver: the torque server or the teleop "
                                                              "(default: teleop with --planner curobo, else server)")
    p.add_argument('--method', default=None, choices=METHODS, help='the method chosen first on the page')
    args = p.parse_args(argv)
    try:
        arm, _ = variant(args.planner, args.arm)
    except ValueError as error:
        p.error(str(error))
    if args.mode == 'alone' and args.method == 'hacs':
        p.error('--mode alone runs the policy alone (--method native)')
    teleop = Path(config.need('HACS_TELEOP_DIR')) if arm == 'teleop' else None
    if args.mode == 'hacs':
        tracker = args.tracker or config.get('HACS_TRACKER_HOST', 'local')
    else:
        if args.tracker not in ('', 'none'):
            print('--mode alone runs without tracking')
            return 2
        tracker = 'none'
    _kill_orphans()
    _free_ports((*PORTS, ARM_PORTS[arm]))
    logs = config.LOGS
    logs.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    os.environ['HACS_LOG_DIR'] = str(logs)         # every log of the session here (BAKU's server, the robot side's parts)
    server_ = side_ = page = None
    previous = {s: signal.signal(s, _raise_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        if teleop is None:                         # (--arm teleop: no torque server; the robot side starts the teleop)
            # the torque server: the one running (hacs real server in another terminal) if its state answers a ping;
            # else started here (the robot's torque loop, a motion command: whoever runs this is at the enable / E-stop
            # device), in its own session, its log in the logs folder, stopped at the end (the arm stopped and held
            # first)
            ok, line = _ping()
            if ok:
                print(f'Torque server: the one running ({line})')
            else:
                mode = config.get('HACS_SERVER_MODE', '--real')
                _build_server()                    # (here, not in hacs real server: the wait below is for its start only)
                log = logs / f'sm_server_{stamp}.log'
                print(f'Starting the torque server (hacs real server {mode}; log {log}).')
                print('MOTION: the robot\'s torque loop starts. Keep the enable / E-stop device in hand.', flush=True)
                cmd, env, cwd = config.command('host', ['-m', 'hacs', 'real', 'server', mode])
                with open(log, 'wb') as out:
                    server_ = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                               stdin=subprocess.DEVNULL, start_new_session=True)
                for _ in range(120):
                    if _ping()[0]:
                        break
                    if server_.poll() is not None:
                        print('the torque server stopped:')
                        _tail(log)
                        return 1
                    time.sleep(0.5)
                ok, line = _ping(quiet=False)
                if not ok:
                    print('no answer from the torque server:')
                    _tail(log)
                    return 1
        # cuRobo kept running (hacs real curobo-server): used when it answers, else the page builds its own (only with
        # --planner curobo; HERMES, the default, is built in the page)
        if args.planner == 'curobo' and _curobo_up():
            os.environ['HACS_CUROBO_ADDRESS'] = CUROBO_ADDRESS
            print('cuRobo: the one running (hacs real curobo-server)')
        # the arm-motion settings for HACS (the bridge's info: the motion model's workspace clip; the run context;
        # --arm teleop: the teleop's own settings too, its setup otherwise unchanged)
        if teleop is None:
            motion = logs / f'arm_motion_hacs_{stamp}.conf'
            _motion_config(motion, config.CELL / 'arm_motion.conf')
        else:
            motion = logs / f'teleop_hacs_{stamp}.conf'
            _motion_config(motion, teleop / 'config' / 'teleop.conf')
            try:                                   # (a warning only: the teleop's own file is used, as it always was)
                differ = _motion_differences(teleop / 'config' / 'teleop.conf', config.CELL / 'arm_motion.conf')
            except OSError as error:
                differ = [f'not compared: {error}']
            if differ:
                print(f"WARNING: the teleop's config/teleop.conf and {config.CELL / 'arm_motion.conf'} (the torque "
                      f"server's) differ in {', '.join(differ)}: HACS's motion model and home pose differ between the "
                      'two arms', flush=True)
        os.environ['HACS_MOTION_CONFIG'] = str(motion)
        # the robot side in its own session: its own cleanup stops the cameras, the bridge and the remote tracker
        log = logs / f'robot_side_{stamp}.log'
        cmd, env, cwd = config.command('host', ['-m', 'hacs', 'real', 'side', '--tracker', tracker, '--arm', arm])
        env.update({k: v for k in REMOTE_SETTINGS if (v := config.raw(k))})   # (as written: paths on the tracking PC)
        with open(log, 'wb') as out:
            side_ = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        print(f'Starting the robot side (log: {log}) ...', flush=True)
        for _ in range(120):
            if _bridge_up():
                break
            if side_.poll() is not None:
                print('the robot side stopped:')
                _tail(log)
                return 1
            time.sleep(1)
        if not _bridge_up():
            print('no bridge after 120 s:')
            _tail(log)
            return 1
        print('Robot side up. Page: http://localhost:8800 (Ctrl-C here ends everything). Keep the robot\'s stop button '
              'in reach.')
        web = logs / f'web_{stamp}.log'
        print(f'Page log: {web}', flush=True)
        signal.signal(signal.SIGINT, lambda *_: None)   # (from here Ctrl-C ends the page, then everything is cleaned up)
        page = config.spawn('real', ['-m', 'hacs', 'real', 'page', '--mode', args.mode, '--tracker-host', tracker,
                                     '--planner', args.planner, '--arm', arm,
                                     *(['--method', args.method] if args.method else [])],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        with open(web, 'ab') as out:
            for line in page.stdout:
                if PAGE_NOISE.match(line):
                    continue
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
                out.write(line)
                out.flush()
        return page.wait()
    except _Stop:
        return 130
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # (not interrupted halfway)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if page is not None and page.poll() is None:
            page.terminate()
        if side_ is not None:                      # TERM: it stops its bridge and cameras itself; after 25 s: KILL
            _signal_group(side_.pid, signal.SIGTERM)
            _wait(side_, 25.0)
            _signal_group(side_.pid, signal.SIGKILL)
        if server_ is not None:                    # (started here: SIGINT = stop, hold, control ends, its telemetry
            _signal(server_.pid, signal.SIGINT)    # saved)
            _wait(server_, 10.0)
            _signal(server_.pid, signal.SIGTERM)
        _kill_orphans()                            # (the robot side's cameras or bridge, if anything was left)
        for s, handler in previous.items():
            signal.signal(s, handler)
