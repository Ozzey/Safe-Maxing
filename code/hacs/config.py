"""Machine settings and interpreters of the ``hacs`` command (standard library only: it runs before any environment).

Settings come from ``configs/config.env`` (``KEY=VALUE`` lines; ``HACS_CONFIG`` names another file), and a variable set
in the environment wins over the file. Every command runs in one of the interpreters of ``KINDS``:

- ``host``: the Python that runs ``hacs`` (orchestration: builds, launchers, loops over other commands);
- ``sim``: the simulation venv with CALVIN's environment package (evaluations, scenes, datasets, checks);
- ``train``: the same venv with the PACS robomimic fork (diffusion-policy training);
- ``isaac``: Isaac Lab's Python, run from its checkout (the simulator process of the Isaac Lab benchmark);
- ``real``: the robot PC's HACS venv (episodes, the page, the torque-server link);
- ``baku``: BAKU's own venv (its policy server, its training);
- ``bridge``: the bridge's Python with ROS 2 sourced (cameras, obstacle, tracker client).

``dispatch`` runs a command in its interpreter, re-executing ``python -m hacs <area> <command> ...`` there when needed;
``command`` gives the argv, environment and folder for a child process of a given kind.
"""
from __future__ import annotations

import os
import shlex
import socket
import subprocess
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
"""The code folder: ``hacs/``, ``hermes/``, ``server/``, ``bridge/``, ``configs/``, ``data/``."""
CONFIG_FILE = Path(os.environ.get('HACS_CONFIG') or HOME / 'configs' / 'config.env')


def _parse(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip().removeprefix('export ').strip()
        try:
            words = shlex.split(value, comments=True)
        except ValueError:
            words = [value]
        out[key] = ' '.join(words)
    return out


_FILE = _parse(CONFIG_FILE)


def get(name: str, default: str | None = None) -> str | None:
    """A setting: the environment, else config.env, else ``default`` (``~`` and ``$VAR`` expanded); empty = unset."""
    value = os.environ.get(name)
    if value is None:
        value = _FILE.get(name)
    if value is None or value == '':
        return default
    return os.path.expanduser(os.path.expandvars(value))


def raw(name: str) -> str | None:
    """A setting as written, without ``~`` and ``$VAR`` expansion (e.g. a path on another host); empty = unset."""
    value = os.environ.get(name)
    if value is None:
        value = _FILE.get(name)
    return value or None


def path(name: str, default: str | Path | None = None) -> Path | None:
    value = get(name, None if default is None else str(default))
    return None if value is None else Path(value)


def need(name: str) -> str:
    value = get(name)
    if value is None:
        raise SystemExit(f'hacs: {name} is not set (configs/config.env, from configs/config.env.example)')
    return value


DATA = HOME / 'data'
RESULTS = (HOME / path('HACS_RESULTS', HOME / 'results')).resolve()
LOGS = RESULTS / 'real' / 'logs'
SERVER = HOME / 'server'
SERVER_CONFIG = path('HACS_SERVER_CONFIG', SERVER / 'fr3_hacs.yaml')
"""The torque server's settings; HACS_SERVER_CONFIG names another copy (e.g. on test ports)."""
SERVER_BINARY = path('HACS_SERVER_BUILD', SERVER / 'build') / 'sm_franka_server'
BRIDGE = HOME / 'bridge'
CELL = path('HACS_CELL_CONFIG', HOME / 'configs' / 'cell')
"""The robot cell's own settings: camera calibration, table plane, arm motion settings, camera launch settings."""
CUROBO_AUTHKEY = b'hacs-curobo'


# ---- interpreters ----------------------------------------------------------------------------------------------------

def _paths(*parts) -> str:
    return os.pathsep.join(str(p) for p in parts if p)


def _sim_env() -> dict[str, str]:
    calvin = path('HACS_CALVIN_DIR')
    env = {'PYTHONPATH': _paths(HOME, calvin and calvin / 'calvin_env', get('HACS_CALVIN_DEPS'), get('HACS_ROBOMIMIC_DIR')),
           'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl', 'OMP_NUM_THREADS': '1'}
    venv = path('HACS_SIM_VENV')
    if venv is not None:                                    # (as `source <venv>/bin/activate`)
        env['VIRTUAL_ENV'] = str(venv)
        env['PATH'] = _paths(venv / 'bin', os.environ.get('PATH', ''))
    return env


def _train_env() -> dict[str, str]:
    return {'PYTHONPATH': _paths(HOME, get('HACS_RL_DEPS'), get('HACS_ROBOMIMIC_DIR'), get('HACS_DP_DEPS'),
                                 get('HACS_TRAIN_EXTRA_PYTHONPATH')),
            'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl',
            '__EGL_VENDOR_LIBRARY_FILENAMES': '/usr/share/glvnd/egl_vendor.d/10_nvidia.json'}


def _real_env() -> dict[str, str]:
    return {'PYTHONPATH': _paths(HOME, get('HACS_ROBOMIMIC_DIR')),
            'HACS_BAKU_PYTHON': str(python('baku')),
            'HF_HOME': str(path('HACS_HF_HOME', DATA / 'real' / 'models' / 'hf')),
            'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
            'TORCHINDUCTOR_COMPILE_THREADS': '1'}


def _baku_env() -> dict[str, str]:
    return {'PYTHONPATH': _paths(HOME, HOME / 'vendor' / 'BAKU' / 'baku'),
            'HF_HOME': str(path('HACS_HF_HOME', DATA / 'real' / 'models' / 'hf')),
            'PYTHONNOUSERSITE': ''}       # (BAKU's own Python: the user's site directory as before; empty = unset)


def _bridge_env() -> dict[str, str]:
    return {'PYTHONPATH': _paths(BRIDGE), 'HF_HOME': str(path('HACS_HF_HOME', DATA / 'real' / 'models' / 'hf'))}


@dataclass(frozen=True)
class Kind:
    python: str                   # setting that names the interpreter ('' = the running one)
    default: str | None           # its default (relative to HOME)
    env: object = None            # () -> dict of variables for this kind
    cwd: str | None = None        # setting naming the folder to run in (default HOME)
    slurm: bool = False           # HACS_REQUIRE_SLURM applies
    ros: bool = False             # ROS 2 sourced first (HACS_ROS_SETUP)
    unset: tuple[str, ...] = ()


KINDS: dict[str, Kind] = {
    'host': Kind('', None),
    'sim': Kind('HACS_SIM_PYTHON', None, _sim_env, slurm=True, unset=('LD_LIBRARY_PATH', 'DISPLAY')),
    'train': Kind('HACS_SIM_PYTHON', None, _train_env, slurm=True, unset=('LD_LIBRARY_PATH', 'DISPLAY')),
    'isaac': Kind('HACS_ISAAC_PYTHON', None, lambda: {'OMNI_KIT_ACCEPT_EULA': 'YES', 'PYTHONPATH': str(HOME)},
                  cwd='HACS_ISAACLAB_DIR', slurm=True,
                  unset=('DISPLAY', 'VIRTUAL_ENV', 'MUJOCO_GL', 'PYOPENGL_PLATFORM', 'OMP_NUM_THREADS')),
    'real': Kind('HACS_REAL_PYTHON', '.venv-real/bin/python', _real_env),
    'baku': Kind('HACS_BAKU_PYTHON', '.venv-baku/bin/python', _baku_env),
    'bridge': Kind('HACS_BRIDGE_PYTHON', None, _bridge_env, ros=True),
}


def python(kind: str) -> Path:
    k = KINDS[kind]
    if not k.python:
        return Path(sys.executable)
    if kind == 'bridge' and get('HACS_BRIDGE_PYTHON') is None:
        return python('real')
    if kind == 'sim' or kind == 'train':
        venv = path('HACS_SIM_VENV')
        if get('HACS_SIM_PYTHON') is None and venv is not None:
            return venv / 'bin' / 'python'
    value = get(k.python, k.default and str(HOME / k.default))
    if value is None:
        raise SystemExit(f'hacs: {k.python} is not set (configs/config.env)')
    return Path(value)


RUNTIME = ('HACS_CUROBO_ADDRESS', 'HACS_LOG_DIR', 'HACS_MOTION_CONFIG')


def environment(kind: str) -> dict[str, str]:
    """The full environment of a process of this kind."""
    k = KINDS[kind]
    env = {key: value for key, value in os.environ.items() if key not in k.unset}
    for key, value in _FILE.items():                        # (config.env reaches every child, e.g. HACS_* switches;
        if value != '' and key not in RUNTIME:              # an empty value is unset, as in get())
            env.setdefault(key, os.path.expanduser(os.path.expandvars(value)))
    env.pop('HACS_CWD', None)                               # (set by dispatch only, for the command it starts)
    env.update(HACS_HOME=str(HOME), HACS_HERMES_PATH=str(path('HACS_HERMES_PATH', HOME)), HACS_KIND=kind,
               PYTHONNOUSERSITE='1')
    if k.env is not None:
        env.update(k.env())
    return env


def folder(kind: str) -> Path:
    k = KINDS[kind]
    return Path(need(k.cwd)) if k.cwd else HOME


def _check_slurm() -> None:
    if get('HACS_REQUIRE_SLURM', '0') != '1':
        return
    job, nodes = os.environ.get('SLURM_JOB_ID'), os.environ.get('SLURM_JOB_NODELIST')
    if job and nodes:
        names = subprocess.run(['scontrol', 'show', 'hostnames', nodes], capture_output=True, text=True).stdout.split()
        if socket.gethostname().split('.')[0] in names:
            return
    raise SystemExit('hacs: run inside a compute allocation (HACS_REQUIRE_SLURM=1)')


def _open_files(env: dict[str, str], argv: list[str]) -> list[str]:
    """Isaac Sim's renderer needs about 2450 open files: raise the soft limit, or (a Slurm step whose hard limit is lower)
    run as one more step of the same allocation, which gets the node's limit."""
    import resource
    want = 8192
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    job = os.environ.get('SLURM_JOB_ID')
    if hard != resource.RLIM_INFINITY and hard < want and job and not os.environ.get('HACS_ISAAC_STEP'):
        cpus = os.environ.get('SLURM_JOB_CPUS_PER_NODE', '1').split('(')[0]
        env['HACS_ISAAC_STEP'] = '1'
        return ['srun', f'--jobid={job}', '--overlap', '--propagate=NOFILE', '-n1', f'-c{cpus}', '--cpu-bind=none',
                *argv]
    if soft != resource.RLIM_INFINITY and soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(want, hard) if hard != resource.RLIM_INFINITY else want, hard))
    return argv


def command(kind: str, args: list[str]) -> tuple[list[str], dict[str, str], Path]:
    """argv, environment and folder of a child process: ``args`` after the interpreter (e.g. ``['-m', 'hacs.x', ...]``)."""
    k = KINDS[kind]
    if k.slurm:
        _check_slurm()
    env = environment(kind)
    argv = [str(python(kind)), *args]
    if kind == 'isaac':
        argv = _open_files(env, argv)
    if k.ros:
        setup = get('HACS_ROS_SETUP', '/opt/ros/humble/setup.bash')
        argv = ['bash', '-c', f'source {shlex.quote(setup)} && exec "$@"', 'hacs', *argv]
    return argv, env, folder(kind)


def spawn(kind: str, args: list[str], **kwargs) -> subprocess.Popen:
    argv, env, cwd = command(kind, args)
    return subprocess.Popen(argv, env={**env, **kwargs.pop('env', {})}, cwd=kwargs.pop('cwd', cwd), **kwargs)


def run(kind: str, args: list[str], **kwargs) -> int:
    argv, env, cwd = command(kind, args)
    return subprocess.run(argv, env={**env, **kwargs.pop('env', {})}, cwd=kwargs.pop('cwd', cwd), **kwargs).returncode


# ---- commands --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Command:
    kind: str          # the interpreter (KINDS)
    target: str        # 'module:function', function(argv: list[str]) -> int | None
    help: str


def dispatch(area: str, commands: dict[str, Command], argv: list[str]) -> int:
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(f'usage: hacs {area} <command> [arguments]   (hacs {area} <command> --help)\n')
        width = max(len(name) for name in commands)
        for name, cmd in commands.items():
            if not name.startswith('_'):
                print(f'  {name:{width}}  {cmd.help}')
        return 0
    name, args = argv[0], argv[1:]
    if name not in commands:
        print(f'hacs {area}: unknown command {name!r} (hacs {area} --help)', file=sys.stderr)
        return 2
    cmd = commands[name]
    if cmd.kind != 'host' and os.environ.get('HACS_KIND') != cmd.kind:
        argv_, env, cwd = command(cmd.kind, ['-m', 'hacs', area, name, *args])
        if os.sep in argv_[0] and not os.access(argv_[0], os.X_OK):
            raise SystemExit(f'hacs: no {cmd.kind!r} interpreter at {argv_[0]} (configs/config.env: {KINDS[cmd.kind].python})')
        env['HACS_CWD'] = os.getcwd()                       # (where hacs was started: relative path arguments)
        os.chdir(cwd)
        os.execvpe(argv_[0], argv_, env)
    module, function = cmd.target.split(':')
    code = getattr(import_module(module), function)(args)
    return int(code or 0)


def subcommand(prog, subs, argv, about=''):
    """Runs one of `subs` (name -> 'module') by the first word of argv: its main(the rest)."""
    argv = list(argv or [])
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(f"usage: {prog} {{{'|'.join(subs)}}} [arguments]   ({prog} <name> --help){about}")
        return 0
    if argv[0] not in subs:
        print(f"{prog}: unknown {argv[0]!r}; one of {', '.join(subs)}")
        return 2
    return import_module(subs[argv[0]]).main(argv[1:])
