"""Build and load the C++ kernels (``fastfix``, ``fastkin``, ``fastobb``, ``fastbox``): ``g++`` on first use, the
shared object cached under the temp directory by the source's hash and flags, loaded with ``ctypes``. No
floating-point relaxations: no ``-ffast-math`` (reordering) and no contraction into fused multiply-adds
(``-ffp-contract=off``), so every operation rounds as in the PyTorch reference the verdicts are checked against.

``HERMES_NATIVE=0`` turns every native path off (the PyTorch reference runs); ``HERMES_THREADS`` caps the OpenMP
threads of the offline kernels (default ``min(8, cores)``: the simulator shares the CPU), ``HERMES_TICK_THREADS`` those
of the obstacle tick (default 4, measured in the D13 note §4.6).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

_libs: dict[str, ctypes.CDLL] = {}
FLAGS = ("-O3", "-march=native", "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC")
"""IEEE rounding per operation (no ``-ffast-math``, no fused multiply-adds): results match the PyTorch reference."""


def enabled() -> bool:
    return os.environ.get("HERMES_NATIVE", "1") != "0"


def threads() -> int:
    return int(os.environ.get("HERMES_THREADS", min(8, os.cpu_count() or 1)))


def tick_threads() -> int:
    return int(os.environ.get("HERMES_TICK_THREADS", min(4, os.cpu_count() or 1)))


_PACKAGED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kernels")
"""Kernels compiled into the licensed package at build time (``docs/plans/2026-10-27-package.md``); absent in a
source tree."""


def build(name: str, src: str) -> ctypes.CDLL:
    """The library compiled from ``src`` (compiled once per source hash and user); in the compiled package, the
    library built from the same source at build time (its source is not shipped)."""
    so = os.path.join(_PACKAGED, f"{name}.so")
    if os.path.exists(so):
        if name not in _libs:
            import hermes_license  # noqa: PLC0415  (the package's license check, C++)

            hermes_license.check()
            _libs[name] = ctypes.CDLL(so)
        return _libs[name]
    h = hashlib.sha1((src + "|" + " ".join(FLAGS)).encode()).hexdigest()[:12]
    if h not in _libs:
        d = os.path.join(tempfile.gettempdir(), f"synth_native_{os.getuid()}")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, f"{name}_{h}.so")
        if not os.path.exists(so):
            cpp = os.path.join(d, f"{name}_{h}.cpp")
            with open(cpp, "w") as f:
                f.write(src)
            tmp = f"{so}.{os.getpid()}.tmp"
            subprocess.run(["g++", *FLAGS, cpp, "-o", tmp], check=True)
            os.replace(tmp, so)
        _libs[h] = ctypes.CDLL(so)
    return _libs[h]


def ptr(a: np.ndarray) -> ctypes.c_void_p:
    return a.ctypes.data_as(ctypes.c_void_p)
