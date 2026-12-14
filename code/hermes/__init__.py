"""HERMES: Real-Time Compositional Symbolic Control for Dynamic Robotic Environments (formerly RISE).

A reach-avoid synthesis for systems that are products of per-axis double integrators with bounded disturbances
(``hermes.axis``, ``hermes.generator``): lazily built boxes, contract-checked ports, a ranked reach-avoid game, the
maximally permissive admissible input set at every measured state (``hermes.runtime``), incremental updates and an
independent certificate; and a general growth-bound grid backend for any sampled system (``hermes.grid``,
``hermes.grid_warp``, ``hermes.grid_light``) that reads pFaces gb_fp configuration files (``hermes.pfaces``).
"""

__version__ = "0.2.0"
"""0.2.0: the general grid backend (``grid``, ``grid_warp``, ``grid_light``), formal tubes and exact checks
(``formal``), the box world (``world``), the pFaces file readers (``pfaces``) and the command-line tools (``cli``).
0.1.0: the synthesizer v1.0.1 of Safe-Maxxing (commit 39f49a8, 2026-10-26) moved here unchanged except for the
package layout (``hermes.robots.franka``, ``hermes.runtime``, ``hermes.legacy``) and the ``HERMES_*`` environment
variables."""


def provenance() -> dict:
    """What produced a result: the engine version, the git commit (and whether the tree had local changes), the
    native / reference switch and thread counts, the compiler — written into every run's summary."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    from . import native  # noqa: PLC0415

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    try:
        cxx = subprocess.run(["g++", "--version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        cxx = None
    dirty = git("status", "--porcelain", "--", "hermes", "examples")  # tracked changes and new files
    return {"hermes": __version__, "commit": git("rev-parse", "HEAD") or None, "dirty": bool(dirty),
            "native": native.enabled(), "threads": native.threads(), "tick_threads": native.tick_threads(),
            "cxx": cxx, "cxx_flags": " ".join(native.FLAGS)}  # fmt: skip
