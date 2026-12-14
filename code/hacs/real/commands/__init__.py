"""The command modules of ``hacs real`` (``hacs.real.cli.COMMANDS``), each with ``main(argv)``; the session launchers
(setup, fetch-models, server, side, start) are functions of ``hacs.real.launch``, which share its process helpers, and
the checks are ``hacs.real.checks``. Standard library only."""
import os
from pathlib import Path


def user_path(value) -> Path:
    """A path argument as typed: a relative one is taken from the folder ``hacs`` was started in (HACS_CWD, set by
    hacs.config.dispatch; a command itself runs in the code folder)."""
    p = Path(os.path.expanduser(str(value)))
    return p if p.is_absolute() else Path(os.environ.get('HACS_CWD') or os.getcwd()) / p
