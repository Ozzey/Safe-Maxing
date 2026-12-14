"""The one entry point: ``hacs sim <command> ...`` and ``hacs real <command> ...`` (``hacs <area> --help`` lists them).

Each command runs in the interpreter it needs (``hacs.config.KINDS``): this process re-executes itself there when it is
not already in it.
"""
from __future__ import annotations

import sys

AREAS = {'sim': 'hacs.sim.cli', 'real': 'hacs.real.cli'}
USAGE = """usage: hacs <area> <command> [arguments]

  hacs sim  ...   the simulation benchmarks (CALVIN, Isaac Lab)
  hacs real ...   the real FR3 (torque server, cameras and bridge, episodes)

The variants, the same option names in both areas: --method native | hacs (the policy alone, or with HACS; hacs sim
also pacs), and for hacs --planner curobo | hermes (the detours' path planner). The defaults follow the recorded runs
and differ by area:
  hacs sim   --planner curobo; --method: no default in eval (given with --policy, or --run), all three in reproduce
  hacs real  --planner hermes; --method hacs in eval (page and start: the method chosen first on the page). --planner
             also picks the arm's default command path, for either method: hermes -> --arm server (the torque server),
             curobo -> --arm teleop (the teleoperation; the torque server runs HERMES's controller only). The page and
             start also take --mode hacs | alone (alone: the policy alone without obstacles, i.e. --method native with
             no tracking and no planner)
hacs sim eval --planner sets only the planner; the other settings of a reported variant are hacs sim reproduce's.

Relative paths: hacs sim commands take them from the code folder (the simulation runs there); hacs real commands take
file and folder arguments (demonstrations, episodes, configurations) from the folder hacs was started in, and policy
paths ('baku:data/real/...') from the code folder.

hacs <area> --help lists the area's commands. Machine settings: configs/config.env (from configs/config.env.example)."""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(USAGE)
        return 0
    area, rest = argv[0], argv[1:]
    if area not in AREAS:
        print(f"hacs: unknown area {area!r}\n\n{USAGE}", file=sys.stderr)
        return 2
    from importlib import import_module

    from hacs.config import dispatch
    return dispatch(area, import_module(AREAS[area]).COMMANDS, rest)


if __name__ == '__main__':
    raise SystemExit(main())
