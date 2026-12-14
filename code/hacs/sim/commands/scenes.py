"""The scene sets' builders: hacs sim scenes calvin-static | isaac-static | moving (each with its own --help)."""
from hacs.config import subcommand

SUBS = {'calvin-static': 'hacs.sim.builders.calvin_static',      # CALVIN's static-obstacle scenes (search, grow, select)
        'isaac-static': 'hacs.sim.builders.isaac_static',        # Isaac Lab's scene sets from the chosen scenes
        'moving': 'hacs.sim.builders.moving'}                    # the moving-ball sets from the static ones


def main(argv=None):
    return subcommand('hacs sim scenes', SUBS, argv)
