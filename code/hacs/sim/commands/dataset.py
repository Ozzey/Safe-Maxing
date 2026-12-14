"""The diffusion policies' training data: hacs sim dataset calvin | isaac (each with its own --help); then hacs sim train-dp."""
from hacs.config import subcommand

SUBS = {'calvin': 'hacs.sim.builders.calvin_dataset',            # CALVIN's play data at 10 Hz -> data/sim/dp/calvin_*.hdf5
        'isaac': 'hacs.sim.builders.isaac_dataset'}              # our Isaac Lab demonstrations -> data/sim/dp/isaac_*.hdf5


def main(argv=None):
    return subcommand('hacs sim dataset', SUBS, argv)
