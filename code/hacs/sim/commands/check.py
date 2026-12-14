"""Checks before an evaluation: hacs sim check env | isaac | isaac-start | hermes | shield-model | closedloop (each with
its own --help)."""
from hacs.config import subcommand

SUBS = {'env': 'hacs.sim.checks.env',                    # the environment contract (CALVIN)
        'isaac': 'hacs.sim.checks.isaac',                # the Isaac Lab environment
        'isaac-start': 'hacs.sim.checks.isaac_start',    # the Isaac Lab simulator's start and exit on this node
        'hermes': 'hacs.sim.checks.hermes',              # HERMES as the detour's planner
        'shield-model': 'hacs.sim.checks.shield_model',  # the planner's arm against PACS's shield's capsules
        'closedloop': 'hacs.sim.checks.closedloop'}      # HERMES's closed-loop execution without a simulator


def main(argv=None):
    return subcommand('hacs sim check', SUBS, argv)
