"""hacs real check <name> [arguments]: the real FR3's checks without the robot (each with its own --help).
  server        the torque-server path against the server in mock mode: protocol, link, HERMES's detours
  arm-model     the arm model against a recorded episode's poses
  policies      the policies as the real environment feeds them, on a recorded episode
  hermes        the detour planners (HERMES against cuRobo) on problems made from the recorded real episodes
"""
from hacs.config import subcommand

SUBS = {'server': 'hacs.real.checks.server', 'arm-model': 'hacs.real.checks.arm_model',
        'policies': 'hacs.real.checks.policies', 'hermes': 'hacs.real.checks.hermes'}


def main(argv=None):
    return subcommand('hacs real check', SUBS, argv)
