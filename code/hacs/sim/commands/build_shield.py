"""PACS's shield library (sara-shield-pacs, URL, GPL-3, commit f6449368) into HACS_SHIELD_DIR, with
our free waypoint trajectory (free_waypoints.patch: their waypoint planner needs Ruckig Pro; the patch plans through the
waypoints with the free Ruckig), extra arm capsules (extra_enclosures.patch: a link may carry more than one capsule, the
robot file's optional extra_enclosures; without it the shield is unchanged) and settable obstacle bounds
(obstacle_bounds.patch: SafetyShield.setHumanMaxVelAcc replaces the measured obstacle's speed and acceleration bounds while
it runs); the patches are in hacs/sim/assets. Installed as the Python module safety_shield_py into the simulation's
Python (HACS_SIM_VENV). Needs git, a C++17 compiler, CMake and Eigen3 (EIGEN3_INCLUDE_DIR, default /usr/include/eigen3).

usage: hacs sim build-shield
"""
import argparse
import os
import subprocess
from pathlib import Path

from hacs import config

URL = 'https://github.com/JulianBalletshofer/sara-shield-pacs'
COMMIT = 'f6449368c83d87e3fc09d6d6d335be629ab25341'
PATCHES = ('free_waypoints.patch', 'extra_enclosures.patch', 'obstacle_bounds.patch')
ASSETS = Path(__file__).resolve().parents[1] / 'assets'


def main(argv=None):
    argparse.ArgumentParser(prog='hacs sim build-shield', description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    shield = Path(config.need('HACS_SHIELD_DIR'))
    if not shield.is_dir():
        shield.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '-q', '--recurse-submodules', URL, str(shield)], check=True)
        subprocess.run(['git', '-C', str(shield), 'checkout', '-q', COMMIT], check=True)
        subprocess.run(['git', '-C', str(shield), 'submodule', 'update', '-q', '--init', '--recursive'], check=True)
        for patch in PATCHES:
            subprocess.run(['git', '-C', str(shield), 'apply', str(ASSETS / patch)], check=True)
    env = {'EIGEN3_INCLUDE_DIR': os.environ.get('EIGEN3_INCLUDE_DIR', '/usr/include/eigen3'), 'BUILD_TESTS': 'OFF',
           'CMAKE_POLICY_VERSION_MINIMUM': '3.5'}     # (SaRA asks for CMake < 3.5, which CMake 4 refuses without this)
    rc = config.run('sim', ['-m', 'pip', 'install', str(shield)], env=env)
    if rc:
        return rc
    return config.run('sim', ['-c', "import safety_shield_py as s; print('waypoints:', hasattr(s, 'trajectoryPlanningFromWaypoints'), "
                                    "'bounds:', hasattr(s.SafetyShield, 'setHumanMaxVelAcc'))"])
