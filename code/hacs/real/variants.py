from hacs.core.spec import PLANNERS, REAL_METHODS as METHODS  # noqa: F401

ARMS = {'server': 'symbolic', 'teleop': 'played'}


def variant(planner='hermes', arm=None):
    """(arm, spec changes) of a real variant: the detour's planner ('hermes' | 'curobo') on the arm's command path
    ('server' | 'teleop'; None: the teleoperation with cuRobo, else the torque server)."""
    if planner not in PLANNERS:
        raise ValueError(f'planner {planner!r}: one of {", ".join(PLANNERS)}')
    arm = arm or ('teleop' if planner == 'curobo' else 'server')
    if arm not in ARMS:
        raise ValueError(f'arm {arm!r}: one of {", ".join(ARMS)}')
    if planner == 'curobo' and arm == 'server':
        raise ValueError("the torque server hands the detour over to HERMES's controller: --planner curobo needs --arm teleop")
    return arm, dict(detour_planner=planner, detour_execution=ARMS[arm])
