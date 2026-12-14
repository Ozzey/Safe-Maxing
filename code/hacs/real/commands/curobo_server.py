"""cuRobo for the real FR3, built once and kept running (hacs real curobo-server, in a terminal of its own): the page and
the episodes command then use it (hacs real start finds it and tells the page its address, HACS_CUROBO_ADDRESS), so the
page restarts in seconds instead of rebuilding cuRobo (30-60 s). Restart it after a new camera calibration (its arm model
carries the wrist camera's spheres). Only with spec detour_planner 'curobo' (hacs/core/detour.py planner); HERMES is
built in the page.

A method's planner() then returns a CuroboClient, which has the planner's interface (plan_pose, hand_pose, support,
dense, dt, reset_seed) and sends each plan_pose to the server. The server answers the requests one at a time, in the
order they come, with cuRobo's random seeds reset before each one (so a request's answer does not depend on the requests
before it). hand_pose is kinematics only and stays in the client's process.

    hacs real curobo-server [--calibration configs/cell/camera_calibration.json]
"""
import argparse
import json
import os
import threading
import time
from functools import partial

REAL_ADDRESS = '/tmp/hacs_curobo_real'   # the real FR3's server (hacs real start uses it when it answers)


def _arm(T_ee_cam, spec):
    from hacs.real.arm import RealFranka
    return None, RealFranka(T_ee_cam)


def main(argv=None):
    """The real FR3's cuRobo, built once and kept (module docstring): the arm model of the cell's camera calibration
    (its wrist camera's spheres), the planner of the real tasks' pose tolerance and waypoint spacing built at once."""
    from hacs import config

    from hacs.core.curobo_server import serve
    from hacs.core.spec import REAL_TASKS, Spec
    p = argparse.ArgumentParser(prog='hacs real curobo-server', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--calibration', default=str(config.CELL / 'camera_calibration.json'),
                   help='the cell camera calibration (its T_ee_cam_cam_1: the wrist camera on the hand)')
    args = p.parse_args(argv)
    from . import user_path
    calibration = json.loads(user_path(args.calibration).read_text())
    s = Spec.for_task('real_' + REAL_TASKS[0], detour_planner='curobo', detour_execution='played')
    if os.path.exists(REAL_ADDRESS):
        os.unlink(REAL_ADDRESS)
    print('cuRobo: building (30-60 s) ...', flush=True)
    key = (tuple(map(float, s.detour_pose_tolerance)), float(s.detour_waypoint_rad))

    def announce():                                                   # (once the socket answers: built)
        while not os.path.exists(REAL_ADDRESS):
            time.sleep(0.2)
        print('cuRobo ready on %s (leave this running; Ctrl-C ends it)' % REAL_ADDRESS, flush=True)
    threading.Thread(target=announce, daemon=True).start()
    serve(REAL_ADDRESS, s, partial(_arm, calibration['T_ee_cam_cam_1']), keys=[key])
