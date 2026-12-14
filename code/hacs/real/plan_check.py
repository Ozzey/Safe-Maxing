"""HACS's plan test on the real arm in a process of its own (hacs/core/method.py HACS._assess with env.decide_async): the
arm-motion forecast (hacs/real/motion_model.py) and the collision test are pure Python arithmetic, so in a thread they held the
interpreter lock the command loop needs (2026-12-12: with any obstacle a policy period took 130 ms instead of 100); a
process computes beside it. The process builds its own arm model, forecast and geometry once (init) and then answers
assess() with plain numbers: the same code HACS runs in its own process (HACS._assess)."""
import types

_CONTEXT = None


def init(T_ee_cam, info, tick, clearance, repeat):
    """The process's arm (hacs/real/arm.py RealFranka), the arm-motion forecast and HACS's geometry (hacs/core/detour.py)."""
    global _CONTEXT
    import os
    import threading
    import time
    parent = os.getppid()

    def orphaned():                                     # (the page or the episodes command gone: this process goes too)
        while os.getppid() == parent:
            time.sleep(1.)
        os._exit(0)
    threading.Thread(target=orphaned, daemon=True).start()
    from hacs.core.detour import Geometry
    from .arm import RealFranka
    from .motion_model import MotionModel
    robot = RealFranka(T_ee_cam)
    _CONTEXT = (MotionModel(robot, info, tick=tick), Geometry(types.SimpleNamespace(robot_model=robot)), float(clearance), int(repeat))


def assess(actions, q, dq, fingers, shapes, floor, step_s):
    """The plan's arm configurations [(j, q_j)] after each action and its first conflict (action j, or None): the
    arm-motion forecast through HACS's plan test (hacs/core/method.py plan_test), as HACS._assess."""
    from hacs.core.method import plan_test
    from .motion_model import forecast_plan
    model, g, clearance, repeat = _CONTEXT
    return plan_test(forecast_plan(model, q, dq, actions, step_s), repeat, g, fingers, shapes, floor, clearance)


class Checker:
    def __init__(self, *initargs):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        self.pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'), initializer=init, initargs=initargs)

    def submit(self, *args):
        return self.pool.submit(assess, *args)

    def shutdown(self, **options):
        self.pool.shutdown(**options)
