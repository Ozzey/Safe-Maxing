def make_environment(spec):
    """The Environment of spec.task: a CALVIN task (hacs/sim/calvin_env.py, PyBullet) or one of our Isaac Lab tasks
    (hacs/sim/isaac_env.py, the simulator in its own process)."""
    if spec.task.startswith('calvin_'):
        from .calvin_env import CalvinEnvironment
        return CalvinEnvironment(spec)
    if spec.task.startswith('isaac_'):
        from .isaac_env import IsaacEnvironment
        return IsaacEnvironment(spec)
    raise ValueError(f'task {spec.task!r}: a CALVIN task (calvin_...) or an Isaac Lab task (isaac_...)')


def planner_arm(spec):
    if spec.task.startswith('isaac_'):
        from .isaac_env import arm_model
        return None, arm_model(spec)
    env = make_environment(spec)
    return env, env.robot_model
