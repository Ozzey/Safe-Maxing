"""HACS: a whole-arm safety layer for robot policies that predict a plan of actions, with cuRobo or HERMES as the
detour planner.

``hacs.sim`` runs the simulation benchmarks (CALVIN, Isaac Lab); ``hacs.real`` runs the real FR3 through the 1 kHz torque
server (``server/``) or the teleoperation, and the camera bridge (``bridge/``). Both run ``hacs.core``; ``hacs.cli``
is the one entry point.
"""
