"""The arm as a method sees it, independent of the simulator: Environment.robot is a RobotModel, and the environment
reports the arm's state and dynamics (hacs/core/interface.py Environment.joint_state, clock, physics_dt, mass_matrix,
bias_torques). Methods read only these; each environment implements them with its own simulator
(hacs/sim/calvin_robot.py for CALVIN and Isaac Lab, hacs/real/arm.py RealFranka for the real FR3), as a real robot would with its sensors and a model of the arm.

Conventions: q = the 7 arm joint angles (rad) in the environment's convention, fingers = the 2 finger joint positions (m),
q9 = (q, fingers); world frame; a Jacobian maps joint velocities (7,) to the world-frame linear (and angular) velocity.
"""
import os
from abc import ABC, abstractmethod

import numpy as np

from . import ASSETS


class ArmSpheres:
    """The arm's volume as spheres fixed to its links (each covering part of a link's collision geometry): link index into
    RobotModel.link_names, centre in that link's frame, radius; `finger` marks the spheres on the fingers."""

    def __init__(self, robot, link, local, radius, finger):
        self.robot = robot
        self.link, self.local = np.asarray(link, int), np.asarray(local, float)
        self.radius, self.finger = np.asarray(radius, float), np.asarray(finger, bool)

    def centres(self, q9):
        """World positions (S, 3) of the sphere centres at arm + finger joints q9."""
        pos, rot = self.robot.link_poses(q9)
        return pos[self.link] + np.einsum('sij,sj->si', rot[self.link], self.local)


SPHERE_SPACING = 0.02       # m between sphere centres along a capsule's axis
# m added to every fitted arm capsule: none (user, 2026-11-24). Until then PACS's shield's secure_radius (2 cm,
# PACS's robot_parameters_panda.yaml) was added; on CALVIN's 450 static scenes ours reached 72.2 % with
# 2 cm, 73.6 % with 1 cm and 78.7 % with none, contacts 8 / 7 / 4.
ARM_EXTRA_RADIUS = float(os.environ.get('HACS_ARM_EXTRA_RADIUS') or 0.)   # (the 2026-11-26 grid sets it per run)


def shield_cover(robot_name):
    """The arm as PACS's shield models it, as spheres: what cuRobo, the detour and the placement test plan with (the one
    arm model of the detour). Every capsule of hacs/core/assets/shield_capsules_<robot_name>.json (links 1-7 and the
    extra ones, each in its link's frame = the robot model's frame of that joint's body) grown by
    ARM_EXTRA_RADIUS (0), filled with spheres every SPHERE_SPACING along its axis, radius enlarged so that their union
    contains the capsule. Returns (shield link 0-6 of each sphere, centre in that link's frame, radius)."""
    import json
    fitted = ASSETS / f'shield_capsules_{robot_name}.json'
    links = json.loads(fitted.read_text())['links']
    secure = ARM_EXTRA_RADIUS
    parts = [(i, links[f'link{i + 1}']) for i in range(7)] + [(c['joint'], c) for c in links.values() if 'joint' in c]
    out_link, out_local, out_r = [], [], []
    for i, c in parts:
        p1, p2, r = np.asarray(c['p1'], float), np.asarray(c['p2'], float), float(c['radius']) + secure
        n = max(int(np.ceil(np.linalg.norm(p2 - p1) / SPHERE_SPACING)), 1)
        gap = np.linalg.norm(p2 - p1) / n
        rr = r + (r - np.sqrt(r * r - (gap / 2) ** 2))
        for t in np.linspace(0., 1., n + 1):
            out_link.append(i)
            out_local.append(p1 + t * (p2 - p1))
            out_r.append(rr)
    return np.array(out_link), np.array(out_local), np.array(out_r)


class RobotModel(ABC):
    """Kinematics of the arm at any joint configuration and the arm's description (for methods that model the arm
    themselves: inverse kinematics, sphere checks, planners).

      name             'panda': the robot description of PACS's shield (robot_parameters_panda.yaml)
      joint_offset     (7,): joint angle in that description's convention = this model's angle + offset
      q_limits         (2, 7) joint position limits (this model's convention)
      velocity_limits  (7,) joint speed limits (rad/s)
      link_names       the arm's links (a sphere's link index refers to this list); parents before children
      hand_link        the link the fingers are mounted on
      spheres          ArmSpheres
    """
    name = 'panda'

    @abstractmethod
    def fork(self):
        """An independent evaluator of the same model with its own workspace: what one user (an inverse kinematics, a
        sphere check, a planner) computes never depends on another user's calls."""

    @abstractmethod
    def base_pose(self):
        """Position (3,) and rotation (3, 3) of the arm's base link in the world (fixed)."""

    @abstractmethod
    def flange(self, q):
        """Position (3,) and rotation (3, 3) of Panda's flange (link 8 of the Panda URDF: link 7's frame moved 0.107 m
        along its z axis; the end effector of PACS's inverse kinematics) at arm joints q (7,)."""

    @abstractmethod
    def flange_jacobian(self, q):
        """(6, 7): linear (rows 0-2) and angular (rows 3-5) velocity of the flange point per joint velocity, at q."""

    @abstractmethod
    def link_poses(self, q9):
        """Positions (L, 3) and rotations (L, 3, 3) of link_names at q9."""

    @abstractmethod
    def description(self):
        """The arm for a motion planner: dict(urdf = URDF text whose links carry link_names (meshes not needed),
        base_link, tool_link, joint_names (the 7 arm joints in order))."""
