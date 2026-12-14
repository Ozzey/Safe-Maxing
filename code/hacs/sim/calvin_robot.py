"""CALVIN's Panda (PyBullet) as the arm interface (hacs/core/robot.py RobotModel), for hacs/sim/calvin_env.py.

Kinematics on a kinematics-only copy of the robot in its own PyBullet client (CALVIN's own robot file, at CALVIN's base
pose): link frames and Jacobians at any joint configuration; it never reads or steps the simulation. The sphere cover is
the shield's arm (hacs/core/robot.py shield_cover from hacs/core/assets/shield_capsules_calvin.json, whose joint frames are this URDF's:
the shield's link i is panda_link<i>), so that whatever plans or tests with it (cuRobo, the detour, the placement test) sees
the shield's arm.
Joints: the 7 arm joints are PyBullet joints 0-6, the fingers 9 and 11 (joints 7, 8, 10, 12-15 are fixed); joint angles
are the standard Panda convention (PACS's shield's: no offset).
"""
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p

from hacs import config

from hacs.core.robot import ArmSpheres, RobotModel, shield_cover

CALVIN = config.path('HACS_CALVIN_DIR', '<HACS_CALVIN_DIR is not set>')      # CALVIN's checkout
URDF = CALVIN / 'calvin_env/data/franka_panda/panda_longer_finger.urdf'   # CALVIN's robot (task_D_D's)
ARM, FINGERS = list(range(7)), [9, 11]
FLANGE, HAND, TCP = 'panda_link8', 'panda_hand', 'tcp'
FINGER_LINKS = {'panda_leftfinger', 'panda_rightfinger', 'finger_left_tip', 'finger_right_tip'}


def rotation(quaternion):
    return np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)


class CalvinRobot(RobotModel):
    """RobotModel of CALVIN's Panda; base_pose (position, quaternion) as CALVIN places it, q_limits (2, 7), velocity
    limits (7,)."""

    def __init__(self, base_position, base_quaternion, q_limits, velocity_limits):
        self.args = (base_position, base_quaternion, q_limits, velocity_limits)
        self.cid = p.connect(p.DIRECT)
        self.uid = p.loadURDF(str(URDF), base_position, base_quaternion, useFixedBase=True, physicsClientId=self.cid)
        self.base = (np.asarray(base_position, float), rotation(base_quaternion))
        self.name, self.joint_offset = 'panda', np.zeros(7)
        self.q_limits, self.velocity_limits = np.asarray(q_limits, float), np.asarray(velocity_limits, float)
        n = p.getNumJoints(self.uid, physicsClientId=self.cid)
        self.index = {p.getJointInfo(self.uid, j, physicsClientId=self.cid)[12].decode(): j for j in range(n)}
        self.index['panda_link0'] = -1
        self.dofs = ARM + FINGERS                                       # PyBullet's movable joints, in order
        self.link_names = [f'panda_link{i}' for i in range(1, 8)] + [HAND]   # (the hand carries no sphere: cuRobo's tool link)
        link, local, radius = shield_cover('calvin')
        self.spheres = ArmSpheres(self, link, local, radius, np.zeros(len(link), bool))
        self.hand_link = HAND
        # the flange frame's origin in the flange link's centre-of-mass frame (PyBullet's Jacobians are taken there)
        state = p.getLinkState(self.uid, self.index[FLANGE], physicsClientId=self.cid)
        self.flange_point = -rotation(state[3]).T @ np.asarray(state[2])
        self.q9 = np.zeros(9)

    def fork(self):
        return CalvinRobot(*self.args)

    def _set(self, q, fingers=None):
        self.q9[:7] = q
        if fingers is not None:
            self.q9[7:] = fingers
        for j, x in zip(self.dofs, self.q9):
            p.resetJointState(self.uid, j, float(x), physicsClientId=self.cid)

    def _frame(self, name):
        j = self.index[name]
        if j < 0:
            return self.base
        s = p.getLinkState(self.uid, j, computeForwardKinematics=True, physicsClientId=self.cid)
        return np.asarray(s[4]), rotation(s[5])

    def base_pose(self):
        return self.base

    def flange(self, q):
        self._set(q)
        return self._frame(FLANGE)

    def flange_jacobian(self, q):
        self._set(q)
        lin, ang = p.calculateJacobian(self.uid, self.index[FLANGE], self.flange_point.tolist(), self.q9.tolist(), [0.] * 9,
                                       [0.] * 9, physicsClientId=self.cid)
        return np.vstack((np.asarray(lin)[:, :7], np.asarray(ang)[:, :7]))

    def link_poses(self, q9):
        self._set(q9[:7], q9[7:9])
        frames = [self._frame(name) for name in self.link_names]
        return np.array([f[0] for f in frames]), np.array([f[1] for f in frames])

    def description(self):
        """CALVIN's URDF without the fingers (a planner carries them as spheres on the hand) and without meshes."""
        tree = ET.parse(URDF)
        robot = tree.getroot()
        for element in list(robot):
            if element.tag == 'link' and element.get('name') in FINGER_LINKS:
                robot.remove(element)
            elif element.tag == 'joint' and element.find('child').get('name') in FINGER_LINKS:
                robot.remove(element)
            elif element.tag not in ('link', 'joint'):
                robot.remove(element)
        for link in robot.findall('link'):
            for tag in ('visual', 'collision'):
                for e in link.findall(tag):
                    link.remove(e)
        links = [lk.get('name') for lk in robot.findall('link') if lk.get('name') != 'panda_link0']
        joints = [j.get('name') for j in robot.findall('joint') if j.get('type') == 'revolute']
        # this model's joint limits (CALVIN's real ones, ll_real / ul_real: what the shield and the methods use), not the
        # URDF's wider ones: a planner must not choose a configuration the shield will not go to (2026-11-12: cuRobo's
        # detour ended 0.07 rad beyond joint 2's limit, and the shield stopped short of it for good)
        for i, joint in enumerate(j for j in robot.findall('joint') if j.get('type') == 'revolute'):
            limit = joint.find('limit')
            limit.set('lower', f'{self.q_limits[0, i]:.9g}')
            limit.set('upper', f'{self.q_limits[1, i]:.9g}')
            limit.set('velocity', f'{self.velocity_limits[i]:.9g}')
        return dict(urdf=ET.tostring(robot, encoding='unicode'), base_link='panda_link0', links=links, tool_link=HAND,
                    joint_names=joints)
