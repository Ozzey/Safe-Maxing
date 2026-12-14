"""The real arm (the Franka FR3 with the Franka Hand and the wrist camera) as the arm interface (hacs/core/robot.py
RobotModel), for hacs/real/environment.py.

Kinematics: the joint frames of cuRobo's Franka URDF (the installed cuRobo 0.9 package: content/assets/robot/
franka_description/franka_panda.urdf; cuRobo is the source of these files, and the detour planner of the 'curobo'
variant: description(), hacs/core/curobo_arm.py), evaluated with numpy (no simulator). The FR3 has the Panda's joint frames (the same DH parameters; libfranka's fr3.urdf), not its joint limits:
q_limits are the FR3's (libfranka's fr3.urdf) minus JOINT_MARGIN. hacs/real/environment.py checks this model's TCP
against the robot's own O_T_EE at every reset (REAL_FK_TOLERANCE_M).
Sphere cover: cuRobo's Franka spheres (content/configs/robot/franka.yml collision_spheres: the links 1-7, the hand, the
fingers), plus five spheres around the wrist camera (a RealSense D435) and its mount on the hand, placed by the hand-eye
calibration.
Joints: the 7 arm joints in libfranka's convention (no offset), fingers = half the measured opening each.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from hacs.core.robot import ArmSpheres, RobotModel

FR3_LIMITS = np.array([[-2.7501, -1.7918, -2.9065, -3.0481, -2.8101, 0.54092, -3.0196],
                       [2.7501, 1.7918, 2.9065, -0.1458, 2.8101, 4.5205, 3.0196]])
JOINT_MARGIN = 0.05             # rad: q_limits are the FR3's limits minus this (the teleoperation's joint-limit margin,
                                # kJointLimitMarginRad, with which the demonstrations were recorded; it refuses a path
                                # that goes closer): HACS's clip, HERMES's joint grid and cuRobo's joint limits keep to
                                # it, so the detour paths it plays are paths it accepts
FR3_VELOCITY = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])     # rad/s, FR3 datasheet
LINKS = [f'panda_link{i}' for i in range(1, 8)] + ['panda_hand', 'panda_leftfinger', 'panda_rightfinger']
FINGER_LINKS = ('panda_leftfinger', 'panda_rightfinger')
FLANGE, HAND = 'panda_link8', 'panda_hand'
TCP_OFFSET = 0.1034                 # m, the Franka Hand's TCP beyond the hand frame, along its z (libfranka's default F_T_EE)
CAMERA_RADIUS = 0.022               # m, the wrist camera's spheres


def _curobo_content():
    from curobo._src.util_file import get_assets_path, get_robot_configs_path
    return Path(get_assets_path()), Path(get_robot_configs_path())


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, angle):
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def camera_spheres(T_ee_cam):
    """Spheres (centre in the hand frame, radius) around the wrist camera (90 x 25 x 25 mm along its x) and its mount;
    T_ee_cam: the hand-eye calibration (camera in libfranka's EE frame = the hand frame moved TCP_OFFSET along z)."""
    T_hand_ee = np.eye(4)
    T_hand_ee[2, 3] = TCP_OFFSET
    T = T_hand_ee @ np.asarray(T_ee_cam, float)                          # hand <- camera
    body = [T[:3, :3] @ np.array([x, 0.0, -0.012]) + T[:3, 3] for x in (-0.055, -0.02, 0.015, 0.05)]
    mount = (T[:3, 3] + np.array([0.0, 0.0, 0.02])) / 2                 # halfway to the hand's side
    return [(c, CAMERA_RADIUS) for c in body + [mount]]


class RealFranka(RobotModel):
    """RobotModel of the lab's FR3 + hand + wrist camera; T_ee_cam: the wrist camera's hand-eye calibration (None: no
    camera spheres)."""

    def __init__(self, T_ee_cam=None):
        self.args = (T_ee_cam,)
        assets, configs = _curobo_content()
        self.urdf_path = assets / 'robot/franka_description/franka_panda.urdf'
        self.name, self.joint_offset = 'panda', np.zeros(7)
        self.q_limits, self.velocity_limits = FR3_LIMITS + JOINT_MARGIN * np.array([[1.], [-1.]]), FR3_VELOCITY.copy()
        self.link_names, self.hand_link = list(LINKS), HAND
        self.joints = {}                                                   # child link -> (parent, T origin, axis, type, index)
        arm = 0
        for j in ET.parse(self.urdf_path).getroot().findall('joint'):
            origin = j.find('origin')
            xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()] if origin is not None else [0., 0., 0.]
            rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()] if origin is not None else [0., 0., 0.]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _rpy(*rpy), xyz
            axis = j.find('axis')
            axis = np.array([float(v) for v in axis.get('xyz').split()]) if axis is not None else np.zeros(3)
            kind, child = j.get('type'), j.find('child').get('link')
            index = None
            if kind == 'revolute':
                index, arm = arm, arm + 1
            elif kind == 'prismatic':
                index = 7 if child == FINGER_LINKS[0] else 8
            self.joints[child] = (j.find('parent').get('link'), T, axis, kind, index)
        import yaml
        spheres = yaml.safe_load((configs / 'franka.yml').read_text())['robot_cfg']['kinematics']['collision_spheres']
        if isinstance(spheres, str):                                       # (a file of its own in some cuRobo versions)
            spheres = yaml.safe_load((configs / spheres).read_text())['collision_spheres']
        link, local, radius, finger = [], [], [], []
        for name in self.link_names:
            for s in spheres.get(name, []):
                if float(s['radius']) <= 0:
                    continue
                link.append(self.link_names.index(name))
                local.append(s['center'])
                radius.append(float(s['radius']))
                finger.append(name in FINGER_LINKS)
        if T_ee_cam is not None:
            for c, r in camera_spheres(T_ee_cam):
                link.append(self.link_names.index(HAND))
                local.append(c)
                radius.append(r)
                finger.append(False)
        self.spheres = ArmSpheres(self, link, local, radius, finger)

    def fork(self):
        return RealFranka(*self.args)

    def base_pose(self):
        return np.zeros(3), np.eye(3)

    def _frames(self, q9):
        """World transforms of every link (dict name -> 4x4) at q9 (arm joints, fingers)."""
        q9 = np.asarray(q9, float)
        out = {'panda_link0': np.eye(4), 'base_link': np.eye(4)}

        def frame(name):
            if name not in out:
                parent, T, axis, kind, index = self.joints[name]
                M = frame(parent) @ T
                if kind == 'revolute':
                    R = np.eye(4)
                    R[:3, :3] = _axis_angle(axis, q9[index])
                    M = M @ R
                elif kind == 'prismatic':
                    P = np.eye(4)
                    P[:3, 3] = axis * (q9[index] if len(q9) > index else 0.)
                    M = M @ P
                out[name] = M
            return out[name]
        for name in self.link_names + [FLANGE]:
            frame(name)
        return out

    def flange(self, q):
        T = self._frames(np.r_[np.asarray(q, float)[:7], 0., 0.])[FLANGE]
        return T[:3, 3].copy(), T[:3, :3].copy()

    def tcp(self, q):
        """libfranka's default O_T_EE at q: the hand frame moved TCP_OFFSET along its z (4x4)."""
        T = self._frames(np.r_[np.asarray(q, float)[:7], 0., 0.])[HAND].copy()
        T[:3, 3] += TCP_OFFSET * T[:3, 2]
        return T

    def flange_jacobian(self, q):
        frames = self._frames(np.r_[np.asarray(q, float)[:7], 0., 0.])
        p = frames[FLANGE][:3, 3]
        J = np.zeros((6, 7))
        for name, (_, _, axis, kind, index) in self.joints.items():
            if kind == 'revolute':
                z = frames[name][:3, :3] @ axis
                J[:3, index] = np.cross(z, p - frames[name][:3, 3])
                J[3:, index] = z
        return J

    def link_poses(self, q9):
        frames = self._frames(q9)
        return (np.array([frames[n][:3, 3] for n in self.link_names]), np.array([frames[n][:3, :3] for n in self.link_names]))

    def description(self):
        """cuRobo's Franka URDF without the fingers (a planner carries them as spheres on the hand), meshes and the
        world link, with the FR3's joint limits (q_limits): cuRobo's arm model (hacs/core/curobo_arm.py)."""
        tree = ET.parse(self.urdf_path)
        robot = tree.getroot()
        for element in list(robot):
            if element.tag == 'link' and element.get('name') in FINGER_LINKS + ('base_link',):
                robot.remove(element)
            elif element.tag == 'joint' and element.find('child').get('link') in FINGER_LINKS + ('panda_link0',):
                robot.remove(element)
            elif element.tag not in ('link', 'joint'):
                robot.remove(element)
        for link in robot.findall('link'):
            for tag in ('visual', 'collision', 'inertial'):
                for e in link.findall(tag):
                    link.remove(e)
        revolute = [j for j in robot.findall('joint') if j.get('type') == 'revolute']
        for i, joint in enumerate(revolute):
            limit = joint.find('limit')
            limit.set('lower', f'{self.q_limits[0, i]:.9g}')
            limit.set('upper', f'{self.q_limits[1, i]:.9g}')
            limit.set('velocity', f'{self.velocity_limits[i]:.9g}')
        links = [lk.get('name') for lk in robot.findall('link') if lk.get('name') != 'panda_link0']
        return dict(urdf=ET.tostring(robot, encoding='unicode'), base_link='panda_link0', links=links, tool_link=HAND,
                    joint_names=[j.get('name') for j in revolute])
