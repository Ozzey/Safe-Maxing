"""Our own table-top tasks in Isaac Lab (2026-11-23; run in Isaac Lab's Python as `hacs sim _isaac`):
the Franka of Isaac Lab's stacking environment (Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-v0: its table, arm, hand-move
action, wrist and table cameras) with other objects, a scripted expert per task, and our obstacle.

Layout of every task: the object starts on the LEFT of the table (y < -0.18), its destination is on the RIGHT (y > 0.18),
the strip between them (|y| < 0.15) is empty: the hand crosses it on every transport, and an obstacle goes there, never at a
grasp or a place.

Scripted expert: way points of the tool point (between the finger tips) from the objects' poses, followed with the
environment's own action (hand move = 0.5 x action, the gripper +1 open / -1 closed): action = gain x (way point - tool
point), clipped to the episode's speed. Variance per episode (its seed): the objects' places, the arm's start joints
(+- 0.02 rad), the travel height, a via point over the middle strip, the speed.

  --record N       N scripted episodes (seeds --seed0 ...), the successful ones -> <out>/<task>_demos.hdf5 (per 50 ms
                   step: tool point pose, fingers, arm joints, both cameras, the objects' poses, the action)
  --film K         the first K episodes' camera frames -> <out>/<task>_film.npz
usage: hacs sim _isaac --task can_tray --record 20 --envs 4 --film 1   (or hacs sim record-demos)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from hacs import config

# Kit's data, cache and logs: HACS_ISAAC_KIT_ROOT (configs/config.env) when set, else Kit's default, the kit/ folder inside the Isaac
# Sim install. Set it when the install is not ours to write to (2026-12-11, another user's install: no data store, no
# material cache, no saved settings, no log file there; the open-files limit of hacs.config's 'isaac' kind was needed as well).
KIT_ROOT = os.environ.get('HACS_ISAAC_KIT_ROOT')
STACK = 'Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-v0'
# The arm starts over the LEFT side (the stacking task's start pose with joint 1 turned by -0.5 rad): the middle strip is
# free from the first frame, and the hand crosses it once, on the transport (2026-11-23: with the stacking task's own start
# over the middle, an obstacle there touched the arm before the transport in 20 of 24 demonstrations)
ARM_START = np.array([0.0444 - 0.5, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952, 0.04, 0.04])
MOVE = 2.5              # m/s of hand speed per unit of action (0.5 m x the arm motors' stiffness / damping, 5 / s)
TOOL = 0.1034           # m, the tool point beyond the hand link's origin, along its z
# our obstacles: capsules (radius, half-length of the axis; m), all in every scene, the unused ones parked away
OBSTACLES = [(r, hl) for r in (0.015, 0.025, 0.035) for hl in (0.04, 0.08)] + [(0.03, 0.005)]   # (+ the moving ball, 2026-11-25)
GHOST = (0.03, 0.005)          # the moving ball: no collisions (a ghost, as PACS's benchmark's point); contact: hacs/sim/isaac_env.py;
                               # a body the simulator moves itself (gravity off), given its velocity once ('launch'): writing its
                               # pose at every step broke the contacts of other objects (they fell through: 2026-11-26)
# the robot's bodies: the obstacle's contacts scored are with these only (2026-11-26: not a carried object, which the
# methods do not model; the scene search's own test, the expert's touched(), still counts any contact)
ROBOT_BODIES = ['{ENV_REGEX_NS}/Robot/' + n for n in [f'panda_link{i}' for i in range(8)] + ['panda_hand', 'panda_leftfinger', 'panda_rightfinger']]


def quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


UPRIGHT = np.array([0.70710678, 0.70710678, 0., 0.])         # a YCB object's long axis (its y) turned up
FLAT = np.array([1., 0., 0., 0.])
# Objects. Movable: usd (N: Isaac's assets, L: Isaac Lab's), quat (how it stands), z0 (its origin's height standing on the
# table), grasp (the tool point's height for a grasp from above), thin (None: round, any hand yaw; else (the angle of its
# thin side's direction relative to its yaw, the period of its symmetry): the fingers close along it), yaw (range of its
# random yaw). Fixed (kinematic): surface (where a placed object's bottom rests), release (the bottom's height when the
# gripper opens), tol (half sizes of the area that counts as placed).
OBJECTS = dict(
    can=dict(usd='N/Props/YCB/Axis_Aligned_Physics/005_tomato_soup_can.usd', quat=UPRIGHT, z0=0.052, grasp=0.068, thin=None, yaw=(-np.pi, np.pi)),
    bottle=dict(usd='N/Props/YCB/Axis_Aligned_Physics/006_mustard_bottle.usd', quat=UPRIGHT, z0=0.0955, grasp=0.135, thin=(np.pi / 2, np.pi), yaw=(-0.25, 0.25)),
    beaker=dict(usd='L/Mimic/nut_pour_task/nut_pour_assets/sorting_beaker_red.usd', quat=FLAT, z0=0.0, grasp=0.06, thin=None, yaw=(-np.pi, np.pi)),
    truck=dict(usd='L/Objects/ToyTruck/toy_truck.usd', quat=FLAT, z0=0.032, grasp=0.04, thin=(np.pi / 2, np.pi), yaw=(-0.5, 0.5)),
    red=dict(usd='N/Props/Blocks/red_block.usd', quat=FLAT, z0=0.0203, grasp=0.022, thin=(0., np.pi / 2), yaw=(-0.6, 0.6), top=0.0406),
    green=dict(usd='N/Props/Blocks/green_block.usd', quat=FLAT, z0=0.0203, grasp=0.022, thin=(0., np.pi / 2), yaw=(-0.6, 0.6), top=0.0406),
    blue=dict(usd='N/Props/Blocks/blue_block.usd', quat=FLAT, z0=0.0203, grasp=0.022, thin=(0., np.pi / 2), yaw=(-0.6, 0.6), top=0.0406),
    yellow=dict(usd='N/Props/Blocks/yellow_block.usd', quat=FLAT, z0=0.0203, grasp=0.022, thin=(0., np.pi / 2), yaw=(-0.6, 0.6), top=0.0406),
    tray=dict(usd='L/Mimic/nut_pour_task/nut_pour_assets/sorting_bin_blue.usd', fixed=True, z0=0.0, surface=0.008, release=0.02, tol=(0.085, 0.11)),
    bowl=dict(usd='L/Mimic/nut_pour_task/nut_pour_assets/sorting_bowl_yellow.usd', fixed=True, z0=0.0, surface=0.012, release=0.045, tol=(0.05, 0.05)),
    crate=dict(usd='N/Props/KLT_Bin/small_KLT.usd', fixed=True, z0=0.073, surface=0.012, release=0.16, tol=(0.08, 0.13)),
    platform=dict(cuboid=(0.14, 0.14, 0.06), fixed=True, z0=0.03, surface=0.06, release=0.07, tol=(0.06, 0.06)),
)
HEIGHT, SPEED = 0.25, 0.25             # m: the tool point's travel height; m/s
LIFT = 0.10                            # m: up to this much higher over the table's middle while carrying (per episode)
SPEEDS = (0.9, 1.1)                    # the episode's speed: SPEED times a factor in this range
REACH = (0.03, 0.05)                   # m: the drawer / stove tasks' reach passes its middle up to this far sideways, this much higher
START_TCP, START_TCP_OUT = np.array([0.385, -0.25, 0.249]), np.array([0.60, -0.25, 0.249])     # the tool point at ARM_START / ARM_START_OUT
STUCK = 70                             # steps (3.5 s) at one way point before the script goes on


class Task:
    """`moves`: [(object, target)] in order: each object from the left onto / into its target on the right (a fixed object,
    or a cube: stacking; a target moved earlier is taken where it was placed)."""

    def __init__(self, instruction, moves, seconds=None):
        self.instruction, self.moves = instruction, moves
        self.names = list(dict.fromkeys([m for mv in moves for m in mv]))
        self.movers = [o for o, _ in moves]
        self.seconds = seconds or 6. + 10. * len(moves)

    def objects(self, sim_utils, RigidObjectCfg, nucleus, lab_nucleus):
        solid = sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                                                 max_angular_velocity=1000., max_linear_velocity=1000., max_depenetration_velocity=5.)
        fixed = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
        out = {}
        for k, n in enumerate(self.names):
            o = OBJECTS[n]
            props = fixed if o.get('fixed') else solid
            if 'cuboid' in o:
                spawn = sim_utils.CuboidCfg(size=o['cuboid'], rigid_props=props, collision_props=sim_utils.CollisionPropertiesCfg(),
                                            mass_props=sim_utils.MassPropertiesCfg(mass=1.),
                                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.3, 0.6)))
            else:
                spawn = sim_utils.UsdFileCfg(usd_path=o['usd'].replace('N/', nucleus + '/', 1) if o['usd'].startswith('N/') else o['usd'].replace('L/', lab_nucleus + '/', 1),
                                             rigid_props=props, scale=(1., 1., 1.), semantic_tags=[('class', n)])
            out[n] = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object_' + n, spawn=spawn,
                                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, -0.9 + 0.2 * k, 0.3), rot=tuple(o.get('quat', FLAT))))
        return out

    def layout(self, rng):
        """The episode's object poses (position, quaternion w x y z; and each one's yaw) and the script's small jitters."""
        lay, yaws = {}, {}
        left = [n for n in self.names if n in self.movers and n not in [t for _, t in self.moves if False]]
        right = [n for n in self.names if n not in self.movers]
        xs = lambda k: [(0.42, 0.56)] if k == 1 else [(0.37, 0.44), (0.54, 0.60)]                 # noqa: E731
        for names, ys in ((left, (-0.32, -0.21)), (right, (0.27, 0.33))):
            for n, (x0, x1) in zip(names, xs(len(names))):
                o = OBJECTS[n]
                if o.get('fixed'):
                    x0, x1 = (0.46, 0.54) if len(names) == 1 else (x0, x1)
                yaw = rng.uniform(*o['yaw']) if 'yaw' in o else 0.
                yaws[n] = yaw
                lay[n] = (np.array([rng.uniform(x0, x1), rng.uniform(*ys), o['z0']]), quat_mul(quat_yaw(yaw), np.asarray(o.get('quat', FLAT))))
        lay.update(yaws=yaws, height=HEIGHT + rng.uniform(-0.01, 0.01), speed=SPEED,
                   via=np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.]), drop=rng.uniform(-0.01, 0.01, 2))
        lay['via'][2] = rng.uniform(0., LIFT)                    # (the carry rises over the table's middle, then comes down to the target: user, 2026-11-24)
        lay['speed'] = SPEED * rng.uniform(*SPEEDS)
        return lay

    def script(self, pose, lay):
        """Way points (x, y, z, gripper, tolerance m, steps to wait, the hand's closing direction (angle, period) or None)."""
        h, out, placed = lay['height'], [], {}
        for obj, target in self.moves:
            o, tg = OBJECTS[obj], OBJECTS[target]
            c = pose[obj][0]
            if target in placed:                                          # (a cube stacked earlier: where it was put)
                txy, surf = placed[target][:2], placed[target][2] + tg['top']
                rel = surf + 0.005
            else:
                txy = pose[target][0][:2]
                surf, rel = (tg['surface'], tg['release']) if tg.get('fixed') else (pose[target][0][2] - tg['z0'] + tg['top'],) * 2
                rel = rel + (0. if tg.get('fixed') else 0.005)
            d = txy + (lay['drop'] if tg.get('fixed') else 0.)
            same = [k for k, (_, t2) in enumerate(self.moves) if t2 == target]                # (several objects into one
            if len(same) > 1:                                                                 # container: side by side)
                d = d + np.array([(-0.045, 0.045)[same.index(self.moves.index((obj, target)))], 0.])
            thin = None if o['thin'] is None else (lay['yaws'][obj] + o['thin'][0], o['thin'][1])
            g, zp = o['grasp'], rel + o['grasp']
            mid = np.array([(c[0] + d[0]) / 2, 0., h]) + lay['via']
            out += [(c[0], c[1], h, 1, 0.02, 0, thin), (c[0], c[1], g, 1, 0.006, 4, thin), (c[0], c[1], g, -1, 0.02, 12, thin),
                    (c[0], c[1], h, -1, 0.03, 0, thin), (mid[0], mid[1], mid[2], -1, 0.04, 0, thin), (d[0], d[1], h, -1, 0.02, 0, thin),
                    (d[0], d[1], zp, -1, 0.008, 4, thin), (d[0], d[1], zp, 1, 0.02, 10, thin), (d[0], d[1], h, 1, 0.03, 0, thin)]
            placed[obj] = np.array([d[0], d[1], surf])
        return out

    def success(self, pose):
        for obj, target in self.moves:
            c, t, tg = pose[obj][0], pose[target][0], OBJECTS[target]
            tol = tg.get('tol', (0.025, 0.025))
            top = (tg['surface'] if tg.get('fixed') else t[2] - tg['z0'] + tg['top'])
            if not (abs(c[0] - t[0]) < tol[0] and abs(c[1] - t[1]) < tol[1] and top - 0.02 < c[2] - OBJECTS[obj]['z0'] < top + 0.05):
                return False
        return True


# The cabinet (Isaac Lab's drawer task's Sektion cabinet at half size) on the right of the table, sideways: its front
# faces the table's middle (-y) and the table camera sees it. It stands near the robot (x = 0.38) and the cabinet tasks
# start with the hand further out (ARM_START_OUT): the hand passes the table's middle on the outer side and the forearm
# then rests on the inner side while it works, so an obstacle in the middle is not under the arm (with the cabinet at
# x = 0.50 and the usual start every obstacle scene of open_drawer that needed a detour ended in contact; 2026-11-24).
# Measured in the scene; its own frame: u along the front, w its depth (front plane at w = front, the room before it at
# smaller w). CAB_AT: the world direction of +w; DOOR: the door of the two door tasks (-1 left, +1 right). The door
# tasks' scripts work without obstacles but are not solved around one yet (not in MAIN).
# Its joints have no spring (stiffness 0), only damping: a drawer or door stays where it is left.
CAB_AT, DOOR = np.radians(90.), -1
CAB = dict(pos=(0.38, 0.47, 0.20), front=-0.162, handle_z=0.363, panel_z=0.36, hinge=(0.188, -0.158), door_z=0.17, knob_r=0.1755, knob_z=0.2275)
DOOR_JOINT = 'door_right_joint' if DOOR > 0 else 'door_left_joint'
ARM_START_OUT = np.array([-0.3552, 0.3679, -0.0451, -1.7875, 0.0389, 2.2089, 0.844, 0.04, 0.04])     # (the tool point at x 0.60, y -0.25)
TRAVEL_CAB = 0.36                      # m: the tool point's height on the way to the cabinet's drawer
LYING = (np.pi / 2, np.pi, 'tilt')      # the hand lying flat, its fingers closing vertically (turn(): pointing along +y; + a yaw)


def cab(u, w):
    """A point of the cabinet's frame in the world (x, y)."""
    c, s = np.cos(CAB_AT), np.sin(CAB_AT)
    return CAB['pos'][0] + w * c + u * s, CAB['pos'][1] + w * s - u * c


def facing(th=0.):
    """The flat hand pointing at the cabinet's front, turned by th with the door."""
    return LYING + (DOOR * th - np.pi / 2 + CAB_AT,)


def via(start, plan, lay):
    """The plan with a first way point at the middle of the reach from the start, a little to the side and higher (the
    episode's `reach`): the reaches differ between episodes instead of all being the same straight line."""
    a, b = np.asarray(start, float), np.array(plan[0][:3])
    d = (b - a)[:2] / np.linalg.norm((b - a)[:2])
    mid = (a + b) / 2 + lay['reach'][0] * np.array([-d[1], d[0], 0.]) + [0., 0., lay['reach'][1]]
    return [(mid[0], mid[1], mid[2], plan[0][3], 0.04, 0, plan[0][6])] + plan


class Cabinet:
    """kind 'close_drawer' (the top drawer starts open: pushed shut with the closed gripper, beside its handle),
    'open_drawer' (pulled open by its handle), 'close_door' (the door starts open: pushed shut along its arc) or
    'open_door' (pulled open by its knob)."""
    names, arm_start = [], ARM_START_OUT

    def __init__(self, kind, instruction):
        self.kind, self.instruction, self.seconds = kind, instruction, 14.

    def objects(self, sim_utils, RigidObjectCfg, nucleus, lab_nucleus):
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        return dict(cabinet=ArticulationCfg(
            prim_path='{ENV_REGEX_NS}/Cabinet',
            spawn=sim_utils.UsdFileCfg(usd_path=f'{nucleus}/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd', scale=(0.5, 0.5, 0.5)),
            init_state=ArticulationCfg.InitialStateCfg(pos=CAB['pos'], rot=(float(np.cos((np.pi + CAB_AT) / 2)), 0., 0., float(np.sin((np.pi + CAB_AT) / 2))),
                                                       joint_pos={'door_left_joint': 0., 'door_right_joint': 0., 'drawer_bottom_joint': 0., 'drawer_top_joint': 0.}),
            actuators={'drawers': ImplicitActuatorCfg(joint_names_expr=['drawer_top_joint', 'drawer_bottom_joint'], effort_limit_sim=87., stiffness=0., damping=8.),
                       'doors': ImplicitActuatorCfg(joint_names_expr=['door_left_joint', 'door_right_joint'], effort_limit_sim=87., stiffness=0., damping=1.5)}))

    def layout(self, rng):
        amount = dict(close_drawer=(0.15, 0.22), close_door=(0.9, 1.2), open_drawer=(0.14, 0.18), open_door=(0.85, 1.0))[self.kind]   # (open_*: how far it is pulled)
        lay = dict(open=rng.uniform(*amount), side=rng.choice([-1., 1.]), jitter=rng.uniform(-0.01, 0.01, 2))
        lay.update(speed=SPEED * rng.uniform(*SPEEDS), reach=(rng.uniform(-REACH[0], REACH[0]), rng.uniform(0., REACH[1])))
        return lay

    def init(self, run):
        """The cabinet's joints at the episodes' start (written into the simulation)."""
        torch = run.torch
        box = run.scene['cabinet']
        q = torch.zeros(run.n, 4, device=run.dev)
        j = box.data.joint_names.index(DOOR_JOINT if 'door' in self.kind else 'drawer_top_joint')
        for i in range(run.n):
            q[i, j] = dict(close_drawer=1., close_door=float(DOOR), open_drawer=0., open_door=0.)[self.kind] * run.lay[i]['open']
        box.write_joint_state_to_sim(q, torch.zeros_like(q))
        box.set_joint_position_target(q)

    def script(self, pose, lay):
        return via(START_TCP_OUT, self.plan(pose, lay), lay)

    def plan(self, pose, lay):
        front, j = CAB['front'], lay['jitter'][0]
        if self.kind == 'close_drawer':                                # its front panel pushed with the closed gripper, beside the handle
            u, z, w0 = 0.10 * lay['side'] + j, CAB['panel_z'], front - lay['open']
            return [(*cab(u, w0 - 0.08), TRAVEL_CAB, -1, 0.03, 0, None), (*cab(u, w0 - 0.08), z, -1, 0.015, 0, None), (*cab(u, front - 0.012), z, -1, 0.01, 2, None),
                    (*cab(u, front - 0.10), z, -1, 0.03, 0, None)]
        if self.kind == 'open_drawer':                                 # the handle bar held from the front, the fingers above and below it
            u, w, z, f = 0.5 * j, front - 0.0135, CAB['handle_z'], facing()
            return [(*cab(u, w - 0.11), z, 1, 0.02, 0, f), (*cab(u, w), z, 1, 0.006, 2, f), (*cab(u, w), z, -1, 0.02, 12, f),
                    (*cab(u, w - lay['open']), z, -1, 0.012, 2, f), (*cab(u, w - lay['open']), z, 1, 0.02, 8, f), (*cab(u, w - lay['open'] - 0.09), z, 1, 0.03, 0, f)]
        # the door: its hinge at u = DOOR * hu, closed toward the cabinet's middle, opening to the front (angle th > 0)
        hu, hw = CAB['hinge']
        point = lambda th, off, r: cab(DOOR * (hu - r * np.cos(th) + off * np.sin(th)), hw - r * np.sin(th) - off * np.cos(th))       # noqa: E731
        if self.kind == 'close_door':                                  # pushed shut along its arc with the closed fingers
            th0, z, r = lay['open'], CAB['door_z'], 0.14
            out = [(*point(th0, 0.07, r), z, -1, 0.03, 0, facing())]
            out += [(*point(th, 0.015, r), z, -1, 0.02, 0, facing()) for th in np.arange(th0, 0.05, -0.2)]
            end = point(0., 0.008, r)
            out += [(*end, z, -1, 0.005, 2, facing())]                 # (the last push right up to the closed door)
            return out + [(*cab(DOOR * (hu - r), hw - 0.008 - 0.10), z, -1, 0.03, 0, facing())]
        # open_door: its knob held, pulled along the arc, the hand turning with the door
        z, r, off = CAB['knob_z'], CAB['knob_r'], 0.0175
        out = [(*point(0., 0.11, r), z, 1, 0.02, 0, facing()), (*point(0., off, r), z, 1, 0.006, 2, facing()), (*point(0., off, r), z, -1, 0.02, 12, facing())]
        arc = list(np.arange(0.15, lay['open'], 0.15)) + [lay['open']]
        out += [(*point(th, off, r), z, -1, 0.015, 0, facing(th)) for th in arc]
        return out + [(*point(arc[-1], off, r), z, 1, 0.03, 8, facing(arc[-1])), (*point(arc[-1], 0.10, r), z, 1, 0.03, 0, facing(arc[-1]))]

    def success(self, pose):
        c = pose['cabinet']
        return bool(dict(close_drawer=c['drawer_top_joint'] < 0.03, close_door=abs(c[DOOR_JOINT]) < 0.08, open_drawer=c['drawer_top_joint'] > 0.11,
                         open_door=abs(c[DOOR_JOINT]) > 0.7)[self.kind])


class Button:
    """Turn on the stove: a low stove on the right of the table, its button at one end and its burner at the other. The
    button pressed with the closed gripper lights the burner (the dark burner disc is swapped for a glowing one), which
    stays lit: the success."""
    names = ['stove', 'button', 'burner_off', 'burner_on']
    instruction, seconds = 'turn on the stove', 10.
    BUTTON, BURNER, AWAY = np.array([-0.065, 0., 0.04]), np.array([0.04, 0., 0.033]), np.array([0.5, 1.6, 0.05])   # (from the stove's middle on the table; the unseen disc)

    def objects(self, sim_utils, RigidObjectCfg, nucleus, lab_nucleus):
        fixed = dict(rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                     collision_props=sim_utils.CollisionPropertiesCfg(), mass_props=sim_utils.MassPropertiesCfg(mass=0.2))
        paint = lambda c, glow=(0., 0., 0.): sim_utils.PreviewSurfaceCfg(diffuse_color=c, emissive_color=glow)       # noqa: E731
        shapes = dict(stove=sim_utils.CuboidCfg(size=(0.21, 0.13, 0.03), visual_material=paint((0.75, 0.75, 0.78)), **fixed),
                      button=sim_utils.CylinderCfg(radius=0.02, height=0.02, visual_material=paint((0.1, 0.25, 0.9)), **fixed),
                      burner_off=sim_utils.CylinderCfg(radius=0.045, height=0.006, visual_material=paint((0.08, 0.08, 0.08)), **fixed),
                      burner_on=sim_utils.CylinderCfg(radius=0.045, height=0.006, visual_material=paint((1., 0.25, 0.02), (6., 1.2, 0.1)), **fixed))
        return {k: RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object_' + k, spawn=s, init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 1.2 + 0.2 * i, 0.3)))
                for i, (k, s) in enumerate(shapes.items())}

    def layout(self, rng):
        c = np.array([rng.uniform(0.46, 0.56), rng.uniform(0.24, 0.32), 0.])
        return dict(stove=(c + [0., 0., 0.015], FLAT), button=(c + self.BUTTON, FLAT), burner_off=(c + self.BURNER, FLAT), burner_on=(self.AWAY, FLAT),
                    height=HEIGHT + rng.uniform(-0.01, 0.01), speed=SPEED * rng.uniform(*SPEEDS),
                    reach=(rng.uniform(-REACH[0], REACH[0]), rng.uniform(0., REACH[1])))

    def script(self, pose, lay):
        b, h = pose['button'][0], lay['height']
        return via(START_TCP, [(b[0], b[1], h, -1, 0.02, 0, None), (b[0], b[1], b[2] + 0.016, -1, 0.008, 6, None), (b[0], b[1], h, -1, 0.03, 0, None)], lay)

    def pressed(self, pose, ee):
        b = pose['button'][0]
        return bool(np.linalg.norm(ee[:2] - b[:2]) < 0.02 and ee[2] < b[2] + 0.025)

    def light(self, run, i):
        """The burner of environment i lit: the glowing disc where the dark one was."""
        torch = run.torch
        where = run.poses(i)['burner_off'][0]
        for name, at in (('burner_on', where), ('burner_off', self.AWAY)):
            pose = torch.tensor(np.r_[at, FLAT][None], dtype=torch.float32, device=run.dev)
            pose[:, :3] += run.origin[i]
            run.scene[name].write_root_pose_to_sim(pose, env_ids=torch.tensor([i], device=run.dev))

    def success(self, pose):
        return bool(pose['latch'])


TASKS = dict(
    can_tray=Task('put the soup can in the tray', [('can', 'tray')]),
    beaker_bowl=Task('put the beaker in the bowl', [('beaker', 'bowl')]),
    truck_crate=Task('put the toy truck in the crate', [('truck', 'crate')]),
    beaker_platform=Task('put the beaker on the platform', [('beaker', 'platform')]),
    cube_bowl=Task('put the red cube in the bowl', [('red', 'bowl')]),
    stack_two=Task('stack the red cube on the green cube', [('red', 'green')]),
    stack_three=Task('stack the red cube on the green cube and the yellow cube on the red cube', [('red', 'green'), ('yellow', 'red')]),
    can_platform=Task('put the soup can on the platform', [('can', 'platform')]),
    can_beaker_tray=Task('put the soup can and the beaker in the tray', [('can', 'tray'), ('beaker', 'tray')]),
    truck_tray=Task('put the toy truck in the tray', [('truck', 'tray')]),
    close_drawer=Cabinet('close_drawer', 'close the drawer'),
    close_door=Cabinet('close_door', 'close the cabinet door'),
    open_door=Cabinet('open_door', 'open the cabinet door'),
    open_drawer=Cabinet('open_drawer', 'open the drawer'),
    stove_on=Button(),
)
MAIN = ['can_tray', 'beaker_bowl', 'truck_crate', 'cube_bowl', 'stack_two', 'open_drawer', 'close_drawer', 'stove_on']   # (the benchmark's tasks, 2026-11-24)


def make(task, num_envs, image=84, obstacle=True):
    """Isaac Lab's stacking environment with the task's objects instead of the cubes (their terms removed), a wider table
    camera (the whole table in view), and our obstacle (a fixed capsule, parked away) with a contact sensor on it."""
    import gymnasium as gym
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    cfg = parse_env_cfg(STACK, device='cuda:0', num_envs=num_envs)
    for k in (1, 2, 3):
        setattr(cfg.scene, f'cube_{k}', None)
        setattr(cfg.terminations, f'cube_{k}_dropping', None)
    cfg.terminations.success = cfg.terminations.time_out = None
    cfg.observations.subtask_terms = None
    for term in ('object', 'cube_positions', 'cube_orientations'):
        setattr(cfg.observations.policy, term, None)
    cfg.events.randomize_cube_positions = None
    for name, obj in TASKS[task].objects(sim_utils, RigidObjectCfg, ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR).items():
        setattr(cfg.scene, name, obj)
    for cam in (cfg.scene.table_cam, cfg.scene.wrist_cam):
        cam.height = cam.width = image
        cam.data_types = ['rgb']
    cfg.scene.table_cam.spawn.focal_length = 13.                # (24 in the stacking task: +- 22 cm of the table at its middle)
    if obstacle:                                               # (fixed sizes: a body's shape cannot change between episodes)
        for k, (r, hl) in enumerate(OBSTACLES):
            ghost = (r, hl) == GHOST
            setattr(cfg.scene, f'obstacle_{k}', RigidObjectCfg(
                prim_path='{ENV_REGEX_NS}/Obstacle' + str(k),
                spawn=sim_utils.CapsuleCfg(radius=r, height=2 * hl, axis='X', 
                                           rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=not ghost, disable_gravity=True, linear_damping=0., angular_damping=0.),
                                           mass_props=sim_utils.MassPropertiesCfg(mass=0.1) if ghost else None,
                                           collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=not ghost), activate_contact_sensors=not ghost,
                                           visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1))),      # (the unused capsules wait under the floor: beside the robot the wrist camera saw them)
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.4 * k - 1.0, -3.0))))
            if not ghost:
                setattr(cfg.scene, f'touch_{k}', ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Obstacle' + str(k), history_length=6,
                                                                   filter_prim_paths_expr=ROBOT_BODIES))   # (scored: the robot's bodies only)
    env = gym.make(STACK, cfg=cfg)
    env.reset()
    return env


def turn(quat0, thin):
    """The hand's start orientation (w x y z; pointing down) turned about the vertical so that its fingers' closing
    direction (its y axis) lies along the angle thin[0], up to the symmetry thin[1]; the smallest such turn."""
    if thin is None:
        return np.asarray(quat0, float)
    if len(thin) >= 3:                       # (..., 'tilt'[, yaw]): then tipped over to point along +y (turned by yaw about the vertical), its fingers closing vertically
        q = quat_mul(UPRIGHT, turn(quat0, thin[:2]))
        return quat_mul(quat_yaw(thin[3]), q) if len(thin) > 3 else q
    w, x, y, z = quat0
    ydir = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z)])           # the hand's y axis in the world (x, y)
    d = thin[0] - np.arctan2(ydir[1], ydir[0])
    d = (d + thin[1] / 2) % thin[1] - thin[1] / 2
    return quat_mul(quat_yaw(d), np.asarray(quat0, float))


class Runner:
    """The environments' episodes in step: each one's layout from its seed, the scripted expert, the record."""

    def __init__(self, env, task):
        import torch
        self.torch, self.env, self.u, self.task = torch, env, env.unwrapped, TASKS[task]
        self.scene, self.dev, self.n = self.u.scene, self.u.device, self.u.num_envs
        self.robot = self.scene['robot']
        self.origin = self.scene.env_origins
        self.names = list(self.task.names)

    def poses(self, i):
        out = {}
        for k in self.names:
            d = self.scene[k].data
            out[k] = ((d.root_pos_w[i] - self.origin[i]).cpu().numpy(), d.root_quat_w[i].cpu().numpy())
        if 'cabinet' in self.scene.keys():
            cab = self.scene['cabinet']
            out['cabinet'] = dict(zip(cab.data.joint_names, cab.data.joint_pos[i].cpu().numpy().tolist()))
        out['latch'] = bool(getattr(self, 'latch', [False] * self.n)[i])
        return out

    def note(self, obs):
        """Events that count when they happen (a button pressed), kept until the episode's end."""
        if hasattr(self.task, 'pressed'):
            ee = obs['policy']['eef_pos'].cpu().numpy()
            for i in range(self.n):
                if not self.latch[i] and self.task.pressed(self.poses(i), ee[i]):
                    self.latch[i] = True
                    self.task.light(self, i)

    def start(self, seeds):
        """Every environment at its seed's layout (objects and arm joints written into the simulation)."""
        torch = self.torch
        self.env.reset()
        self.lay = [self.task.layout(np.random.RandomState(s)) for s in seeds]
        for k in self.names:
            pose = torch.tensor(np.array([np.r_[self.lay[i][k][0], self.lay[i][k][1]] for i in range(self.n)]), dtype=torch.float32, device=self.dev)
            pose[:, :3] += self.origin
            self.scene[k].write_root_pose_to_sim(pose)
            self.scene[k].write_root_velocity_to_sim(torch.zeros(self.n, 6, device=self.dev))
        self.latch = [False] * self.n
        if hasattr(self.task, 'init'):
            self.task.init(self)
        q0 = getattr(self.task, 'arm_start', ARM_START)
        q = torch.tensor(np.array([q0 + np.r_[np.random.RandomState(s + 7).uniform(-0.02, 0.02, 7), 0., 0.] for s in seeds]),
                         dtype=torch.float32, device=self.dev)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)
        self.hold = torch.zeros(self.n, 7, device=self.dev)
        self.hold[:, 6] = 1.
        for _ in range(8):                                       # (the objects settle; the cameras show the new scene)
            obs, *_ = self.env.step(self.hold)
        self.quat0 = obs['policy']['eef_quat'].clone()
        return obs

    def scripted(self, seeds, film=0):
        """One episode per environment with the scripted expert; rows per environment and success."""
        torch = self.torch
        from isaaclab.utils.math import quat_mul as tq_mul, quat_conjugate, axis_angle_from_quat
        obs = self.start(seeds)
        plans = [self.task.script(self.poses(i), self.lay[i]) for i in range(self.n)]
        at, wait, done = [0] * self.n, [0] * self.n, [False] * self.n
        quat0 = self.quat0.cpu().numpy()
        want, spent, turned = quat0.copy(), [0] * self.n, np.zeros(self.n)
        rows, frames = [[] for _ in range(self.n)], []
        for _ in range(int(self.task.seconds / self.u.step_dt)):
            ee = obs['policy']['eef_pos'].cpu().numpy()
            act = np.zeros((self.n, 7))
            for i in range(self.n):
                if done[i]:
                    act[i, 6] = plans[i][-1][3]
                    continue
                x, y, z, grip, tol, dwell, thin = plans[i][at[i]]
                want[i] = turn(quat0[i], thin)
                err = np.array([x, y, z]) - ee[i]
                amax = self.lay[i]['speed'] / MOVE
                step = 1.5 * err
                norm = np.linalg.norm(step)
                act[i, :3] = step if norm <= amax else step * amax / norm
                act[i, 6] = grip
                spent[i] += 1
                if (np.linalg.norm(err) < tol and turned[i] < 0.12) or spent[i] > STUCK:   # (a push against a stop never arrives: on after STUCK steps)
                    wait[i] += 1
                    if wait[i] > dwell:
                        at[i], wait[i], spent[i] = at[i] + 1, 0, 0
                        done[i] = at[i] >= len(plans[i])
            a = torch.tensor(act, dtype=torch.float32, device=self.dev)
            dq = tq_mul(torch.tensor(want, dtype=torch.float32, device=self.dev), quat_conjugate(obs['policy']['eef_quat']))   # (the hand's rotation)
            a[:, 3:6] = torch.clamp(1.5 * axis_angle_from_quat(dq), -0.2, 0.2)
            turned = axis_angle_from_quat(dq).norm(dim=1).cpu().numpy()          # (how far the hand still is from its orientation)
            for i in range(self.n):
                o = obs['policy']
                rows[i].append(dict(eef_pos=o['eef_pos'][i].cpu().numpy(), eef_quat=o['eef_quat'][i].cpu().numpy(),
                                    gripper_pos=o['gripper_pos'][i].cpu().numpy(), joints=self.robot.data.joint_pos[i].cpu().numpy(),
                                    table_cam=o['table_cam'][i].cpu().numpy(), wrist_cam=o['wrist_cam'][i].cpu().numpy(),
                                    objects=np.concatenate([np.r_[self.poses(i)[k][0], self.poses(i)[k][1]] for k in self.names] + [np.zeros(0)]),
                                    fixture=np.array(list(self.poses(i).get('cabinet', {}).values()), float), action=act[i].copy()))
                rows[i][-1]['action'][3:6] = a[i, 3:6].cpu().numpy()
            if film:
                frames.append(np.concatenate([np.concatenate([obs['policy']['table_cam'][i].cpu().numpy(), obs['policy']['wrist_cam'][i].cpu().numpy()], 1)
                                              for i in range(min(film, self.n))], 0))
            obs, *_ = self.env.step(a)
            self.note(obs)
            if all(done):
                break
        for _ in range(6):
            obs, *_ = self.env.step(self.hold)
        ok = [bool(done[i] and self.task.success(self.poses(i))) for i in range(self.n)]
        if 'cabinet' in self.scene.keys():
            print('cabinet joints at the end:', [{k: round(v, 2) for k, v in self.poses(i)['cabinet'].items() if abs(v) > 0.005} for i in range(self.n)], 'finished:', done, flush=True)
        return rows, ok, frames


def axis_quat(axis):
    """The rotation (w x y z) taking the capsule's own axis (x) to `axis`."""
    x, a = np.array([1., 0., 0.]), np.asarray(axis, float) / np.linalg.norm(axis)
    v, c = np.cross(x, a), float(x @ a)
    if np.linalg.norm(v) < 1e-9:
        return np.array([1., 0., 0., 0.]) if c > 0 else np.array([0., 0., 0., 1.])
    q = np.r_[1. + c, v]
    return q / np.linalg.norm(q)


def verify(run, scene, planner, film):
    """One obstacle scene with the scripted expert and the motion planner (hacs sim _mp-server): the script's
    way points as usual; before a move the planner is asked whether the hand's straight way is clear of the obstacle, and
    if not its joint path around it is followed (joint position and velocity targets, every physics step), then the script
    goes on. Returns dict(success, contact, detours, ...) and the camera frames."""
    torch = run.torch
    from isaaclab.utils.math import quat_mul as tq_mul, quat_conjugate, axis_angle_from_quat
    u, scene_, robot, dev = run.u, run.scene, run.robot, run.dev
    obs = run.start([scene['seed']])
    k = OBSTACLES.index((scene['r'], scene['hl']))
    c, ax = np.array(scene['centre']), np.array(scene['axis'])
    pose = torch.tensor(np.r_[c, axis_quat(ax)][None], dtype=torch.float32, device=dev)
    pose[:, :3] += run.origin
    scene_[f'obstacle_{k}'].write_root_pose_to_sim(pose)
    for _ in range(3):
        obs, *_ = run.env.step(run.hold)
    arm = robot.find_joints('panda_joint.*')[0]
    hand_id = robot.find_bodies('panda_hand')[0][0]
    a_, b_ = (c - scene['hl'] * ax).tolist(), (c + scene['hl'] * ax).tolist()
    plan = run.task.script(run.poses(0), run.lay[0])
    at, wait, asked, grip, spent, turned = 0, 0, -1, 1., 0, 0.
    quat0 = run.quat0[0].cpu().numpy()
    frames, contact, detours, log, speed = [], False, 0, [], 0.

    def touched():
        return bool(float(scene_[f'touch_{k}'].data.net_forces_w.abs().sum()) > 0.)

    def frame(o, note=''):
        if film:
            frames.append((np.concatenate([o['policy']['table_cam'][0].cpu().numpy(), o['policy']['wrist_cam'][0].cpu().numpy()], 1), note))
    steps = int(run.task.seconds * 2 / u.step_dt)
    for _ in range(steps):
        if at >= len(plan):
            break
        x, y, z, g, tol, dwell, thin = plan[at]
        want = torch.tensor(turn(quat0, thin)[None], dtype=torch.float32, device=dev)
        ee = obs['policy']['eef_pos'][0].cpu().numpy()
        err = np.array([x, y, z]) - ee
        if asked != at and np.linalg.norm(err) > 0.05:
            asked = at
            hp = (robot.data.body_pos_w[0, hand_id] - run.origin[0]).cpu().numpy()
            q = robot.data.joint_pos[0].cpu().numpy()
            later = []                                             # (the next way points with the same gripper state, the same height or above)
            for w in plan[at + 1:]:
                if w[3] != g or w[2] < min(z, run.lay[0].get('height', z)) - 1e-6:      # (down from the carry's high middle to the travel height still counts)
                    break
                later.append((hp + np.array(w[:3]) - ee).tolist())
            planner.send(('move', dict(q=q[:7].tolist(), fingers=q[7:9].tolist(), hand_p=hp.tolist(), goal_p=(hp + err).tolist(), more=later,
                                       a=a_, b=b_, r=scene['r'])))
            d = planner.recv()
            log.append(dict(way_point=at, sent=d['sent'], conflict_m=d.get('conflict_m'), planner=d.get('planner'), error=d.get('error'), goal=d.get('goal'), short=d.get('short')))
            if d['sent'] == 'detour':
                detours += 1
                path, dt = torch.tensor(np.array(d['path']), dtype=torch.float32, device=dev), d['dt']
                T, t, n = (len(path) - 1) * dt, 0., 0
                while t < T:
                    s = min(t / dt, len(path) - 1)
                    i = min(int(s), len(path) - 2)
                    qd = path[i] + (s - i) * (path[i + 1] - path[i])
                    robot.set_joint_position_target(qd[None], joint_ids=arm)
                    robot.set_joint_velocity_target(((path[i + 1] - path[i]) / dt)[None], joint_ids=arm)
                    scene_.write_data_to_sim()
                    u.sim.step(render=False)
                    scene_.update(dt=u.physics_dt)
                    contact = contact or touched()
                    speed = max(speed, float(robot.data.joint_vel[0, arm].abs().max()))
                    t, n = t + u.physics_dt, n + 1
                    if film and n % 5 == 0:
                        u.sim.render()
                        frame(dict(policy=u.observation_manager.compute()['policy']), 'detour')
                robot.set_joint_velocity_target(torch.zeros(1, 7, device=dev), joint_ids=arm)
                hold = run.hold.clone()
                hold[0, 6] = grip
                obs, *_ = run.env.step(hold)
                at, asked = at + d.get('goal', 0), at + d.get('goal', 0)          # (the way point the path went to)
                continue
        act = np.zeros(7)
        amax = run.lay[0]['speed'] / MOVE
        step = 1.5 * err
        norm = np.linalg.norm(step)
        act[:3] = step if norm <= amax else step * amax / norm
        act[6] = grip = g
        spent += 1
        if (np.linalg.norm(err) < tol and turned < 0.12) or spent > STUCK:
            wait += 1
            if wait > dwell:
                at, wait, spent = at + 1, 0, 0
        a = torch.tensor(act[None], dtype=torch.float32, device=dev)
        dq = axis_angle_from_quat(tq_mul(want, quat_conjugate(obs['policy']['eef_quat'])))
        a[:, 3:6] = torch.clamp(1.5 * dq, -0.2, 0.2)
        turned = float(dq.norm())
        frame(obs)
        obs, *_ = run.env.step(a)
        run.note(obs)
        contact = contact or touched()
    for _ in range(6):
        obs, *_ = run.env.step(run.hold)
    frame(obs)
    park = torch.tensor([[0.5, 0.4 * k - 1.0, -3.0, 1., 0., 0., 0.]], dtype=torch.float32, device=dev)
    park[:, :3] += run.origin
    scene_[f'obstacle_{k}'].write_root_pose_to_sim(park)
    ok = bool(at >= len(plan) and run.task.success(run.poses(0)))
    return dict(scene=scene['id'], seed=scene['seed'], success=ok, contact=contact, detours=detours, r_cm=100 * scene['r'], half_length_cm=100 * scene['hl'],
                peak_joint_speed_rad_s=round(speed, 2), log=log), frames


def end_with(pid):
    """Ends this process when process `pid` (the environment process that started this simulator, HACS_ISAAC_PARENT) is
    gone. Isaac Sim does not end on SIGTERM, and a simulator whose client died before it connected waits in accept() for
    ever: after an interrupted evaluation such simulators kept their GPU memory (2026-12-11). Checked every 2 s."""
    import threading

    def watch():
        while True:
            time.sleep(2.)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                os._exit(3)
            except OSError:                                   # (the process exists under another user: nothing to conclude)
                return
    threading.Thread(target=watch, daemon=True).start()


def serve(run, address):
    """The simulator as a server for hacs/sim/isaac_env.py IsaacEnvironment (our Environment interface, in our own Python):
    one environment, requests over multiprocessing.connection (AF_UNIX), replies in plain Python values.
      ('reset', dict(seed, obstacle: None or dict(centre, axis, r, hl))): the layout of that seed, the obstacle in place
      ('native', action (7,)): one of Isaac Lab's own steps (its relative inverse kinematics and joint motors, 1/20 s)
      ('joint', dict(q, dq)): one physics step of the arm's own motors toward joint positions and velocities
      ('torque', tau (7,)): one physics step with the arm's motors off and these joint torques
      ('grip', +1 open | -1 close): the gripper's command for the joint / torque steps
    each answered with the state: dict(q (9,), dq (9,), hand_speed, touch (the obstacle touched in the last physics
    steps), success (the task's test now; a carried object counts once the fingers are open again)).
      ('obs', None): the policy's inputs now (cameras rendered if the last step was a physics step)
      ('dynamics', None): the arm's mass matrix (7, 7) and bias torques; ('bodies', None): the robot's body poses and
      the obstacle's; ('close', None)."""
    from multiprocessing.connection import Listener
    from isaaclab.utils.math import quat_apply
    torch = run.torch
    u, scene, robot, dev = run.u, run.scene, run.robot, run.dev
    arm, fing = robot.find_joints('panda_joint.*')[0], robot.find_joints('panda_finger.*')[0]
    hand_id = robot.find_bodies('panda_hand')[0][0]
    gains = (robot.data.joint_stiffness[:, arm].clone(), robot.data.joint_damping[:, arm].clone())
    st = dict(k=None, obs=None, fresh=False, grip=1., free=False)
    tensor = lambda x: torch.tensor(np.asarray(x, np.float32)[None], device=dev)       # noqa: E731

    def touched():
        if st['k'] is None:
            return False
        if OBSTACLES[st['k']] == GHOST:                         # the ghost ball: its contact is the client's test
            return False                                        # (hacs/sim/isaac_env.py; scene queries report nothing here)
        d = scene[f"touch_{st['k']}"].data                       # (the robot's bodies only: its force matrix)
        f = d.force_matrix_w_history if d.force_matrix_w_history is not None else d.force_matrix_w
        return bool(float(f.abs().sum()) > 0.)

    def motors(on):
        """The arm's own position motors on (their gains) or off (torques move it)."""
        if on == (not st['free']):
            return
        robot.write_joint_stiffness_to_sim(gains[0] if on else torch.zeros_like(gains[0]), joint_ids=arm)
        robot.write_joint_damping_to_sim(gains[1] if on else torch.zeros_like(gains[1]), joint_ids=arm)
        robot.set_joint_effort_target(torch.zeros(1, 7, device=dev), joint_ids=arm)
        st['free'] = not on

    def physics():
        robot.set_joint_position_target(torch.full((1, len(fing)), 0.04 if st['grip'] > 0 else 0., device=dev), joint_ids=fing)
        scene.write_data_to_sim()
        u.sim.step(render=False)
        scene.update(dt=u.physics_dt)
        st['fresh'] = False
        tool = robot.data.body_pos_w[:, hand_id] + quat_apply(robot.data.body_quat_w[:, hand_id], torch.tensor([[0., 0., TOOL]], device=dev)) - run.origin
        run.note(dict(policy=dict(eef_pos=tool)))             # (a button pressed during a joint or torque step counts too)
        return touched()

    def state(touch):
        q, dq = robot.data.joint_pos[0].cpu().numpy(), robot.data.joint_vel[0].cpu().numpy()
        released = not hasattr(run.task, 'moves') or float(np.abs(q[7:9]).sum()) > 0.07
        return dict(q=q.astype(float).tolist(), dq=dq.astype(float).tolist(), hand_speed=float(robot.data.body_lin_vel_w[0, hand_id].norm()),
                    touch=bool(touch), success=bool(released and run.task.success(run.poses(0))))
    listener = Listener(address, family='AF_UNIX', authkey=b'hacs-isaac')
    print('serving', flush=True)
    conn = listener.accept()
    while True:
        cmd, arg = conn.recv()
        if cmd == 'close':
            return
        if cmd == 'reset':
            motors(True)
            obs = run.start([int(arg['seed'])])
            st.update(k=None, grip=1.)
            for j in range(len(OBSTACLES)):                 # (the environment's reset leaves the last episode's capsule where
                away = torch.tensor([[0.5, 0.4 * j - 1.0, -3.0, 1., 0., 0., 0.]], dtype=torch.float32, device=dev)     # it was:
                away[:, :3] += run.origin                                                # every capsule back under the floor)
                scene[f'obstacle_{j}'].write_root_pose_to_sim(away)
                scene[f'obstacle_{j}'].write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))   # (the ball stopped)
            o = arg.get('obstacle')
            if o:
                k = OBSTACLES.index((float(o['r']), float(o['hl'])))
                pose = torch.tensor(np.r_[o['centre'], axis_quat(np.array(o['axis'], float))][None], dtype=torch.float32, device=dev)
                pose[:, :3] += run.origin
                scene[f'obstacle_{k}'].write_root_pose_to_sim(pose)
                st['k'], st['quat'] = k, axis_quat(np.array(o['axis'], float))
            for _ in range(3):
                obs, *_ = run.env.step(run.hold)
            robot.set_joint_velocity_target(torch.zeros(1, robot.num_joints, device=dev))
            st.update(obs=obs, fresh=True)
            conn.send(state(False))
        elif cmd == 'native':
            motors(True)
            robot.set_joint_velocity_target(torch.zeros(1, robot.num_joints, device=dev))
            a = tensor(arg)
            a[0, 6] = st['grip'] = 1. if arg[6] > 0 else -1.
            obs, *_ = run.env.step(a)
            run.note(obs)
            st.update(obs=obs, fresh=True)
            conn.send(state(touched()))
        elif cmd == 'joint':
            motors(True)
            robot.set_joint_position_target(tensor(arg['q']), joint_ids=arm)
            robot.set_joint_velocity_target(tensor(arg['dq']), joint_ids=arm)
            conn.send(state(physics()))
        elif cmd == 'torque':
            motors(False)
            robot.set_joint_effort_target(tensor(arg), joint_ids=arm)
            conn.send(state(physics()))
        elif cmd == 'launch':                                   # the moving ball: placed and given its velocity once (2026-11-26)
            k = st['k']                                         # (the episode's ball, placed by 'reset')
            pose = torch.tensor(np.r_[arg['centre'], st['quat']][None], dtype=torch.float32, device=dev)
            pose[:, :3] += run.origin
            scene[f'obstacle_{k}'].write_root_pose_to_sim(pose)
            scene[f'obstacle_{k}'].write_root_velocity_to_sim(torch.tensor([list(arg['velocity']) + [0., 0., 0.]], dtype=torch.float32, device=dev))
            conn.send('ok')
        elif cmd == 'grip':
            st['grip'] = 1. if arg > 0 else -1.
            conn.send('ok')
        elif cmd == 'obs':
            if not st['fresh']:
                u.sim.render()
                st.update(obs=dict(policy=u.observation_manager.compute()['policy']), fresh=True)
            p = st['obs']['policy']
            cam = p['table_cam'][0].cpu().numpy()
            conn.send(dict(eef_pos=p['eef_pos'][0].cpu().numpy().astype(float).tolist(), eef_quat=p['eef_quat'][0].cpu().numpy().astype(float).tolist(),
                           gripper_pos=p['gripper_pos'][0].cpu().numpy().astype(float).tolist(), table_cam=cam.tobytes(),
                           wrist_cam=p['wrist_cam'][0].cpu().numpy().tobytes(), shape=list(cam.shape), dtype=str(cam.dtype)))
        elif cmd == 'dynamics':
            view = robot.root_physx_view
            M = view.get_generalized_mass_matrices()[0, :7, :7].cpu().numpy()
            # (no gravity term: gravity is off for the robot in this scene, while PhysX's gravity compensation forces are
            # not zero; with them a torque PD holds the arm 0.05 rad off, without them exactly: hacs sim check isaac 8)
            b = view.get_coriolis_and_centrifugal_compensation_forces()[0, :7].cpu().numpy()
            conn.send(dict(M=M.astype(float).tolist(), bias=b.astype(float).tolist()))
        elif cmd == 'load':                                     # the static load the arm's motors hold now: their
            view = robot.root_physx_view                        # joint forces and the joints' accelerations (motors on only)
            conn.send(dict(free=bool(st['free']), force=view.get_dof_projected_joint_forces()[0, :7].cpu().numpy().astype(float).tolist(),
                           acc=robot.data.joint_acc[0, arm].cpu().numpy().astype(float).tolist()))
        elif cmd == 'diag':                                    # (diagnosis: actuator, targets, fingers, objects)
            view, out = robot.root_physx_view, dict(free=st['free'], grip=st['grip'])

            def t_(x):
                return np.asarray(x[0].detach().cpu().numpy(), float).round(5).tolist()
            for name in ('joint_pos', 'joint_vel', 'joint_acc', 'joint_pos_target', 'joint_vel_target', 'joint_effort_target',
                         'applied_torque', 'computed_torque', 'joint_stiffness', 'joint_damping'):
                try:
                    out[name] = t_(getattr(robot.data, name))
                except Exception as error:
                    out[name] = repr(error)[:80]
            for name in ('get_dof_stiffnesses', 'get_dof_dampings', 'get_dof_actuation_forces', 'get_dof_projected_joint_forces',
                         'get_dof_friction_coefficients', 'get_dof_armatures', 'get_dof_max_forces'):
                try:
                    out[name] = t_(getattr(view, name)())
                except Exception as error:
                    out[name] = repr(error)[:80]
            try:
                out['limits'] = np.asarray(robot.data.joint_pos_limits[0].cpu().numpy(), float).round(4).tolist()
            except Exception as error:
                out['limits'] = repr(error)[:80]
            objs = {}
            for name, obj in getattr(scene, 'rigid_objects', {}).items():
                try:
                    objs[name] = dict(pos=(obj.data.root_pos_w[0] - run.origin[0]).cpu().numpy().astype(float).round(4).tolist(),
                                      vel=obj.data.root_lin_vel_w[0].cpu().numpy().astype(float).round(4).tolist(),
                                      mass=float(obj.root_physx_view.get_masses().sum()))
                except Exception as error:
                    objs[name] = repr(error)[:80]
            out['objects'] = objs
            out['hand'] = (robot.data.body_pos_w[0, hand_id] - run.origin[0]).cpu().numpy().astype(float).round(4).tolist()
            conn.send(out)
        elif cmd == 'bodies':
            out = dict(names=list(robot.data.body_names), pos=(robot.data.body_pos_w[0] - run.origin[0]).cpu().numpy().astype(float).tolist(),
                       quat=robot.data.body_quat_w[0].cpu().numpy().astype(float).tolist())
            out['objects'] = {k: np.asarray(v[0], float).tolist() for k, v in run.poses(0).items() if isinstance(v, tuple)}
            out['fixture'] = {k: round(float(v), 4) for k, v in run.poses(0).get('cabinet', {}).items()}
            out['capsules'] = [(scene[f'obstacle_{j}'].data.root_pos_w[0] - run.origin[0]).cpu().numpy().astype(float).tolist() for j in range(len(OBSTACLES))]
            if st['k'] is not None:
                d = scene[f"obstacle_{st['k']}"].data
                out['obstacle'] = dict(pos=(d.root_pos_w[0] - run.origin[0]).cpu().numpy().astype(float).tolist(), quat=d.root_quat_w[0].cpu().numpy().astype(float).tolist(),
                                       r=OBSTACLES[st['k']][0], hl=OBSTACLES[st['k']][1])
            conn.send(out)


def _open_files(want=8192):
    """Isaac Sim's renderer asks for about 2450 open files and creates no GPU device with fewer (the simulator then never
    serves): raise the soft limit to ``want``, or to the hard limit if that is lower. hacs.config runs this process as a
    Slurm step of its own where the caller's hard limit is lower; the step's soft limit is the caller's, raised here."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want if hard == resource.RLIM_INFINITY else min(want, hard), hard))


def main(argv=None):
    try:
        _main(argv)
    except Exception:                                            # (Isaac Sim does not exit by itself after an error)
        import traceback
        traceback.print_exc()
        os._exit(1)


def _main(argv):
    ap = argparse.ArgumentParser(prog='hacs sim _isaac', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', default='can_tray', choices=tuple(TASKS))
    ap.add_argument('--record', type=int, default=8)
    ap.add_argument('--envs', type=int, default=4)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--film', type=int, default=0)
    ap.add_argument('--image', type=int, default=84)
    ap.add_argument('--out', type=Path, default=config.DATA / 'sim' / 'isaac' / 'out')
    ap.add_argument('--serve', default=None, help='serve one environment to hacs/sim/isaac_env.py at this AF_UNIX address')
    ap.add_argument('--verify', type=Path, default=None, help='a scenes file: each scene with the scripted expert + the motion planner '
                    '(MP_SERVER: the address of hacs sim _mp-server); results and videos to <out>/verify_<task>/')
    ap.add_argument('--scenes', default=None, help='with --verify: only these scene ids (comma-separated)')
    ap.add_argument('--shard', default='0/1', help='with --verify: K/N, every N-th scene from the K-th')
    args = ap.parse_args(argv)
    if args.serve and os.environ.get('HACS_ISAAC_PARENT', '0') != '0':       # (before Isaac Sim starts: its start takes a minute)
        end_with(int(os.environ['HACS_ISAAC_PARENT']))
    _open_files()
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True, **(dict(kit_args=f'--portable-root {KIT_ROOT}') if KIT_ROOT else {})).app
    import h5py
    if args.serve:
        serve(Runner(make(args.task, 1, image=args.image), args.task), args.serve)
        os._exit(0)                                              # (os: the module's import; a local 'import os' further down in
                                                                 # main() made this line an UnboundLocalError and the exit code 1, 2026-12-11)
    if args.verify:
        import subprocess
        import tempfile
        from multiprocessing.connection import Client
        from PIL import Image, ImageDraw
        env = make(args.task, 1, image=args.image)
        run = Runner(env, args.task)
        planner = Client(os.environ['MP_SERVER'], family='AF_UNIX', authkey=b'hacs-isaac')
        scenes = json.loads(args.verify.read_text())
        if args.scenes:
            scenes = [s for s in scenes if s['id'] in {int(x) for x in args.scenes.split(',')}]
        k_, n_ = map(int, args.shard.split('/'))
        scenes = scenes[k_::n_]
        out = args.out / f'verify_{args.task}'
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f'results_{k_}of{n_}.jsonl', 'a') as log:
            for sc in scenes:
                res, frames = verify(run, sc, planner, True)
                log.write(json.dumps(res) + '\n')
                log.flush()
                print(json.dumps(res), flush=True)
                with tempfile.TemporaryDirectory() as d:
                    for i, (f, note) in enumerate(frames):
                        im = Image.fromarray(f).resize((f.shape[1] * 2, f.shape[0] * 2), Image.NEAREST)
                        ImageDraw.Draw(im).text((6, 6), f"scene {sc['id']} seed {sc['seed']}  r {100 * sc['r']:.1f} cm  {note}", fill=(255, 0, 0))
                        im.save(f'{d}/{i:05d}.png')
                    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '20', '-i', f'{d}/%05d.png', '-pix_fmt', 'yuv420p',
                                    str(out / f"scene_{sc['id']:02d}_{'ok' if res['success'] and not res['contact'] else 'FAIL'}.mp4")], check=False)
        env.close()
        app.close()
        return
    env = make(args.task, args.envs, image=args.image)
    run = Runner(env, args.task)
    kept, tried, t0, film = 0, 0, time.time(), None
    with h5py.File(args.out / f'{args.task}_demos.hdf5', 'w') as f:
        data = f.create_group('data')
        data.attrs['task'], data.attrs['instruction'] = args.task, TASKS[args.task].instruction
        data.attrs['object_names'] = json.dumps(run.names)
        while tried < args.record:
            seeds = [args.seed0 + tried + i for i in range(args.envs)]
            rows, ok, frames = run.scripted(seeds, args.film if tried == 0 else 0)
            if frames:
                film = np.array(frames)
            for i, s in enumerate(seeds):
                tried += 1
                if not ok[i]:
                    continue
                g = data.create_group(f'demo_{kept}')
                g.attrs['seed'] = s
                for key in ('eef_pos', 'eef_quat', 'gripper_pos', 'joints', 'objects', 'fixture', 'table_cam', 'wrist_cam'):
                    g.create_dataset(f'obs/{key}', data=np.array([r[key] for r in rows[i]]))
                g.create_dataset('actions', data=np.array([r['action'] for r in rows[i]], np.float32))
                kept += 1
            print(json.dumps(dict(seeds=seeds, success=ok, steps=[len(r) for r in rows])), flush=True)
    if film is not None:
        np.savez_compressed(args.out / f'{args.task}_film.npz', frames=film)
    print(json.dumps(dict(task=args.task, episodes=tried, kept=kept, seconds=round(time.time() - t0), names=run.names)), flush=True)
    env.close()
    app.close()

