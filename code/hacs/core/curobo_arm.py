"""cuRobo (NVIDIA, Apache-2.0: cuRoboV2-Fast, version 0.9) as the detour's path planner (hacs/core/detour.py).

The problem: a joint path from the current configuration to the detour's goal that
keeps every sphere of the arm at least a required distance (the obstacle's radius + clearance + floor) away from the
region the obstacles are predicted to sweep until the goal's time. cuRobo solves it with MotionPlanner.plan_cspace and
the settings of cuRoboV2-Fast's published benchmark (benchmark/motion_plan_benchmark.py: L-BFGS on a B-spline, 4 seeds,
TimeOpt) in one attempt: from the straight joint-space line, no RRT seeding (on 432 recorded detour problems, 1, 2 and 20
attempts solved the same 431, and no solution came from an RRT-seeded attempt), and checks
the result itself: about 12 ms per path on one process (RTX 5000 Ada; cuRobo 0.8 with a particle stage: 53 ms, the same
problems solved).

Arm: cuRobo's kinematics of the arm's URDF (Environment.robot_model.description(): the chain from the arm's base on,
joint values = the environment's joint angles), carrying the arm's sphere cover (robot_model.spheres: the spheres the
conflict test uses) on the same links; the fingers' spheres on one extra link fixed to the hand, moved to the current
opening before each plan. No self-collision test and no scene: only the obstacles (as PACS's shield).

Obstacles (exact up to STEP below): cuRobo's collision checker handles boxes, meshes and voxel grids (not capsules), and
its mesh queries were slow here (about 1 s per plan). So the required distance R is moved onto the arm: every sphere
grows by R, and an obstacle is its bare swept set, as boxes of zero thickness. A segment a-b moving by d sweeps a
parallelogram: a point moving, or a segment at rest, is one zero-thickness box (exact); a moving segment is copies of
itself at most STEP apart along d, and the spheres grow by R' = sqrt((rho_min + R)^2 + (STEP / 2)^2) - rho_min instead
of R (rho_min: the smallest arm sphere), which keeps every sphere at least R from the parallelogram (the closest point of
the parallelogram has a copy within STEP / 2 along d, perpendicular to the direction to the sphere); R' - R is about
0.1 mm here. With several obstacles R is the smallest one's; an obstacle needing more (R_k > R) is a box R_k - R thick
around its segments (containing the capsule of that radius; a box's corners add at most (sqrt(3) - 1)(R_k - R)).
Two queries: plan() to a joint configuration (the placement tools, hacs sim scenes calvin-static) and plan_pose() to the
earliest of a list of hand poses that has a clear arm configuration (the detour). Output: the dense trajectory cuRobo
returns, its points `waypoint_rad` apart (hacs/core/spec.py detour_waypoint_rad), as the waypoints sent to the shield (the
shield times them itself).
"""
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

STEP = 0.01          # m, largest spacing of the copies of a moving segment
CACHE = 128          # boxes the collision checker holds
FINGERS = 'fingers'  # the extra link that carries the finger spheres
SUPPORT_ALLOW = 0.02   # m: a support surface's top lowered by the arm's growth and this (the shield's secure radius in its spheres)
SUPPORT_MIN = 0.02     # m, a lowered support box's least thickness
GOALSET = 24         # hand poses per pose query: every remaining point of the policy's plan (prediction horizon <= 25)
TINY = 1e-5          # m, the thickness of a "zero-thickness" box


def swept_boxes(a, b, d, R):
    """The obstacles' swept sets as boxes for cuRobo, and the arm spheres' growth: segments a-b (B, 3) moving by d (B, 3),
    required distances R (B,). Returns (centres (n, 3), x axes (n, 3), dims (n, 3)), the growth before the STEP
    correction (min R) and the largest copy spacing (0 when exact)."""
    grow = float(np.min(R))
    centres, axes, dims, spacing = [], [], [], 0.
    for ai, bi, di, Ri in zip(a, b, d, R):
        pad = float(Ri) - grow                                   # this obstacle's extra thickness
        u, du = bi - ai, float(np.linalg.norm(di))
        if np.linalg.norm(u) < TINY or du < TINY:                # a point or a segment at rest: one box, exact
            end = ai + (di if np.linalg.norm(u) < TINY else u)
            pieces = [(ai, end)]
        else:                                                     # a moving segment: copies along d
            n = int(np.ceil(du / STEP))
            spacing = max(spacing, du / n)
            pieces = [(ai + t * di, bi + t * di) for t in np.linspace(0., 1., n + 1)]
        for p, q in pieces:
            length = float(np.linalg.norm(q - p))
            centres.append((p + q) / 2)
            axes.append((q - p) / length if length > TINY else np.array([1., 0., 0.]))
            dims.append([length + 2 * pad + TINY, 2 * pad + TINY, 2 * pad + TINY])
    return (np.array(centres), np.array(axes), np.array(dims)), grow, spacing


def _frame(x):
    """A rotation matrix whose first column is the unit vector x."""
    helper = np.array([0., 0., 1.]) if abs(x[2]) < 0.9 else np.array([1., 0., 0.])
    y = np.cross(helper, x)
    y /= np.linalg.norm(y)
    return np.c_[x, y, np.cross(x, y)]


class CuroboArm:
    """cuRobo's planner for the environment's arm (Environment.robot_model: its URDF and our spheres)."""

    def __init__(self, robot, seeds=4, tolerance=(0.005, 0.05), waypoint_rad=0.05, cache=CACHE):
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.scene import Scene
        from curobo.types import JointState
        self.torch, self.Scene, self.JointState = torch, Scene, JointState
        self.robot, self.waypoint_rad, self.cache = robot, float(waypoint_rad), int(cache)
        spheres = self.spheres = robot.spheres
        arm = robot.description()
        lo, hi = robot.q_limits
        path = Path(os.environ.get('CUROBO_URDF_DIR', '/tmp')) / f'hacs_arm_{os.getpid()}_{id(self)}.urdf'
        path.write_text(arm['urdf'])
        collision = {}
        for name in arm['links']:
            idx = np.flatnonzero((spheres.link == robot.link_names.index(name)) & ~spheres.finger) if name in robot.link_names else []
            if len(idx):
                collision[name] = [dict(center=spheres.local[i].tolist(), radius=float(spheres.radius[i])) for i in idx]
        self.finger_idx = np.flatnonzero(spheres.finger)
        self.hand_index = robot.link_names.index(robot.hand_link) if robot.hand_link is not None else None
        from .detour import hand_spheres                               # (the link holding the hand's spheres: grown when carrying)
        hs = np.flatnonzero(hand_spheres(robot) & ~spheres.finger)
        self.hand_link_name = robot.link_names[int(spheres.link[hs[0]])] if len(hs) else None
        self.hand_local = (np.array([spheres.local[i] for i in np.flatnonzero((spheres.link == spheres.link[hs[0]]) & ~spheres.finger)])
                           if len(hs) else None)
        self.hand_r0 = (spheres.radius[(spheres.link == spheres.link[hs[0]]) & ~spheres.finger] if len(hs) else None)
        collision_links = list(collision) + ([FINGERS] if len(self.finger_idx) else [])
        # no self-collision test (cuRobo's metrics test it even with self_collision_check off): every pair of
        # links ignored but one (cuRobo needs one), whose spheres are shrunk by a metre
        ignore = {x: [y for y in collision_links if y != x and {x, y} != {collision_links[0], collision_links[-1]}]
                  for x in collision_links}
        never = {collision_links[0]: -1., collision_links[-1]: -1.}
        kin = dict(format_version=2.0, base_link=arm['base_link'], urdf_path=str(path), asset_root_path=str(path.parent),
                   tool_frames=[arm['tool_link']], collision_link_names=collision_links,
                   collision_spheres=collision, collision_sphere_buffer=0.0, self_collision_ignore=ignore, self_collision_buffer=never,
                   cspace=dict(joint_names=arm['joint_names'], default_joint_position=((lo + hi) / 2).tolist(),
                               cspace_distance_weight=[1.] * 7, null_space_weight=[1.] * 7, max_acceleration=15., max_jerk=500.))
        if len(self.finger_idx):
            kin['extra_links'] = {FINGERS: dict(parent_link_name=robot.hand_link, link_name=FINGERS, joint_name='fixed_fingers',
                                                joint_type='FIXED', fixed_transform=[0., 0., 0., 1., 0., 0., 0.])}
            kin['extra_collision_spheres'] = {FINGERS: len(self.finger_idx)}
        self.support = []                                               # the scene's support boxes (world lo, hi), set per episode
        self.dt = 0.025                                                 # s, cuRobo's dense trajectory step
        self.robot_cfg = dict(robot_cfg=dict(kinematics=kin))
        # cuRoboV2-Fast's published settings (benchmark/motion_plan_benchmark.py; its RRT is unused with one attempt)
        from .spec import Spec
        band = float(os.environ.get('HACS_CUROBO_SOFT_BAND') or Spec.__dataclass_fields__['detour_soft_band'].default)
        cfg = MotionPlannerCfg.create(robot=self.robot_cfg, collision_cache={'cuboid': self.cache},
                                      trajopt_optimizer_configs=['trajopt/lbfgs_bspline_trajopt.yml'],
                                      self_collision_check=False, num_trajopt_seeds=seeds, num_ik_seeds=32,
                                      graph_planner_algorithm='rrt', enable_timeopt=True, interpolation_dt=self.dt,
                                      max_goalset=GOALSET, position_tolerance=float(tolerance[0]), orientation_tolerance=float(tolerance[1]),
                                      # cuRobo's soft collision band (hacs/core/spec.py detour_soft_band; 0: cuRobo's own 2.5 mm)
                                      **({'optimizer_collision_activation_distance': band} if band > 0. else {}))
        # one process at a time builds and warms up (several at once on one GPU crash: illegal memory access)
        import fcntl
        with open(path.parent / 'curobo_warmup.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.planner = MotionPlanner(cfg)
            # a batched IK solver on the same world (plan_pose): every pose of a list solved at once, to tell which ones
            # have a clear arm configuration
            from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
            ik_cfg = InverseKinematicsCfg.create(robot=self.robot_cfg, self_collision_check=False, num_seeds=16,
                                                 position_tolerance=float(tolerance[0]), orientation_tolerance=float(tolerance[1]),
                                                 max_batch_size=GOALSET)
            self.ik_batch = InverseKinematics(ik_cfg, self.planner.scene_collision_checker)
            began = time.perf_counter()
            self.planner.warmup(enable_graph=True, num_warmup_iterations=3)
            torch.cuda.synchronize()
            self.warmup_s = time.perf_counter() - began
        # the kinematics parameters holding the spheres (each solver's, once), and their radii as built
        params = []
        for solver in (self.planner.ik_solver, self.planner.trajopt_solver, self.ik_batch):
            p = solver.kinematics.config.kinematics_config
            if all(p is not x for x in params):
                params.append(p)
        self.params = params
        self.radius0 = [p.link_spheres[..., 3].clone() for p in params]
        self.rho_min = float(spheres.radius.min())
        self.urdf = path
        # warm up the call a detour makes (cuRobo's warm-up plans to a pose only; the first other call records its CUDA
        # graphs, 0.1-0.5 s): an obstacle far away, from the middle of the joint range
        with open(path.parent / 'curobo_warmup.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            began = time.perf_counter()
            mid = (lo + hi) / 2
            far = np.array([[5., 5., 5.]])
            for _ in range(2):
                self.plan(mid, mid + 0.1, np.zeros(2), far, far + [0., 0.1, 0.], np.zeros((1, 3)), np.array([0.05]))
            self.warmup_s += time.perf_counter() - began
        self.set_spheres(mid, np.zeros(2), 0.)

    def base_pose(self):
        """World pose (position, rotation) of the arm's base (fixed)."""
        return self.robot.base_pose()

    def set_spheres(self, q, fingers, grow, hand_extra=0.):
        """Every arm sphere grown by `grow` (m), the hand's by hand_extra more (carrying); the finger spheres at the
        opening `fingers` (hand frame)."""
        torch = self.torch
        for p, r0 in zip(self.params, self.radius0):
            p.link_spheres[..., 3] = torch.where(r0 > 0, r0 + grow, r0)
        if self.hand_link_name is not None:
            t = torch.tensor(np.c_[self.hand_local, self.hand_r0 + grow + hand_extra], dtype=torch.float32, device='cuda')
            for p in self.params:
                p.update_link_spheres(self.hand_link_name, t)
        if len(self.finger_idx):
            q9 = np.r_[q, fingers]
            centres = self.spheres.centres(q9)[self.finger_idx]
            pos, rot = self.robot.link_poses(q9)
            local = (centres - pos[self.hand_index]) @ rot[self.hand_index]
            t = torch.tensor(np.c_[local, self.spheres.radius[self.finger_idx] + grow + hand_extra], dtype=torch.float32, device='cuda')
            for p in self.params:
                p.update_link_spheres(FINGERS, t)

    def _world(self, q0, fingers, a, b, dv, R, hand_extra=0.):
        """The arm's spheres grown by the required distance and the obstacles' swept boxes as cuRobo's world; or a status
        (str) when it cannot be built."""
        (centres, axes, dims), grow, spacing = swept_boxes(np.asarray(a), np.asarray(b), np.asarray(dv), np.asarray(R))
        if len(centres) > self.cache:
            return f'{len(centres)} boxes > cache {self.cache}'
        grow = np.sqrt((self.rho_min + grow) ** 2 + (spacing / 2) ** 2) - self.rho_min
        if self.rho_min + grow <= 0.:
            return 'required distance below the smallest sphere'
        self.set_spheres(q0, fingers, grow, hand_extra)
        x0, r0 = self.base_pose()
        boxes = {}
        for i, (c, x, size) in enumerate(zip(centres, axes, dims)):
            rot = r0.T @ _frame(x)                                      # in the base frame
            qx, qy, qz, qw = Rotation.from_matrix(rot).as_quat()
            boxes[f'b{i}'] = dict(dims=size.tolist(), pose=((c - x0) @ r0).tolist() + [qw, qx, qy, qz])
        # the scene's support surfaces (Environment.support_boxes: tables, bins): the arm's spheres are grown by `grow` for
        # the obstacles, so each surface's top is lowered by grow + SUPPORT_ALLOW: the real arm may reach the surface, not
        # go into it (2026-11-12: without them, detours pressed the arm into the table or the bins, which pushed it
        # into the obstacle while the shield saw it clear)
        for i, (lo, hi) in enumerate(self.support):
            lo, hi = np.array(lo, float), np.array(hi, float)
            hi[2] -= float(grow) + SUPPORT_ALLOW
            lo[2] = min(lo[2], hi[2] - SUPPORT_MIN)
            boxes[f's{i}'] = dict(dims=(hi - lo).tolist(), pose=(((lo + hi) / 2 - x0) @ r0).tolist() + list(Rotation.from_matrix(r0.T).as_quat()[[3, 0, 1, 2]]))
        if len(boxes) > self.cache:
            return f'{len(boxes)} boxes > cache {self.cache}'
        self.planner.update_world(self.Scene.create({'cuboid': boxes}))
        return None

    def _waypoints(self, result):
        """The waypoints sent to the shield: points of cuRobo's dense path at least self.waypoint_rad apart (largest
        joint change), and its end. The shield's waypoint planner times them itself, and passes few widely spaced waypoints
        nearly at full speed but slows down at every one of many (a motion of 3.35 s at its limits: 4.8 s from waypoints
        0.25 s apart, 14 s from waypoints 0.05 s apart), staying within 3 mrad of the path. Dense (0.05 rad, 2026-11-13): with 0.2 rad (2026-11-12) the
        shield drove a detour near full speed, braked to a stop next to the obstacle and could not go on while the detour
        was kept (20 of 46 failed episodes on CALVIN lift_red_block_table);
        0.05 rad: none of them, CALVIN static 58.0 -> 67.3 %, the others about equal."""
        traj = result.get_interpolated_plan().position.detach().cpu().numpy().reshape(-1, 7)
        self.dense = traj
        keep, last = [], traj[0]
        for i in range(1, len(traj) - 1):
            if np.max(np.abs(traj[i] - last)) >= self.waypoint_rad:
                keep.append(i)
                last = traj[i]
        return traj[keep + [len(traj) - 1]].astype(float)

    def reset_seed(self):
        """cuRobo's random seeds back to their start (so that a plan does not depend on the plans before it)."""
        self.planner.reset_seed()
        self.ik_batch.reset_seed()

    def hand_pose(self, q, fingers):
        """World pose (position, rotation) of the hand link (cuRobo's tool frame) at arm joints q."""
        pos, rot = self.robot.link_poses(np.r_[q, fingers])
        return pos[self.hand_index], rot[self.hand_index]

    def _goal(self, poses, batch):
        """cuRobo's goal of `poses` (list of (position, rotation), world frame), padded to GOALSET with the last one: a
        batch of single goals (batch True) or one goal (batch False, one pose)."""
        torch = self.torch
        from curobo.types import GoalToolPose, Pose
        x0, r0 = self.base_pose()
        poses = list(poses)[:GOALSET]
        poses += [poses[-1]] * (GOALSET - len(poses))
        pos = np.array([(p - x0) @ r0 for p, _ in poses], np.float32)
        quat = np.array([np.roll(Rotation.from_matrix(r0.T @ R_).as_quat(), 1) for _, R_ in poses], np.float32)   # w x y z
        return GoalToolPose.from_poses({self.planner.tool_frames[0]: Pose(position=torch.tensor(pos, device='cuda'),
                                                                          quaternion=torch.tensor(quat, device='cuda'))},
                                       ordered_tool_frames=self.planner.tool_frames, num_goalset=1 if batch else GOALSET)

    def plan_pose(self, q0, poses, fingers, a, b, dv, R, hand_extra=0., configs=None):
        """Joint waypoints (n, 7, without q0) from q0 to the EARLIEST of `poses` (list of (position (3,), rotation (3, 3)),
        world frame, at most GOALSET) that can be reached, the hand link (the tool frame) within the pose tolerance, with
        the same obstacles and required distance as plan(): one batched IK call (cuRobo's own inverse kinematics: any arm
        configuration) tells which poses have a configuration clear of them, then a path to the first of those (to the
        next if cuRobo finds none). Returns (waypoints or None, status, index of the pose reached). (Until 2026-11-13 a
        single goal-set query, cuRobo choosing among the poses: it took the earliest in 45 % of CALVIN's detours.)"""
        torch = self.torch
        status = self._world(q0, fingers, a, b, dv, R, hand_extra)
        if status is not None:
            return None, status, None
        n = min(len(poses), GOALSET)
        first = next((i for i, c in enumerate((configs or [])[:n]) if c is not None), None)
        if first is not None:
            start = self.JointState.from_position(torch.tensor(np.asarray(q0, np.float32)[None], device='cuda'))
            end = self.JointState.from_position(torch.tensor(np.asarray(configs[first], np.float32)[None], device='cuda'))
            result = self.planner.plan_cspace(end, start, max_attempts=1)
            if result is not None and bool(result.success.any()):
                return self._waypoints(result), 'ok: joint goal', int(first)
        start = self.JointState.from_position(torch.tensor(np.asarray(q0, np.float32)[None], device='cuda').repeat(GOALSET, 1))
        ik = self.ik_batch.solve_pose(self._goal(poses, batch=True), current_state=start)
        free = ik.success.reshape(GOALSET, -1).any(1).cpu().numpy()[:n]
        if not free.any():
            return None, 'no clear configuration', None
        start = self.JointState.from_position(torch.tensor(np.asarray(q0, np.float32)[None], device='cuda'))
        for i in np.flatnonzero(free):
            result = self.planner.plan_pose(self._goal([poses[i]], batch=False), start, max_attempts=1)
            if result is not None and bool(result.success.any()):
                return self._waypoints(result), 'ok', int(i)
        return None, 'failed', None

    def plan(self, q0, goal, fingers, a, b, dv, R, attempts=1):
        """Joint waypoints (n, 7, without q0) from q0 to goal keeping every sphere at least R (B,) from the shapes that
        the segments a-b (B, 3, world frame) sweep moving by dv (B, 3); or None. Also a status. self.dense: cuRobo's
        whole trajectory (every 25 ms of its timing)."""
        torch = self.torch
        status = self._world(q0, fingers, a, b, dv, R)
        if status is not None:
            return None, status
        start = self.JointState.from_position(torch.tensor(np.asarray(q0, np.float32)[None], device='cuda'))
        end = self.JointState.from_position(torch.tensor(np.asarray(goal, np.float32)[None], device='cuda'))
        result = self.planner.plan_cspace(end, start, max_attempts=attempts)
        if result is None or not bool(result.success.any()):
            return None, 'failed'
        return self._waypoints(result), 'ok'
