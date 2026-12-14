"""Checks of the Isaac Lab environment (hacs/sim/isaac_env.py) before any evaluation: small and fast (one simulator, about 3
minutes). Each prints one line with PASS or FAIL and its numbers.
  1 interface   the arm's state, the policy's inputs, the measurement and the metrics have the shapes methods expect
  2 arm model   our Franka model's link positions against Isaac's bodies, at the start and after motion
  3 gripper     the action's gripper number: -1 closes, +1 opens; native_targets reports closing as > 0
  4 controller  native_targets' predicted flange path against where the flange went (10 actions)
  5 obstacle    the capsule the methods check (and cuRobo is given) against the simulator's; the arm driven into it: our
                arm model's clearance when the simulator first reports contact
  6 detour      cuRobo's path around the capsule followed by the arm's own motors: no contact, tracking error
  7 dynamics    the mass matrix and bias torques (for torque-controlled methods)
  9 one obstacle only the episode's own capsule is in the scene after a reset (2026-11-24: earlier ones had stayed)
  8 torque      a joint target followed by torques (PD + the arm's dynamics) through apply(): tracking error
usage: hacs sim check isaac [task (default can_tray)]"""
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from hacs.core.detour import Geometry, planner
from hacs.sim.files import SCENES
from hacs.sim.environment import make_environment
from hacs.core.spec import Spec


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim check isaac', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', nargs='?', default='can_tray')
    task = p.parse_args(argv).task
    spec = Spec.for_task(f'isaac_{task}')
    env = make_environment(spec)
    chosen = json.loads((SCENES / f'isaac_chosen/chosen_{task}.json').read_text())
    c = next(x for x in chosen if abs(x['axis'][2]) > 0.9 and abs(x['r'] - 0.025) < 1e-6)
    layout = dict(kind='isaac', task=task, seed=int(c['seed']))
    obstacle = dict(kind='static', pos=c['centre'], axis=c['axis'], size=[c['r'], c['hl']])
    model = env.robot_model


    def report(name, ok, **numbers):
        print(('PASS' if ok else 'FAIL'), name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in numbers.items()}), flush=True)


    def flange():
        return model.flange(env.joint_state()[0])


    def model_error():
        """Largest distance (mm) between our model's links and Isaac's bodies of the same name; how many were compared."""
        b = env._call('bodies')
        q, _, fingers = env.joint_state()
        pos, _ = model.link_poses(np.r_[q, fingers])
        ours = {n.replace('panda_', ''): np.asarray(p, float) for n, p in zip(model.link_names, pos)}
        theirs = {n.replace('panda_', ''): np.asarray(p, float) for n, p in zip(b['names'], b['pos'])}
        both = sorted(set(ours) & set(theirs))
        return 1000. * max(np.linalg.norm(ours[n] - theirs[n]) for n in both), both


    # 1 interface
    env.set_scene([layout, obstacle])
    env.reset(0)
    q, dq, fingers = env.joint_state()
    obs, m, meas = env.observation(), env.metrics(), env.measured[0]
    ok = (q.shape, dq.shape, fingers.shape) == ((7,), (7,), (2,)) and obs['robot_obs'].shape == (9,) and obs['table_cam'].shape == (84, 84, 3) \
        and obs['wrist_cam'].shape == (84, 84, 3) and obs['table_cam'].dtype == np.uint8 and isinstance(obs['instruction'], str) \
        and {'success', 'obstacle_moving', 'obstacle_at_rest', 'violations', 'time_s'} <= set(m) and {'pos', 'pos_est', 'vel', 'half', 'round', 'axis', 'error', 'time'} <= set(meas)
    tool_gap = float(np.linalg.norm(env._tool()[0] - obs['robot_obs'][:3]))
    report('1 interface', ok and tool_gap < 0.002, instruction=obs['instruction'], tool_point_model_vs_isaac_mm=1000 * tool_gap, substeps=env.substeps,
           table_cam_mean=float(obs['table_cam'].mean()))

    # 2 arm model
    e0, names = model_error()
    for _ in range(8):
        env.native_apply(np.array([0.3, 0.3, 0.2, 0.3, -0.3, 0.3, 1.]))
    e1, _ = model_error()
    report('2 arm model', max(e0, e1) < 1. and len(names) >= 8, links_compared=len(names), start_mm=e0, after_motion_mm=e1, names=names)

    # 3 gripper
    env.reset(0)
    open0 = float(env.joint_state()[2].sum())
    for _ in range(10):
        env.native_apply(np.r_[np.zeros(6), -1.])
    closed = float(env.joint_state()[2].sum())
    for _ in range(10):
        env.native_apply(np.r_[np.zeros(6), 1.])
    opened = float(env.joint_state()[2].sum())
    sign = float(env.native_targets(np.r_[np.zeros(6), -1.][None])[1][0])
    report('3 gripper', open0 > 0.07 and closed < 0.02 and opened > 0.07 and sign > 0, fingers_open_m=open0, after_minus_one_m=closed, after_plus_one_m=opened,
           native_targets_close_is_positive=sign > 0)

    # 4 controller prediction
    env.reset(0)
    a = np.array([0.05, 0.12, 0.04, 0.15, 0., 0.1, 1.])
    targets, _, _ = env.native_targets(np.tile(a, (10, 1)))
    err, rot = [], 0.
    for p_t, R_t in targets:
        for _ in range(2):
            env.native_apply(a)
        p_f, R_f = flange()
        err.append(float(np.linalg.norm(p_t - p_f)))
        rot = float(np.linalg.norm(Rotation.from_matrix(R_t @ R_f.T).as_rotvec()))
    report('4 controller', max(err) < 0.03, flange_error_cm_per_action=[round(100 * e, 1) for e in err], final_rotation_error_rad=rot)

    # 5 obstacle
    env.reset(0)
    g = Geometry(env)
    shapes = g.obstacles()
    sim = env._call('bodies')['obstacle']
    w, x, y, z = sim['quat']
    axis = Rotation.from_quat([x, y, z, w]).as_matrix()[:, 0]          # (the simulator's capsule lies along its own x)
    ends = [np.array(sim['pos']) - sim['hl'] * axis, np.array(sim['pos']) + sim['hl'] * axis]
    ours = [shapes['a'][0], shapes['b'][0]]
    end_error = 1000. * min(max(np.linalg.norm(ours[0] - ends[i]), np.linalg.norm(ours[1] - ends[1 - i])) for i in (0, 1))
    gaps, first = [], None
    for k in range(80):
        p = env._tool()[0]
        d = np.asarray(c['centre'], float) - p
        env.native_apply(np.r_[0.25 * d / np.linalg.norm(d), 0., 0., 0., 1.])
        q, _, fingers = env.joint_state()
        gaps.append(g.gap(q, fingers, (np.array(ends[:1]), np.array(ends[1:]), np.array([sim['r']])), 0.))
        if env._state['touch']:
            first = k
            break
    ok = first is not None and -0.03 < gaps[first] < 0.015 and end_error < 12. and abs(float(shapes['r'][0]) - sim['r']) < 1e-6
    report('5 obstacle', ok, measured_vs_simulator_ends_mm=end_error, radius_m=float(shapes['r'][0]), first_contact_step=first,
           model_clearance_cm_step_before_and_at_contact=[round(100 * v, 1) for v in gaps[-2:]], scored_contact=bool(env.metrics()['obstacle_moving']))

    # 6 detour around it, by the arm's own motors
    env.reset(0)
    curobo = planner(model, spec.detour_pose_tolerance, spec.detour_waypoint_rad)
    curobo.support = env.support_boxes()
    curobo.reset_seed()
    shapes = g.obstacles()
    q, _, fingers = env.joint_state()
    p_h, R_h = curobo.hand_pose(q, fingers)
    tool = env._tool()[0]
    across = np.asarray(c['centre'], float) - tool
    across[2] = 0.
    goal = p_h + 2. * across
    path, status, _ = curobo.plan_pose(q, [(goal, R_h)], fingers, shapes['a'], shapes['b'], np.zeros_like(shapes['a']), shapes['r'] + spec.planning_clearance)
    track, touch, speed, reached = 0., False, 0., None
    if path is not None:
        dense = np.vstack([q, curobo.dense])
        v = np.abs(np.diff(dense, axis=0)).max() / curobo.dt
        acc = np.abs(np.diff(dense, n=2, axis=0)).max() / curobo.dt ** 2 if len(dense) > 2 else 0.
        dt = curobo.dt * max(1., v / spec.shield_joint_speed, np.sqrt(acc / spec.shield_normal_acc))
        t = 0.
        while t / dt < len(dense) - 1:
            u = t / dt
            i = min(int(u), len(dense) - 2)
            qd = dense[i] + (u - i) * (dense[i + 1] - dense[i])
            track = max(track, float(np.abs(qd - env.joint_state()[0]).max()))
            env.native_joint_apply(qd)
            touch = touch or bool(env._state['touch'])
            speed = max(speed, float(np.abs(env.joint_state()[1]).max()))
            t += env.physics_dt
        reached = float(np.linalg.norm(curobo.hand_pose(env.joint_state()[0], fingers)[0] - goal))
    report('6 detour', path is not None and not touch and track < 0.05 and reached is not None and reached < 0.03, planner=status, contact=touch,
           tracking_error_rad=track, peak_joint_speed_rad_s=speed, hand_to_goal_m=reached, hand_moved_m=float(np.linalg.norm(2. * across)))

    # 7 dynamics
    M, b = env.mass_matrix(), env.bias_torques()
    report('7 dynamics', M.shape == (7, 7) and np.allclose(M, M.T, atol=1e-4) and float(np.linalg.eigvalsh(M).min()) > 0., mass_diagonal=[round(float(v), 2) for v in np.diag(M)],
           bias_torques=[round(float(v), 2) for v in b])

    # 8 torque control (the arm's motors off, joint torques from a PD on a moving joint target + the arm's dynamics, every
    # physics step: what a torque-controlled method does through apply())
    env.reset(0)
    q0 = env.joint_state()[0].copy()
    kp, err, steps = 1000., 0., int(round(1.5 / env.physics_dt))
    for k in range(steps):
        tt = k * env.physics_dt
        qd, vd = q0.copy(), np.zeros(7)
        qd[3] += 0.2 * np.sin(2 * np.pi * tt / 1.5)
        vd[3] = 0.2 * 2 * np.pi / 1.5 * np.cos(2 * np.pi * tt / 1.5)
        q, dq, _ = env.joint_state()
        err = max(err, float(np.abs(qd - q).max()))
        env.apply(env.mass_matrix() @ (kp * (qd - q) + 2. * np.sqrt(kp) * (vd - dq)) + env.bias_torques(), None)
    back = float(np.abs(env.joint_state()[0] - q0).max())
    for _ in range(4):                                        # (the motors on again: the native controller holds the arm)
        env.native_apply(np.r_[np.zeros(6), 1.])
    report('8 torque control', err < 0.03 and back < 0.03, tracking_error_rad=err, back_at_start_rad=back,
           after_native_steps_rad=float(np.abs(env.joint_state()[0] - q0).max()))

    # 9 one obstacle at a time: after an episode with another capsule, only the new one is in the scene
    other = next(x for x in chosen if (x['r'], x['hl']) != (c['r'], c['hl']))
    env.set_scene([layout, dict(kind='static', pos=other['centre'], axis=other['axis'], size=[other['r'], other['hl']])])
    env.reset(0)
    env.set_scene([layout, obstacle])
    env.reset(0)
    b = env._call('bodies')
    stale = [k for k, p in enumerate(b['capsules']) if p[2] > -1.]
    report('9 one obstacle', len(stale) == 1 and np.linalg.norm(np.array(b['obstacle']['pos']) - np.array(c['centre'])) < 1e-3, capsules_above_the_floor=len(stale))
    env.close()
