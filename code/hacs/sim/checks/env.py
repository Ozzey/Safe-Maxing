"""The environment contract test (2026-11-17): what the methods rely on from an Environment with native control
(hacs/core/method.py), checked on one task's recorded first state. Run it before an evaluation; an environment is not
changed after it passes (methods and hacs/core/spec.py configuration are what change).

  1 gripper     which native gripper command closes the fingers; Environment.grip closes on a positive command
  2 targets     one 10 Hz action through the benchmark's controller (native_apply x repeat) ends where native_targets
                says the controller aims (the flange, after 0.3 s at rest): position and rotation error
  3 handover    the arm moved by torques for 0.3 s (as a detour), native_release before, native_sync after; then zero
                native actions for 0.5 s: the hand must stay (no jump to a stale target, no motor fighting the torques)
  4 inputs      the policy's inputs (its training config) at the recorded first state against the dataset's first
                frame: keys, shapes, dtypes, mean absolute image difference
  5 timing      one 10 Hz action = 100 ms of simulated time

usage: hacs sim check env calvin_turn_on_led    (CALVIN's tasks: their DP dataset data/sim/dp/<task>.hdf5, hacs sim dataset calvin)
Prints one JSON line per check and PASS / FAIL.
"""
import argparse
import json

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from hacs.sim.files import DATA
from hacs.sim.environment import make_environment
from hacs.core.spec import Spec

LIMITS = dict(target_cm=1.0, target_deg=3.0, handover_cm=0.5, image_mae=8.0)


def first_state(task):
    """The scene of the dataset's first recorded frame (demonstration / segment 0)."""
    from hacs.sim.calvin_env import DATASET
    ann = np.load(DATASET / 'training/lang_annotations/auto_lang_ann.npy', allow_pickle=True).item()
    f0, _ = next(ab for ab, t in zip(ann['info']['indx'], ann['language']['task']) if t == task[len('calvin_'):])
    f = np.load(DATASET / f'training/episode_{f0:07d}.npz')
    return [dict(kind='calvin', task=task[len('calvin_'):], robot_obs=f['robot_obs'].tolist(), scene_obs=f['scene_obs'].tolist())]


def report(name, ok, **values):
    print(json.dumps(dict(check=name, result='PASS' if ok else 'FAIL', **values)), flush=True)
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim check env', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', help='calvin_<task>')
    task = p.parse_args(argv).task
    env = make_environment(Spec.for_task(task, horizon=600))
    scene = first_state(task)
    repeat = int(round(0.1 / env.native_action_s))
    ok = True

    def start():
        env.set_scene(scene)
        env.reset(0)

    def opening():
        return float(np.abs(env.joint_state()[2]).sum())

    # 1 gripper
    start()
    o0 = opening()
    for _ in range(10):
        env.native_apply(np.r_[np.zeros(6), 1.])
    o_plus = opening()
    start()
    for _ in range(10):
        env.native_apply(np.r_[np.zeros(6), -1.])
    o_minus = opening()
    close = 1 if o_plus < o_minus else -1
    start()
    env.grip(1.)
    for _ in range(int(round(0.5 / env.physics_dt))):
        env.apply(env.bias_torques(), None)
    grip_closes = opening() < o0 - 1e-3
    ok &= report('gripper', grip_closes and abs(o_plus - o_minus) > 1e-3, native_close_command=close,
                 opening_start=round(o0, 4), opening_after_plus=round(o_plus, 4), opening_after_minus=round(o_minus, 4),
                 env_grip_positive_closes=bool(grip_closes))

    # 2 targets
    start()
    a = np.r_[0.5, -0.3, 0.2, 0.2, -0.1, 0.1, 0.]
    a[6] = -close                                                     # (open: the fingers do not matter here)
    first_q = env.joint_state()[0].copy()
    targets, _, _ = env.native_targets(a[None])
    p_t, R_t = targets[0]
    t0 = env.clock
    for _ in range(repeat):
        env.native_apply(a)
    elapsed = env.clock - t0
    for _ in range(3 * repeat):
        env.native_apply(np.r_[np.zeros(6), a[6]])
    p, R = env.robot_model.flange(env.joint_state()[0])
    p_s, _ = env.robot_model.flange(np.asarray(first_q, float))
    achieved = float(np.linalg.norm(p - p_s) / max(np.linalg.norm(p_t - p_s), 1e-9))   # (share of the aimed motion done)
    err_cm = float(np.linalg.norm(p - p_t) * 100)
    err_deg = float(np.degrees(Rotation.from_matrix(R @ R_t.T).magnitude()))
    ok &= report('targets', err_cm < LIMITS['target_cm'] and err_deg < LIMITS['target_deg'], aimed_cm=round(float(np.linalg.norm(p_t - p_s) * 100), 2),
                 achieved_share=round(achieved, 2), position_error_cm=round(err_cm, 2),
                 rotation_error_deg=round(err_deg, 2), limits=LIMITS)

    # 2b plan path: the dataset's own 10 Hz actions of its first demonstration replayed from its first state; at a few
    # plan starts the next 15 steps are predicted (native_targets) and compared with where the flange actually is
    start()
    with h5py.File(DATA / 'dp' / f'{task}.hdf5') as f:
        acts = f['data/demo_0/actions'][:]
    from hacs.core.baselines import FlangeIK
    from hacs.core.method import plan_configurations
    ik, lim = FlangeIK(env.robot_model, clip=False), np.asarray(env.robot_model.q_limits, float)
    spheres = env.robot_model.spheres
    errs, posture, speed = [], [], []
    for s0 in range(0, max(1, len(acts) - 15), 15):
        q_now = env.joint_state()[0].copy()
        pred, _, _ = env.native_targets(acts[s0:s0 + 15])
        qs = dict(plan_configurations(env, ik, acts[s0:s0 + 15], q_now, lim))
        f_prev = env.robot_model.flange(q_now)[0]
        for k, a in enumerate(acts[s0:s0 + 15]):
            for _ in range(repeat):
                env.native_apply(a)
            q, _, fingers = env.joint_state()
            f = env.robot_model.flange(q)[0]
            errs.append((s0, k + 1, float(np.linalg.norm(f - pred[k][0]) * 100)))
            c_pred, c_real = spheres.centres(np.r_[qs[k + 1], fingers]), spheres.centres(np.r_[q, fingers])
            posture.append((float(np.abs(qs[k + 1] - q).max()), float(np.linalg.norm(c_pred - c_real, axis=1).max() * 100)))
            speed.append(float(np.linalg.norm(f - f_prev) / 0.1))
            f_prev = f
    e = np.array([x[2] for x in errs])
    at15 = np.array([x[2] for x in errs if x[1] == 15])
    pj, ps = np.array([x[0] for x in posture]), np.array([x[1] for x in posture])
    ok &= report('arm posture', float(ps.max()) < LIMITS['target_cm'] * 3, joint_error_rad_median=round(float(np.median(pj)), 3),
                 joint_error_rad_max=round(float(pj.max()), 3), arm_sphere_error_cm_median=round(float(np.median(ps)), 2),
                 arm_sphere_error_cm_max=round(float(ps.max()), 2), hand_speed_m_s_max=round(float(max(speed)), 2))
    ok &= report('plan path', float(e.max()) < LIMITS['target_cm'] * 3, steps=len(e), error_cm_median=round(float(np.median(e)), 2),
                 error_cm_max=round(float(e.max()), 2), error_cm_at_step15=np.round(at15, 2).tolist(),
                 worst_plan_by_step=[round(x[2], 2) for x in errs if x[0] == errs[int(np.argmax(e))][0]])

    # 5 timing
    ok &= report('timing', abs(elapsed - 0.1) < 1e-6, one_action_s=round(elapsed, 6))

    # 3 handover
    start()
    for _ in range(repeat):
        env.native_apply(np.r_[np.zeros(6), -close])
    env.native_release()
    q0 = env.joint_state()[0].copy()
    goal = q0 + np.array([0.15, -0.1, 0.1, 0.1, 0., 0.1, 0.])
    M = env.mass_matrix()
    for _ in range(int(round(0.6 / env.physics_dt))):                # (0.3 s moving, 0.3 s coming to rest, as a detour ends)
        q, dq, _ = env.joint_state()
        env.apply(M @ (400. * (goal - q) - 40. * dq) + env.bias_torques(), None)
    rest_speed = float(np.max(np.abs(env.joint_state()[1])))
    moved = float(np.max(np.abs(env.joint_state()[0] - q0)))
    env.native_sync()
    p1, _ = env.robot_model.flange(env.joint_state()[0])
    for _ in range(5 * repeat):
        env.native_apply(np.r_[np.zeros(6), -close])
    p2, _ = env.robot_model.flange(env.joint_state()[0])
    drift = float(np.linalg.norm(p2 - p1) * 100)
    ok &= report('handover', moved > 0.05 and drift < LIMITS['handover_cm'], torque_moved_rad=round(moved, 3), joint_speed_at_handover=round(rest_speed, 3),
                 drift_after_cm=round(drift, 2))

    # 4 inputs
    start()
    bench = 'calvin'
    cfg = json.loads((DATA / 'dp' / f'{bench}_mt.json').read_text())
    keys = [k for k in cfg['observation']['modalities']['obs']['low_dim'] + cfg['observation']['modalities']['obs']['rgb'] if k != 'lang_emb']
    obs = env.observation()
    with h5py.File(DATA / 'dp' / f'{task}.hdf5') as f:
        rec = {k: f['data/demo_0/obs'][k][0] for k in keys}
    rows, inputs_ok = {}, True
    for k in keys:
        x, y = np.asarray(obs.get(k)), rec[k]
        same = x.shape == y.shape and (x.dtype == y.dtype or (x.dtype.kind == 'f' and y.dtype.kind == 'f'))
        diff = float(np.abs(x.astype(float) - y.astype(float)).mean()) if same else None
        good = same and (diff < LIMITS['image_mae'] if y.dtype == np.uint8 else diff < 0.05)
        rows[k] = dict(shape=list(x.shape), recorded=list(y.shape), mean_abs_diff=None if diff is None else round(diff, 3), ok=bool(good))
        inputs_ok &= good
    ok &= report('inputs', inputs_ok, **rows)
    print('ALL PASS' if ok else 'SOME FAILED', flush=True)

