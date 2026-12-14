"""Check that a task's planner arm (Environment.robot_model.spheres: what cuRobo, the detour and the placement test use)
is the arm PACS's shield checks. At the start of the first N scenes of a scene set, with the shield built as PACS builds it
(hacs/core/baselines.py: the robot's fitted capsules and joint frames), the arm at rest:
  inside: every point on the surface of each capsule the shield reports (getRobotReachCapsules: capsule + secure radius)
          lies inside the union of the planner's spheres (<= 0: contained);
  beyond: no planner sphere reaches further outside the shield's capsules than the sphere packing allows (each sphere's
          largest distance past the nearest reported capsule surface).
usage: hacs sim check shield-model SCENES --task TASK [--scenes-n 5]
"""
import argparse

import numpy as np


def segment_points(a, b, n):
    return a + np.linspace(0., 1., n)[:, None] * (b - a)


def main(argv=None):
    from hacs.core.baselines import PACS
    from hacs.sim.files import load_scenes
    from hacs.sim.environment import make_environment
    from hacs.core.spec import SIM_TASKS, Spec
    p = argparse.ArgumentParser(prog='hacs sim check shield-model', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('scenes')
    p.add_argument('--task', required=True, choices=SIM_TASKS)
    p.add_argument('--scenes-n', type=int, default=5)
    args = p.parse_args(argv)
    env = make_environment(Spec.for_task(args.task))
    pacs = PACS(env, mode='SSM')
    rng = np.random.default_rng(0)
    worst_in, worst_out, n_caps = -np.inf, -np.inf, None
    for s in load_scenes([args.scenes])[:args.scenes_n]:
        env.set_scene(s['scene'])
        env.reset(s['seed'])
        pacs.prepare(env)
        sh, t = pacs.shield, env.clock
        for _ in range(25):
            sh.humanMeasurement(pacs._points(env, t), t)
            sh.step(t)
            t += 0.002
        R = np.asarray(sh.getRobotReachCapsules())
        n_caps = len(R)
        q, _, fingers = env.joint_state()
        sp = env.robot_model.spheres
        centres, radii = sp.centres(np.r_[q, fingers]), sp.radius
        for a, b, r in zip(R[:, :3], R[:, 3:6], R[:, 6]):
            u = rng.normal(size=(300, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            pts = segment_points(a, b, 300)[rng.permutation(300)] + r * u
            d = np.linalg.norm(pts[:, None] - centres[None], axis=2) - radii[None]
            worst_in = max(worst_in, float(d.min(1).max()))
        # each sphere: its farthest point beyond the nearest reported capsule (sphere radius + distance of its centre
        # from that capsule's axis - the capsule's radius)
        for c, rr in zip(centres, radii):
            gaps = []
            for a, b, r in zip(R[:, :3], R[:, 3:6], R[:, 6]):
                ab = b - a
                tt = np.clip((c - a) @ ab / max(ab @ ab, 1e-12), 0., 1.)
                gaps.append(np.linalg.norm(c - (a + tt * ab)) + rr - r)
            worst_out = max(worst_out, min(gaps))
    print(f'{args.task}: shield reports {n_caps} arm capsules; planner spheres {len(env.robot_model.spheres.radius)}; '
          f'capsule surface outside the spheres: at most {worst_in * 1000:.2f} mm (<= 0: contained); '
          f'spheres beyond the capsules: at most {worst_out * 1000:.2f} mm (the packing)')

