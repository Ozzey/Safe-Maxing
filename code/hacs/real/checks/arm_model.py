"""hacs real check arm-model: the arm model (hacs/real/arm.py RealFranka) against the robot's own poses: the TCP from a
recorded episode's joint angles vs its recorded O_T_EE (libfranka), and the flange Jacobian vs finite differences. No
robot, no GPU.
    hacs real check arm-model <exported episode folder (lowdim.npz)>
2026-12-01: 0.00 mm, 0.000 deg over a whole demonstration; Jacobian 2e-7."""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from ..arm import RealFranka
from ..commands import user_path


def main(argv):
    p = argparse.ArgumentParser(prog='hacs real check arm-model', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('episode', type=user_path, help='an exported episode folder (lowdim.npz)')
    args = p.parse_args(argv)
    z = np.load(str(args.episode / 'lowdim.npz'))
    m = RealFranka(np.eye(4))
    pos, rot = [], []
    for q, p, quat in zip(z['q'], z['ee_pos'], z['ee_quat']):
        T = m.tcp(q)
        pos.append(np.linalg.norm(T[:3, 3] - p))
        rot.append(np.degrees(np.linalg.norm((Rotation.from_matrix(T[:3, :3]).inv() * Rotation.from_quat(quat)).as_rotvec())))
    q = z['q'][len(z['q']) // 2]
    J, Jn = m.flange_jacobian(q)[:3], np.zeros((3, 7))
    for i in range(7):
        d = q.copy()
        d[i] += 1e-6
        Jn[:, i] = (m.flange(d)[0] - m.flange(q)[0]) / 1e-6
    print('TCP vs recorded O_T_EE over %d samples: %.3f mm, %.4f deg at most; Jacobian vs finite differences %.1e'
          % (len(pos), 1000 * max(pos), max(rot), np.abs(J - Jn).max()))
    ok = max(pos) < 0.001 and max(rot) < 0.05 and np.abs(J - Jn).max() < 1e-5
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1
