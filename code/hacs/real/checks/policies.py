"""hacs real check policies: the policies as the real environment feeds them, on a recorded demonstration (its
cameras and robot state), without the robot:
  baku      hacs/real/baku.py's plan, one sample per 10 Hz step (as BAKU's own deployment): its first action equals
            BAKU's own temporally aggregated action (the same frames, the same chunks)
  dp        hacs/real/dp.py open-loop: the first action of each plan against the recorded action (inputs built as
            hacs/real/environment.py builds them: its quaternion function, 84 x 84 INTER_AREA, the cached instruction
            embedding)
  clip      hacs/real/assets/lang_emb_clip_vit_l14.json against CLIP (robomimic's encoder) itself
    hacs real check policies <exported episode folder> [baku|dp|clip ...] [--baku <name>] [--dp <name>]
Names: data/real/policies/POLICIES.json (default real_baku_q10, real_dp_scratch). On the CPU when there is no GPU.
2026-12-09: baku 9e-8; dp (2026-12-02) correlation 0.89-0.96 position, 0.99-1.00 rotation, gripper 100 %; clip 0."""
import argparse
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..commands import user_path


def frames(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, bgr = cap.read()
        if not ok:
            return out
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def kept(z, fps):
    driven = np.nonzero(z['movement_enabled'])[0]
    m = int(round(0.5 * fps))
    return np.arange(max(driven[0] - m, 0), min(driven[-1] + m, len(z['t']) - 1) + 1)[::3]


def check_baku(ep, name):
    from ..baku import BakuPolicy
    from ..policies import load_policy
    info, z = json.loads((ep / 'episode.json').read_text()), np.load(ep / 'lowdim.npz')
    static, wrist = frames(ep / 'cam_2_color.mp4'), frames(ep / 'cam_1_color.mp4')
    p = load_policy(name, device='cuda')
    obs = lambda i: dict(frames={'cam_2': static[z['frame_cam_2'][i]], 'cam_1': wrist[z['frame_cam_1'][i]]}, instruction=info['task'])  # noqa: E731
    steps = kept(z, info['fps'])[:40]
    p.reset(0, obs(steps[0]), 0)
    worst = 0.
    for n, i in enumerate(steps):
        if n:
            p.observe(0, obs(i))
        plan = p.sample([(0, 1)])[0][0]
        worst = max(worst, float(np.abs(plan[0] - BakuPolicy.units(p.state[0]['last']['action'])).max()))
    p.close()
    print('baku: %d steps, plan[0] vs BAKU own aggregated action: %.1e at most' % (len(steps), worst))
    return worst < 1e-5


def check_dp(ep, name):
    from ..environment import quaternion
    from ..policies import load_policy
    from ..commands.lang_cache import CACHE
    info, z = json.loads((ep / 'episode.json').read_text()), np.load(ep / 'lowdim.npz')
    static, wrist = frames(ep / 'cam_2_color.mp4'), frames(ep / 'cam_1_color.mp4')
    emb = json.loads(CACHE.read_text())['embeddings']
    import torch
    p = load_policy(name, device='cuda' if torch.cuda.is_available() else 'cpu', steps=10)
    small = lambda img: cv2.resize(img, (84, 84), interpolation=cv2.INTER_AREA)  # noqa: E731
    pred, steps = [], kept(z, info['fps'])
    for n, i in enumerate(steps):
        x, y, zq, w = quaternion(Rotation.from_quat(z['ee_quat'][i]).as_matrix())
        half = z['gripper_width'][i] / 2
        obs = dict(robot_obs=np.r_[z['ee_pos'][i], w, x, y, zq, half, half].astype(np.float32),
                   table_cam=small(static[z['frame_cam_2'][i]]), wrist_cam=small(wrist[z['frame_cam_1'][i]]),
                   instruction=info['task'], lang_emb=np.asarray(emb[info['task']], np.float32))
        p.reset(0, obs, 0) if n == 0 else p.observe(0, obs)
        pred.append(p.sample([(0, 1)])[0][0][0])
    pred, rec = np.array(pred), z['action'][steps].astype(float)
    rec[:, 6] = 2 * rec[:, 6] - 1
    moving = np.abs(rec[:, :6]).max(1) > 1e-6
    corr = [np.corrcoef(pred[moving, j], rec[moving, j])[0, 1] for j in range(6)]
    grip = float(np.mean(np.sign(pred[:, 6]) == np.sign(rec[:, 6])))
    print('dp: %d steps, correlation with the recorded actions %s, gripper %.0f %%' % (len(steps), np.round(corr, 2).tolist(), 100 * grip))
    return min(corr[:3]) > 0.8 and min(corr[3:]) > 0.9 and grip > 0.95


def check_clip(ep, name):
    from ..commands.lang_cache import CACHE, real_lang_utils
    lang, cache = real_lang_utils(), json.loads(CACHE.read_text())['embeddings']
    worst = max(float(np.abs(lang.get_lang_emb(t).cpu().numpy() - np.asarray(v, np.float32)).max()) for t, v in cache.items())
    print('clip: %d cached instructions vs CLIP: %.1e at most' % (len(cache), worst))
    return worst < 1e-5


def main(argv):
    a = argparse.ArgumentParser(prog='hacs real check policies', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('episode', type=user_path)
    a.add_argument('checks', nargs='*', default=['baku', 'dp', 'clip'])
    a.add_argument('--baku', default='real_baku_q10')
    a.add_argument('--dp', default='real_dp_scratch')
    args = a.parse_args(argv)
    results = {c: {'baku': check_baku, 'dp': check_dp, 'clip': check_clip}[c](args.episode, getattr(args, c, None))
               for c in args.checks}
    print(' '.join('%s %s' % (k, 'PASS' if v else 'FAIL') for k, v in results.items()))
    return 0 if all(results.values()) else 1
