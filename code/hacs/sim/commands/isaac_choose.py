"""Each task's 50 chosen obstacle scenes in one picture (2026-11-24, for approval). From the scenes that passed
the solvability check (out/verify_<task>/passed.json: the scripted expert + motion planner solved the task, no contact),
50 are chosen spread evenly over the six kinds (radius 1.5 / 2.5 / 3.5 cm x vertical / horizontal) -> out/chosen_<task>.json;
the picture is the table camera's first frame of each one's verification video, the obstacle in place, in a 10 x 5 grid
with scene id, radius and orientation -> results/sim/isaac_scenes/<task>.png. Once approved, out/chosen_<task>.json
goes to data/sim/scenes/isaac_chosen/ (hacs sim scenes isaac-static reads it there).
usage: hacs sim isaac-choose TASK [TASK ...]"""
import argparse
import json
from collections import Counter

import imageio
import numpy as np
from PIL import Image, ImageDraw

from hacs.sim.files import DATA, RESULTS

N = 50


def main(argv=None):
    a = argparse.ArgumentParser(prog='hacs sim isaac-choose', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('tasks', nargs='+')
    args = a.parse_args(argv)
    O, V = DATA / 'isaac' / 'out', RESULTS / 'isaac_scenes'
    V.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        scenes = {s['id']: s for s in json.loads((O / f'scenes_{task}.json').read_text())}
        passed = json.loads((O / f'verify_{task}/passed.json').read_text())
        kinds = {}
        for i in passed:
            s = scenes[i]
            kinds.setdefault((round(100 * s['r'], 1), abs(s['axis'][2]) > 0.9), []).append(i)
        chosen = []
        while len(chosen) < min(N, len(passed)):                 # (one of each kind in turn)
            for k in sorted(kinds):
                if kinds[k] and len(chosen) < N:
                    chosen.append(kinds[k].pop(0))
        chosen.sort()
        (O / f'chosen_{task}.json').write_text(json.dumps([scenes[i] for i in chosen]))
        cells = []
        for i in chosen:
            s = scenes[i]
            frame = np.asarray(imageio.get_reader(str(O / f'verify_{task}/scene_{i:02d}_ok.mp4')).get_data(0))
            im = Image.fromarray(frame[:, :frame.shape[1] // 2])
            ImageDraw.Draw(im).rectangle([0, 0, im.width, 12], fill=(255, 255, 255))
            ImageDraw.Draw(im).text((3, 1), f"{i}: r {100 * s['r']:.1f} cm, {'vertical' if abs(s['axis'][2]) > 0.9 else 'horizontal'}", fill=(180, 20, 20))
            cells.append(np.asarray(im))
        blank = np.full_like(cells[0], 255)
        cells += [blank] * (-len(cells) % 10)
        Image.fromarray(np.concatenate([np.concatenate(cells[k:k + 10], 1) for k in range(0, len(cells), 10)], 0)).save(V / f'{task}.png')
        c = Counter((round(100 * scenes[i]['r'], 1), 'vertical' if abs(scenes[i]['axis'][2]) > 0.9 else 'horizontal') for i in chosen)
        print(task, 'passed', len(passed), '| chosen', len(chosen), '|', sorted(c.items()), flush=True)
