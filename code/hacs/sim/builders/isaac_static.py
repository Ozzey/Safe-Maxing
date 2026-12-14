"""The Isaac Lab tasks' scene sets (2026-11-24), from the chosen verified obstacle scenes
(data/sim/scenes/isaac_chosen/chosen_<task>.json: hacs sim isaac-choose; each solved by the scripted expert +
motion planner without contact): data/sim/scenes/isaac_<task>.jsonl (the 50 layouts, each with its static capsule) and
data/sim/scenes/isaac_<task>_none.jsonl (the same layouts without it), and their entries in data/sim/scenes/MAIN.json.
usage: hacs sim scenes isaac-static"""
import argparse
import json

from hacs.sim.files import SCENES

TASKS = ('can_tray', 'beaker_bowl', 'truck_crate', 'cube_bowl', 'stack_two', 'open_drawer', 'close_drawer', 'stove_on')   # (hacs/core/spec.py ISAAC_TASKS)
SEED0 = 130000                                             # reset seeds 130000 + 1000 * task + scene (the sensor noise)


def main(argv=None):
    argparse.ArgumentParser(prog='hacs sim scenes isaac-static', description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    main = json.loads((SCENES / 'MAIN.json').read_text())
    main['isaac'] = {}
    for k, task in enumerate(TASKS):
        chosen = json.loads((SCENES / f'isaac_chosen/chosen_{task}.json').read_text())
        static, none = [], []
        for i, c in enumerate(chosen):
            layout = dict(kind='isaac', task=task, seed=int(c['seed']))
            row = dict(seed=SEED0 + 1000 * k + i, clean=True, candidate=int(c['id']))
            static.append(dict(row, kind='static', scene=[layout, dict(kind='static', pos=c['centre'], axis=c['axis'], size=[c['r'], c['hl']])]))
            none.append(dict(row, kind='none', scene=[layout]))
        (SCENES / f'isaac_{task}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in static))
        (SCENES / f'isaac_{task}_none.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in none))
        main['isaac'][task] = dict(static=f'isaac_{task}', none=f'isaac_{task}_none', obstacle='capsule (Isaac Lab), on the scripted expert\'s path, verified solvable',
                                   made_by='hacs sim isaac-place, hacs sim isaac-search (_isaac --verify), hacs sim scenes isaac-static', scenes=len(static))
        print(task, len(static), 'scenes')
    (SCENES / 'MAIN.json').write_text(json.dumps(main, indent=1) + '\n')
