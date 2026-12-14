"""Moving-obstacle scene sets (2026-11-25): each static scene of a benchmark's main set, its obstacle replaced by a ball
of 3 cm radius (about a hand's size) that passes near the hand's path once (not a perfect intercept: OFFSET m from the
point the hand reaches at t_c, in a random direction, and at t_c +- DT), at 0.2 m/s (their
point's speed; the methods are told 0.25 m/s and 10 m/s^2 by the environment), along a horizontal line across the line
from the robot's base, then goes on out of the scene: 1.0 m past, it is gone (removed, no longer measured). Where and when: the policy alone's hand path
from the scene's start without an obstacle (stage `free` + its evaluation) gives the hand's position at a time t_c drawn
in [T_MIN, min(T_MAX, the episode's end - 0.3 s)] where the hand travels (>= TRAVEL); the ball passes that point at t_c, so it meets the hand mid-motion and
starts at least 0.2 m/s x T_MIN from it. The environment makes it start at least 20 cm from the arm (else from the other
side) and a ghost (it touches nothing; contact = the arm overlapping it). Same starts and seeds as the static set.

  hacs sim scenes moving free calvin|isaac      # data/sim/scenes/<static>_free.jsonl: the static scenes, no obstacle
  hacs sim eval <static>_free --not-main --task <task> --seed0 scene --seconds 15|20 \
      --set record_hand_path=true --out data/sim/scenes/hand_paths --run native native <checkpoint>
  hacs sim scenes moving build calvin|isaac     # data/sim/scenes/<static>_moving.jsonl, MAIN.json's 'moving'; the
                                                         # _free sets removed"""
import argparse
import json
import random

from hacs.sim.files import SCENES

PATHS = SCENES / 'hand_paths'
T_MIN, T_MAX = 1.0, 3.0          # s: when the hand reaches the point the ball passes near
OFFSET = (0.05, 0.15)            # m: how far from that point the ball passes
DT = 0.5                         # s: the ball passes at most this much before or after the hand gets there
CROSS_MIN = 1.0                  # s: the ball's passing time at least this (it starts >= 0.2 m/s x this from the point)
TRAVEL = 0.10                    # m/s: t_c only where the policy's hand travels at least this fast (not at a grasp or press)
PERIOD = 0.1                     # s: the hand path's spacing


def main(argv=None):
    p = argparse.ArgumentParser(prog='hacs sim scenes moving', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('free', 'build'))
    p.add_argument('benchmark', choices=('calvin', 'isaac'))
    p.add_argument('--speed', type=float, default=0.2)
    p.add_argument('--radius', type=float, default=0.03)
    args = p.parse_args(argv)

    main = json.loads((SCENES / 'MAIN.json').read_text())
    for task, entry in main[args.benchmark].items():
        lines = (SCENES / f"{entry['static']}.jsonl").read_text().splitlines()
        free = SCENES / f"{entry['static']}_free.jsonl"
        if args.stage == 'free':
            out = []
            for line in lines:
                s = json.loads(line)
                s['scene'] = [e for e in s['scene'] if e.get('kind') != 'static']
                s['kind'] = 'none'
                s.pop('plan', None)
                out.append(json.dumps(s))
            free.write_text('\n'.join(out) + '\n')
            print(free.name, len(out))
            continue
        rows = {r['k']: r for r in map(json.loads, open(PATHS / f"{entry['static']}_free_native.jsonl"))}
        out, used = [], []
        for k, line in enumerate(lines):
            s = json.loads(line)
            path = rows[k]['hand_path']
            end = len(path) * PERIOD
            rng = random.Random(s['seed'] * 13 + 5)
            hi = max(T_MIN, min(T_MAX, end - 0.3))
            speed = {i: ((sum((a - b) ** 2 for a, b in zip(path[i], path[i - 1]))) ** 0.5) / PERIOD for i in range(1, len(path))}
            window = [i for i in speed if T_MIN <= (i + 1) * PERIOD <= hi]
            moving = [i for i in window if speed[i] >= TRAVEL] or sorted(window, key=lambda i: -speed[i])[:1] or [len(path) - 1]
            t_c = round((rng.choice(moving) + 1) * PERIOD, 1)
            point = path[min(len(path), int(round(t_c / PERIOD))) - 1]
            d = [rng.gauss(0., 1.) for _ in range(3)]
            n = sum(x * x for x in d) ** 0.5
            off = rng.uniform(*OFFSET)
            point = [round(p_ + off * x / n, 4) for p_, x in zip(point, d)]
            t_x = round(max(CROSS_MIN, t_c + rng.uniform(-DT, DT)), 2)
            s['kind'] = 'crossing'
            for e in s['scene']:
                if e.get('kind') == 'static':
                    e.update(pos=point, size=[args.radius, 0.005], cross=dict(speed=args.speed, t_cross=t_x, beyond=1.0))
            s.pop('plan', None)
            out.append(json.dumps(s))
            used.append(t_c)
        name = f"{entry['static']}_moving"
        (SCENES / f'{name}.jsonl').write_text('\n'.join(out) + '\n')
        entry['moving'] = name
        free.unlink(missing_ok=True)
        print(name, len(out), 'scenes | crossing times', min(used), '-', max(used), 's')
    if args.stage == 'build':
        (SCENES / 'MAIN.json').write_text(json.dumps(main, indent=1) + '\n')
