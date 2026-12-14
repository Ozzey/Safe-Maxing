"""The detour's geometry and its path planner, shared by HACS (hacs/core/method.py) and the scene builders.

Collision model (only the obstacles, as PACS's shield): the arm as our sphere cover (Environment.robot_model.spheres:
spheres containing every collision geometry of the arm and hand; cuRobo gets the same spheres), the obstacles as the shield
models them (hacs/core/baselines.py shield_obstacles: a segment or point with its thickness). Conflict: a sphere closer to
a predicted obstacle than the planning clearance (hacs/core/spec.py planning_clearance). A detour keeps every sphere at
least the planning clearance away from the region the obstacles are predicted to sweep until its goal's time (exactly: an
obstacle segment moving at constant velocity sweeps a parallelogram, a point a segment; Geometry.sweep). Where the arm
already is closer than that distance, its current distance is used instead: nothing may bring it closer than it is
(START_EPS).

planner(): the process's path planner for an arm model (hacs/core/spec.py detour_planner: cuRobo, hacs/core/curobo_arm.py,
or HERMES, hacs/core/hermes_arm.py; one interface), or the client of the evaluation's planner server
(hacs/core/curobo_server.py) when HACS_CUROBO_ADDRESS is set.

Settings: hacs/core/spec.py planning_clearance, detour_pose_tolerance, detour_waypoint_rad (one source; hacs sim eval
--set changes them for a run).
"""
import numpy as np

from .baselines import shield_obstacles

ACTION_S = 0.1              # s, one action of the policy's plan
START_EPS = 0.001           # m, when the arm is already closer than the clearance: the start counts as clear only if the
                            # required distance is this much below its current one (cuRobo rejects a start in collision)


def _quad_distance(points, c, u, w):
    """Distances (P, B) from points (P, 3) to the parallelograms c + s u + t w, 0 <= s, t <= 1 (B, 3 each)."""
    d = points[:, None] - c[None]                                         # (P, B, 3)
    uu, uw, ww = (u * u).sum(1), (u * w).sum(1), (w * w).sum(1)
    det = uu * ww - uw * uw
    flat = det > 1e-12 * np.maximum(uu * ww, 1e-30)                       # not degenerate
    du, dw = np.einsum('pbk,bk->pb', d, u), np.einsum('pbk,bk->pb', d, w)
    s = np.where(flat, (ww * du - uw * dw) / np.where(flat, det, 1.), -1.)
    t = np.where(flat, (uu * dw - uw * du) / np.where(flat, det, 1.), -1.)
    inside = (s >= 0.) & (s <= 1.) & (t >= 0.) & (t <= 1.)
    plane = np.linalg.norm(d - s[..., None] * u[None] - t[..., None] * w[None], axis=-1)
    edges = np.minimum.reduce([_segment_distance(points, c, c + u), _segment_distance(points, c + w, c + w + u),
                               _segment_distance(points, c, c + w), _segment_distance(points, c + u, c + u + w)])
    return np.where(inside, plane, edges)


def _segment_distance(points, a, b):
    """Distances (P, B) from points (P, 3) to segments a (B, 3) - b (B, 3)."""
    ab = b - a
    t = np.einsum('pbk,bk->pb', points[:, None] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-12)[None]
    closest = a[None] + np.clip(t, 0., 1.)[..., None] * ab[None]
    return np.linalg.norm(points[:, None] - closest, axis=-1)


def hand_spheres(robot):
    """Which of the arm's spheres are the hand's (its link's and the fingers'; a model without hand spheres: the last arm
    link's, which then carries the hand)."""
    s = robot.spheres
    hand = s.finger | (s.link == robot.link_names.index(robot.hand_link)) if robot.hand_link is not None else s.finger.copy()
    if not (hand & ~s.finger).any():
        hand = hand | (s.link == s.link[~s.finger].max())
    return hand


class Geometry:
    """The arm (our sphere cover) against the measured obstacles, now and predicted: clearances."""

    def __init__(self, env):
        self.env, self.spheres = env, env.robot_model.spheres      # hacs/core/robot.py ArmSpheres
        self.radius = self.spheres.radius
        self.hand = hand_spheres(env.robot_model)                    # (grown by hand_extra in gap: carrying)

    def obstacles(self):
        """The shield's model of the measured obstacles now, with their estimated velocity: segment ends a, b (B, 3),
        radii (B,), velocities (B, 3), measurement error and speed bound (the largest of the obstacles'); None without."""
        env, t = self.env, self.env.clock
        joints, bodies = shield_obstacles(env.measured)
        point, owner = {}, {}
        for name, k, offset in joints:
            if k >= 0:
                o = env.measured[k]
                point[name] = np.asarray(o['pos_est'], float) + np.asarray(o['vel'], float) * (t - o['time']) + offset
                owner[name] = k
        kept = [(point[a], point[b], th / 2., np.asarray(env.measured[owner[a]]['vel'], float)) for _, a, b, th in bodies if a in point]
        if not kept:
            return None
        a, b, r, v = map(np.array, zip(*kept))
        return dict(a=a, b=b, r=r, v=v, error=max(o.get('error', 0.) for o in env.measured),
                    rate=max(o.get('rate', 0.) for o in env.measured), acc=max(o.get('acc', 0.) for o in env.measured))

    @staticmethod
    def at(shapes, time_s):
        """The obstacles predicted `time_s` from now, as segments (a, b, r)."""
        return shapes['a'] + time_s * shapes['v'], shapes['b'] + time_s * shapes['v'], shapes['r']

    @staticmethod
    def sweep(shapes, duration):
        """Where the obstacles are predicted to be from now until `duration` (s), exactly: each obstacle's segment (a, b)
        moving by v * duration sweeps a parallelogram (a point: a segment), with the obstacle's thickness."""
        d = shapes['v'] * float(duration)
        return ('sweep', shapes['a'], shapes['b'] - shapes['a'], d, shapes['r'])

    def gap(self, q, fingers, segments, clearance, hand_extra=0.):
        """Smallest distance (m) between the arm's spheres at q and the obstacles' surfaces, minus `clearance`;
        segments: (a, b, r) of at(), or a sweep(); hand_extra: the hand's spheres grown by this much (carrying)."""
        centres = self.spheres.centres(np.r_[q, fingers])
        radius = self.radius + hand_extra * self.hand
        if isinstance(segments[0], str):                               # a sweep()
            _, c, u, w, r = segments
            return float((_quad_distance(centres, c, u, w) - radius[:, None] - r[None]).min()) - clearance
        a, b, r = segments
        return float((_segment_distance(centres, a, b) - radius[:, None] - r[None]).min()) - clearance


def detour_goals(plan, conflict, elapsed=0, gc=None):
    from .curobo_arm import GOALSET
    return [k for k, _ in plan if k > conflict and k >= 2 + elapsed and (gc is None or k <= gc)][:GOALSET]


def first_conflict(g, plan, fingers, shapes, floor, clearance):
    return next((j for j, qj in plan if g.gap(qj, fingers, g.at(shapes, j * ACTION_S), clearance) < floor), None)


def detour_request(g, q, fingers, shapes, poses, after, clearance, sweep_s=0., configs=True, start=0):
    span = max((after[-1] - start) * ACTION_S, float(sweep_s))
    sweep = g.sweep(shapes, span)
    bottom = min(0., g.gap(q, fingers, sweep, clearance))
    out = dict(span=span, sweep=sweep, bottom=bottom, reach=shapes['v'] * span,
               allowed=bottom - (START_EPS if bottom < 0. else 0.),
               need=shapes['r'] + clearance + bottom - (START_EPS if bottom < 0. else 0.))
    if configs:
        out['configs'] = [poses[k] if g.gap(poses[k], fingers, sweep, clearance) >= 0. else None for k in after]
    return out


_PLANNERS = {}        # one planner per arm model and process, shared by every method built on it


def planner_class(kind):
    """The detour's path planner by name (hacs/core/spec.py detour_planner): cuRobo or HERMES, one interface."""
    if kind == 'curobo':
        from .curobo_arm import CuroboArm
        return CuroboArm
    if kind == 'hermes':
        from .hermes_arm import HermesArm
        return HermesArm
    raise ValueError(f'detour_planner {kind!r}: curobo or hermes')


def planner_options(spec):
    if spec.detour_planner == 'hermes':
        import json
        return json.loads(spec.hermes_cfg) if spec.hermes_cfg else {}
    return {} if spec.curobo_cache == type(spec)().curobo_cache else dict(cache=int(spec.curobo_cache))


def planner(robot_model, tolerance, waypoint_rad, kind='curobo', **options):
    """The process's planner (`kind`: cuRobo or HERMES) for this arm model, pose tolerance (m, rad: when a pose target
    counts as reached) and waypoint spacing (rad), built and warmed up once (hacs/core/curobo_arm.py, hacs/core/hermes_arm.py)."""
    import json
    import os
    key = (id(robot_model), tuple(tolerance), float(waypoint_rad), kind, json.dumps(options, sort_keys=True))
    if key not in _PLANNERS:
        if os.environ.get('HACS_CUROBO_ADDRESS'):                   # one cuRobo for every environment process
            from .curobo_server import CuroboClient                  # (hacs/core/curobo_server.py)
            arm = CuroboClient(robot_model, tolerance, waypoint_rad, os.environ['HACS_CUROBO_ADDRESS'])
        else:
            arm = planner_class(kind)(robot_model, tolerance=tuple(tolerance), waypoint_rad=waypoint_rad, **options)
        _PLANNERS[key] = (robot_model, arm)
    return _PLANNERS[key][1]
