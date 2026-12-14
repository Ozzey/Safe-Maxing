"""Policies trained on a benchmark's own actions at 10 Hz (hacs sim dataset calvin | isaac: one action
per 100 ms in the benchmark's own action units, = what its native steps in those 100 ms command together), executed:

- PolicyAlone (method 'native'): the policy alone, each action sent to the benchmark's own controller at every native step
  of its 100 ms (Environment.native_apply: CALVIN's inverse kinematics and
  position control, 3 x 1/30 s), the policy's action horizon per plan (2: a plan every 200 ms), an observation every
  100 ms (its training spacing).
- Through PACS's pipeline (PACS, PACS + detour; hacs/core/baselines.py PACS with an Environment that has native_action_s):
  each action becomes the hand pose the native controller aims for in its 100 ms (Environment.native_targets, chained
  from the hand's pose now), as the flange pose change PACS's inverse kinematics takes (pacs_actions).
"""
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .interface import ACTION_SPACES, SafetyMethod

# The guard (2026-11-25): between decisions, at every obstacle update (GUARD_DT), the motion now running (the policy's
# actions, or the detour) is checked over the next GUARD_S (the time to stop, about 0.11 s from 1 rad/s at 10 rad/s^2,
# plus a margin) against the obstacles predicted at constant velocity: in conflict, the arm stops on its path (the
# policy's: the rest of its 2 actions dropped, a hold, then the usual decision; the detour's: paused, resumed when
# clear, ended after GUARD_PAUSE_S still blocked, then the usual decision).
GUARD_DT, GUARD_S, GUARD_PAUSE_S = 0.02, 0.2, 1.0
PATH_TAKEN_S = 0.3
# a certified detour starts from rest: the arm counts as at rest when every joint is slower than spec
# detour_rest_tol, or when HACS's brake has ended and held the joints for REST_HOLD_S
REST_HOLD_S = 0.2
DIAG = os.environ.get('HACS_CL_DIAG')       # (diagnosis only: a folder; per physics step records of certified
                                              # decisions and watched brakes; no behaviour change)


def _diag(env, kind, sim=False, **kw):
    if not DIAG:
        return
    q, dq, fingers = env.joint_state()
    rec = dict(t=round(float(env.clock), 4), kind=kind, q=np.round(q, 6).tolist(), dq=np.round(dq, 6).tolist(),
               fingers=np.round(np.asarray(fingers, float), 5).tolist())
    m = getattr(env, 'measured', None) or []
    if m:
        rec['obst_est'] = np.round(np.asarray(m[0].get('pos_est', m[0].get('pos')), float), 5).tolist()
    if hasattr(env, '_obstacle_pos') and getattr(env, 'static', None):
        try:
            rec['obst_true'] = np.round(np.asarray(env._obstacle_pos(env.clock), float), 5).tolist()
        except Exception:
            pass
    for k, v in kw.items():
        rec[k] = np.round(v, 6).tolist() if isinstance(v, np.ndarray) else v
    if sim and hasattr(env, 'diag'):
        rec['sim'] = env.diag()
    if hasattr(env, 'contacts'):
        rec['contacts'] = env.contacts()
    os.makedirs(DIAG, exist_ok=True)
    with open(os.path.join(DIAG, f'diag_{os.getpid()}.jsonl'), 'a') as fh:
        fh.write(json.dumps(rec) + '\n')


def pacs_actions(flange_targets, flange_now, gripper):
    """PACS's 'hand_pose_delta' actions (n, 7) that move the flange through `flange_targets` (list of (p, R)) from
    `flange_now` (p, R), PACS's inverse kinematics chaining each from the previous target; gripper (n,): close > 0."""
    s = ACTION_SPACES['hand_pose_delta']
    out, (p0, R0) = [], flange_now
    for (p1, R1), g in zip(flange_targets, gripper):
        rot = Rotation.from_matrix(R1 @ R0.T).as_rotvec()
        out.append(np.r_[(p1 - p0) / s['position'], rot / s['rotation'], g])
        p0, R0 = p1, R1
    return np.array(out)


def convert_plan(env, plan, executed=2):
    """A plan (samples, H, 7) of native actions as PACS's actions (samples, H, 7). An environment whose controller adds
    each action to a running target (native_advance: CALVIN) keeps that target: the plan is chained from it and it is
    advanced by the actions executed (2026-11-25; before, every plan was chained from the hand's pose, so a hand held back
    by contact, e.g. at CALVIN's light switch, was never pushed further than one action). Others: from the hand's pose."""
    out = []
    running = hasattr(env, 'native_advance')
    if not running:
        env.native_sync()                # (PACS's actions are relative to the hand now: the kept target is the hand's pose)
    for seq in np.asarray(plan, float):
        targets, gripper, now = env.native_targets(seq, start='target') if running else env.native_targets(seq)
        out.append(pacs_actions(targets, now, gripper))
    if running:
        env.native_advance(np.asarray(plan, float)[0, :executed])
    return np.array(out)


class PolicyAlone(SafetyMethod):
    """The policy alone with the benchmark's own controller (module docstring)."""
    action_space = 'native'

    horizon, action_s = 2, 0.1                       # the policy's action horizon; one action per 100 ms

    def __init__(self, env):
        self.repeat = int(round(self.action_s / env.native_action_s))

    def prepare(self, env):
        return {}

    def act(self, env):
        action = self.plan[0, self.at]
        for _ in range(self.repeat):
            env.native_apply(action)
        self.observe(env)
        return dict(executed=0, braked=False, refused=[], actions=[action])


def plan_test(fine, repeat, geometry, fingers, shapes, floor, clearance):
    from .detour import ACTION_S
    plan = [(j, fine[j * repeat - 1]) for j in range(1, len(fine) // repeat + 1)]
    conflict = next((-(-i // repeat) for i, qj in enumerate(fine, 1)
                     if geometry.gap(qj, fingers, geometry.at(shapes, i / repeat * ACTION_S), clearance) < floor), None)
    return plan, conflict


def plan_configurations(env, ik, actions, q, limits):
    """Arm configurations (j, q_j) after each of a native plan's actions (n, 7): the hand targets the benchmark's
    controller aims for (Environment.native_targets), through the inverse kinematics chained from q (as PACS's)."""
    targets, gripper, now = env.native_targets(actions)
    out, qj = [], np.array(q, float)
    for j, a in enumerate(pacs_actions(targets, now, gripper), start=1):
        qj = np.clip(ik.solve(qj, a), limits[0], limits[1])
        out.append((j, qj.copy()))
    return out


class HACS(SafetyMethod):
    """The new pipeline (2026-11-16): the policy with the benchmark's own controller (as PolicyAlone), one collision test,
    no PACS. At every plan (200 ms) the plan's arm configurations (plan_configurations, one per 100 ms action) are tested
    against the obstacle predicted at their times (hacs/core/detour.py Geometry: the whole arm's spheres, planning_clearance):
      - clear: the policy's 2 actions, by the benchmark's controller;
      - first conflict at step c later than spec detour_trigger_s (0.75 s): the policy's actions run (the next plan
        decides again);
      - first conflict at step c within it: cuRobo's path (hacs/core/curobo_arm.py plan_pose) to the earliest plan point after it with
        a clear arm configuration, followed in joint space (its timed trajectory, joint PD + the arm's dynamics, every
        2 ms), the policy taking over at its end;
      - no clear point or no path: if the conflict is after the 2 actions about to run, they run (the next plan decides
        again, nearer to it); else the arm is held (zero actions to the benchmark's controller) for 100 ms, then a new plan.
    Only the arm's motion is changed (2026-11-21): the gripper does as the policy says, also while the arm is held, and a
    detour never skips a gripper command: its goal is at the latest the plan point of the plan's first gripper change.
    The policy is observed every 100 ms throughout (also during a detour) and not sampled while a detour runs."""
    action_space = 'native'
    horizon, action_s = 2, 0.1
    KP = 1000.

    def __init__(self, env):
        from .baselines import FlangeIK, control_steps
        from .detour import Geometry, planner, planner_options
        s = env.spec_
        self.repeat = int(round(self.action_s / env.native_action_s))
        self.ik = FlangeIK(env.robot_model, clip=False)
        self.limits = np.asarray(env.robot_model.q_limits, float)
        self.geometry = Geometry(env)
        self.clearance = float(s.planning_clearance)
        self.curobo = planner(env.robot_model, s.detour_pose_tolerance, s.detour_waypoint_rad, s.detour_planner,
                              **planner_options(s))
        self.hold, self.steps = control_steps(env)
        self.control_dt = self.hold * env.physics_dt                 # (baselines.CONTROL_DT; one physics step where physics is slower)
        self.kd = 2. * np.sqrt(self.KP)
        self.symbolic = s.detour_execution == 'symbolic'
        if self.symbolic:
            if not hasattr(self.curobo, 'controller'):
                raise ValueError("detour_execution 'symbolic' needs a planner with a controller (detour_planner 'hermes')")
            self.curobo.keep_controller = True
        if s.detour_execution == 'played' and not hasattr(env, 'native_play'):
            raise ValueError("detour_execution 'played' needs an environment that plays a path (native_play)")
        self.pending = None
        if getattr(env, 'decide_async', False):
            self.worker = env.check_process(self.clearance, self.repeat)

    def close(self):
        if hasattr(self, 'worker'):
            self.worker.shutdown(wait=False, cancel_futures=True)

    def prepare(self, env):
        self.curobo.support = env.support_boxes()
        self.curobo.reset_seed()                                     # (cuRobo's random seeds the same at every episode's
                                                                     # start, whichever episodes this process ran before)
        # the gripper number of the benchmark's actions that closes: its sign (CALVIN: -1 closes),
        # from Environment.native_targets (its gripper commands are > 0 for close); the gripper starts open (2026-11-21:
        # until then 'closed' was taken as > 0 for every benchmark, so on CALVIN a hold before the first action closed
        # its gripper, and the carry margin of 2026-11-19 to 11-21, since removed, grew the hand while it was open)
        self.close_sign = 1. if env.native_targets(np.r_[np.zeros(6), 1.][None])[1][0] > 0 else -1.
        self.path, self.log, self.grip = None, [], -self.close_sign
        self.brake, self.rate = None, 1.
        self.obstacle_since = None                                   # (when the obstacle was first measured)
        self.obstacle_source = None
        self.guard_t, self.paused = -1., False                       # (the guard's last check and pause: per episode)
        self.ctrl, self.braking, self.post_hold = None, None, False   # (closed loop, watched brakes)
        self.pending, self.dropped = None, 0
        return {}

    def want(self):
        return 0 if self.path is not None else super().want()

    def step(self, env, plan=None):
        if self.path is not None:                                    # a detour runs: no plan needed
            info = self.act(env)
            self.count['periods'] += 1
            self.count['braked'] += int(info['braked'])
            self.count['intervened'] += int(info.get('intervened', False))
            return info
        return super().step(env, plan)

    def _decide(self, env):
        g = self.geometry
        shapes = g.obstacles()
        entry = dict(t=round(env.clock, 1), conflict=None, goal=None)
        self.log.append(entry)
        if shapes is None:
            entry['sent'] = 'policy'
            return
        source = getattr(env, 'obstacle_source', 0)
        if self.obstacle_since is None or source != self.obstacle_source:
            self.obstacle_since, self.obstacle_source = env.clock, source
        if env.clock - self.obstacle_since < env.spec_.detour_velocity_after_s:  # (the first velocity estimates: noise; still)
            shapes = dict(shapes, v=np.zeros_like(shapes['v']))
        q, dq, fingers = env.joint_state()
        q = np.clip(q, self.limits[0], self.limits[1])
        floor = min(0., g.gap(q, fingers, g.at(shapes, 0.), self.clearance))
        actions = self.plan[0, self.at:].copy()
        if getattr(env, 'decide_async', False):
            plan, conflict = self._assess(env, actions[:max(2, self.horizon)], q, fingers, shapes, floor)
            if conflict is None:
                self.view = dict(plan=[qj for _, qj in plan], path=None, clear=[True] * len(plan))
                entry['sent'] = 'policy (checking)'
                self.pending = (self.worker.submit(actions, q, dq, fingers, shapes, floor, env.spec_.dt),
                                entry, actions, shapes, fingers, floor, env.clock)
                return
        plan, conflict = self._assess(env, actions, q, fingers, shapes, floor)
        self._choose(env, entry, actions, plan, conflict, shapes, fingers, floor)

    def _assess(self, env, actions, q, fingers, shapes, floor):
        from .detour import first_conflict
        g = self.geometry
        if env.spec_.native_control == 'joint' and hasattr(env, 'native_joint_targets'):   # (not CALVIN: its own control)
            return plan_test(env.native_joint_targets(actions), self.repeat, g, fingers, shapes, floor, self.clearance)
        plan = plan_configurations(env, self.ik, actions, q, self.limits)
        return plan, first_conflict(g, plan, fingers, shapes, floor, self.clearance)

    def _poll(self, env):
        from .detour import ACTION_S
        future, entry, actions, shapes, fingers, floor, began = self.pending
        if not future.done():
            return False
        self.pending = None
        plan, conflict = future.result()
        elapsed = int((env.clock - began + 1e-9) // ACTION_S)
        self._choose(env, entry, actions, plan, conflict, shapes, fingers, floor, elapsed)
        return self.path is not None or self.plan is None

    def _choose(self, env, entry, actions, plan, conflict, shapes, fingers, floor, elapsed=0):
        from .detour import ACTION_S, detour_goals, detour_request
        g = self.geometry
        closed = self._closed(env)
        q = np.clip(env.joint_state()[0], self.limits[0], self.limits[1])
        entry['conflict'] = conflict
        # the plan's first gripper command that differs from the gripper's (action j = the j-th 100 ms action): a detour
        # ends there at the latest (it never skips a grasp or a release; 2026-11-21)
        g6 = np.sign(actions[:, 6]) * self.close_sign                    # (> 0: that action closes the gripper)
        now = 1. if self.grip * self.close_sign > 0 else -1.
        gc = entry['grip_change'] = next((j + 1 for j, x in enumerate(g6) if x != now), None)
        if conflict is not None and (conflict - elapsed) * ACTION_S > env.spec_.detour_trigger_s + 1e-9:
            entry['sent'] = 'policy: conflict later'                     # (beyond the trigger: run, decide again next plan)
            if getattr(env.spec_, 'detour_prepare', False) and hasattr(self.curobo, 'prepare'):
                self._prepare(env, entry, shapes, plan, conflict, gc, fingers)
            self.view = dict(plan=[qj for _, qj in plan], path=None, clear=[j < conflict for j, _ in plan])
            return
        # (for analysis videos: the plan's configurations, which are clear, the detour's path)
        self.view = dict(plan=[qj for _, qj in plan], path=None,
                         clear=[g.gap(qj, fingers, g.at(shapes, j * ACTION_S), self.clearance) >= floor for j, qj in plan])
        if conflict is None:
            entry['sent'] = 'policy'
            return
        poses, after = dict(plan), detour_goals(plan, conflict, elapsed, gc)
        path = None
        if after:
            if hasattr(env, 'native_hold'):
                env.native_hold()
            if self.symbolic:
                q = np.clip(env.stop_state()[0], self.limits[0], self.limits[1])
            # the sweep's duration (spec detour_sweep_s, default 0: the goal's time, as before 2026-12-11)
            req = detour_request(g, q, fingers, shapes, poses, after, self.clearance, env.spec_.detour_sweep_s,
                                 env.spec_.detour_goal == 'joint_first')
            span, bottom, need, reach = req['span'], req['bottom'], req['need'], req['reach']
            entry['bottom_mm'] = round(1e3 * float(bottom), 2)           # (log: < 0 = the arm starts inside the clearance of
            entry['sweep_mm'] = round(1e3 * float(np.max(np.linalg.norm(reach, axis=1))), 1)   # the swept obstacle; its sweep)
            if env.spec_.detour_inside == 'hold' and bottom < 0. and entry['sweep_mm'] > 20.:
                entry['inside_hold'] = True                              # no request: path stays None, the hold / 'conflict
                if getattr(self.curobo, 'last', None) is not None:       # later' logic below follows (and no request's
                    self.curobo.last = None                              # name is recorded for this decision)
            else:
                if closed and not self._at_rest(env):                    # (closed loop: the certified controller
                    self._pre_brake(env, entry, q, fingers, shapes)      # starts from rest: brake first, ask at rest)
                    return
                pre = None
                if closed:
                    entry['start_speed'] = round(float(np.max(np.abs(env.joint_state()[1]))), 4)
                    pre = self._finish_brake()                           # (the brake to rest before this request, if any)
                if hasattr(self.curobo, 'note'):                         # (for the request dump only: hacs/core/curobo_server.py)
                    self.curobo.note = dict(t=round(float(env.clock), 2), conflict=conflict, after=list(map(int, after)))
                kw = {'configs': req['configs']} if 'configs' in req else {}
                began = time.perf_counter()
                path, entry['planner'], i = self.curobo.plan_pose(q, [self.curobo.hand_pose(poses[k], fingers) for k in after],
                                                                  fingers, shapes['a'], shapes['b'], reach, need, **kw)
                # the planner's wall-clock as this process saw it (with the wait for the shared server): the simulation does
                # not charge it, the obstacle stands still meanwhile (to be reported with any planner comparison, 2026-12-11)
                entry['plan_s'] = round(time.perf_counter() - began, 4)
                if closed and path is not None and not ((self.curobo.served or (0., None))[1] or {}).get('controller'):
                    path, entry['no_controller'] = None, True            # (closed loop: never an uncertified path)
                if self.symbolic and path is not None and getattr(self.curobo, 'kept', None) is None:
                    path, entry['no_controller'] = None, True
            if getattr(self.curobo, 'last', None) is not None:           # (the request's name in the dump)
                entry['req'] = self.curobo.last
            if getattr(self.curobo, 'served', None) is not None:         # (the server's own seconds; a prepared world's fate)
                entry['server_s'], entry['handover'] = round(float(self.curobo.served[0]), 4), (self.curobo.served[1] or {}).get('prepared')
        if path is None:
            if conflict - elapsed > self.horizon:                        # the actions about to run are clear: they run,
                entry['sent'] = 'policy: conflict later'                 # and the next plan decides again, nearer to it
                return
            entry['sent'] = 'hold: no path'
            self.grip = float(actions[min(elapsed, len(actions) - 1), 6])   # (the gripper does as the policy says, also while
            self.plan = None                                             # the arm is held); a new plan after the hold
            return
        entry.update(sent='detour', goal=after[i])
        dense = np.vstack([q, self.curobo.dense])                        # cuRobo's timed trajectory (every curobo.dt)
        self.view['path'] = list(dense)
        execution = env.spec_.detour_execution
        if execution in ('symbolic', 'played'):
            entry.update(path=np.round(dense, 5).tolist(), path_dt=self.curobo.dt,
                         plan_q=np.round(np.array(self.view['plan']), 5).tolist())
        if self.symbolic:
            self.path, self.path_entry = dense, entry
            self.paused = False
            entry['nominal_s'] = round((len(dense) - 1) * self.curobo.dt, 3)
            env.symbolic_start(self.curobo)
            env.native_release()
            self.plan = None
            return
        # retimed to the detour's joint limits (hacs/core/spec.py detour_joint_speed, detour_joint_acc; until 2026-11-27 PACS's
        # normal motion; cuRobo plans at 15 rad/s^2): every interval stretched by one factor
        s, dt = env.spec_, self.curobo.dt
        v = np.abs(np.diff(dense, axis=0)).max() / dt
        a = np.abs(np.diff(dense, n=2, axis=0)).max() / dt ** 2 if len(dense) > 2 else 0.
        self.slow = max(1., v / s.detour_joint_speed, np.sqrt(a / s.detour_joint_acc))
        self.path, self.path_t, self.path_entry = dense, 0., entry
        if execution == 'played':
            env.native_play(dense, dt * self.slow)
            self.paused, self.path_sent = False, env.clock
            env.native_release()
            self.plan = None
            return
        self.ctrl = None                                             # (closed loop: spec detour_exec 'controller')
        if closed:                                                   # (a controller was kept: checked above)
            brief = self.curobo.served[1]
            # the certificate's own world: the request's swept obstacles, its required distance (relative to
            # the full R = obstacle radius + clearance: <= 0 when HACS lowered it for a start inside the clearance) and
            # the relaxation HERMES certified the boxes at; certified margin = the request's R minus that relaxation
            cert_R = 1e3 * float(req['allowed'])
            self.ctrl = dict(seg=None, t0=float(env.clock), span=float(span), moving=entry['sweep_mm'] > 20.,
                             world=g.sweep(shapes, span), fingers=np.asarray(fingers, float), held=0)
            entry.update(exec='controller', cert_tier=brief.get('tier'), cert_relax_mm=brief.get('relax_mm'),
                         cert_level=brief.get('level'), cert_R_mm=round(cert_R, 2),
                         cert_margin_mm=round(cert_R - float(brief.get('relax_mm') or 0.), 2),
                         nominal_s=round(len(self.curobo.dense) * self.curobo.dt, 2),   # (HERMES's own rollout's duration)
                         span_s=round(float(span), 2), segments=0, cert_held_all=None, cert_held_s=0.)
            entry['pre_brake'] = pre                                 # (the brake to rest that led to this request)
        self.rate = 1.                                               # (the detour's own timing starts from rest)
        env.native_release()                                             # (torques move the arm, not the native motors)
        self.plan = None

    def _prepare(self, env, entry, shapes, plan, conflict, gc, fingers):
        """Work ahead of need (spec detour_prepare; 'policy: conflict later' only): the detour request that the decision
        at step j* is expected to make, sent now as the planner's `prepare`. j*: the first decision step (a multiple of
        the horizon) from which the conflict is within detour_trigger_s; the request is built as _decide builds it, but
        from the plan's configuration at j* (the arm follows the plan until then), with the plan's steps counted from
        j* and the obstacle swept from where it is predicted to be then. Logged on the entry: prep (the planner's
        status), prep_s (the server's seconds; this process waited for them: the simulation does not charge them) and
        prep_lead_s = j* x 100 ms, the time the work would have had on the robot."""
        from .detour import ACTION_S, detour_goals, detour_request
        g, s = self.geometry, env.spec_
        steps = dict(plan)
        j = next((k for k in range(self.horizon, conflict, self.horizon)
                  if (conflict - k) * ACTION_S <= s.detour_trigger_s + 1e-9 and k in steps), None)
        if j is None:
            return
        after = detour_goals(plan, conflict, j, gc)
        if not after:
            return
        then = g.at(shapes, j * ACTION_S)                                # (the obstacle at j*: a, b moved, r)
        moved = dict(shapes, a=then[0], b=then[1]) if isinstance(then, (tuple, list)) else shapes
        q_pred = np.asarray(steps[j], float)
        req = detour_request(g, q_pred, fingers, moved, steps, after, self.clearance, s.detour_sweep_s, False, start=j)
        try:
            entry['prep'], entry['prep_s'] = self.curobo.prepare(q_pred, [self.curobo.hand_pose(steps[k], fingers) for k in after], fingers,
                                                                 moved['a'], moved['b'], req['reach'], req['need'])
        except Exception as error:                                       # (work ahead never stops the episode)
            entry['prep'], entry['prep_s'] = f'error: {error!r}', None
        entry['prep_lead_s'] = round(j * ACTION_S, 2)

    def _guard(self, env, times, poses):
        """True when any pose (arm configuration at `times` s from now) meets the obstacles predicted then (the
        decision's test: clearance, and no worse than the arm is now)."""
        g = self.geometry
        shapes = g.obstacles()
        if shapes is None:
            return False
        if self.obstacle_since is not None and env.clock - self.obstacle_since < env.spec_.detour_velocity_after_s:
            shapes = dict(shapes, v=np.zeros_like(shapes['v']))
        q, _, fingers = env.joint_state()
        floor = min(0., g.gap(q, fingers, g.at(shapes, 0.), self.clearance))
        if env.spec_.guard_floor == 'clear':
            floor = 0.
        elif env.spec_.guard_floor == 'contact':                     # (inside the clearance: no nearer than now; never
            floor = max(floor, -self.clearance)                      # while predicted to overlap the obstacle itself)
        mode = env.spec_.guard_margin
        speed = float(np.max(np.linalg.norm(shapes['v'], axis=1))) if len(shapes['v']) else 0.
        grow = {'fixed': lambda s: 0., 'speed': lambda s: speed * s,
                'worst': lambda s: shapes['rate'] * s + 0.5 * shapes['acc'] * s * s}[mode]
        return any(g.gap(qt, fingers, g.at(shapes, tt), self.clearance) - grow(tt) < floor for tt, qt in zip(times, poses))

    def _stop(self, env, seconds):
        """The arm stopped / held for `seconds` (spec stop_mode). 'zero': the benchmark's controller with a zero action.
        'brake': from the joint velocity at the stop, every joint slowed by one common factor (the arm stays on its
        path) within shield_brake_acc and shield_brake_jerk, followed by the arm's motors, then held at the joints
        reached; the state is kept over calls (self.brake) until the arm is moved again (_moving)."""
        s = env.spec_
        if s.stop_mode == 'zero':
            for _ in range(int(round(seconds / env.native_action_s))):
                env.native_apply(np.r_[np.zeros(6), self.grip])
            return
        dt, b = env.physics_dt, self.brake
        if b is None:
            q, dq, _ = env.joint_state()
            b = self.brake = self._brake_state(q, dq, s)
        mon = getattr(self, 'braking', None)                         # (log only: a brake to rest being watched)
        tick = max(1, int(round(GUARD_DT / dt)))
        for n in range(int(round(seconds / dt))):
            self._brake_advance(b, dt)
            env.native_joint_apply(b['q'])
            if mon is not None and mon.get('rest_s') is None and DIAG:
                _diag(env, 'brake_' + str(mon.get('kind')), cmd=np.asarray(b['q']), r=float(b['r']), sim=n < 3)
            if mon is not None and mon.get('rest_s') is None and (n + 1) % tick == 0:
                self._brake_tick(env, mon)

    @staticmethod
    def _brake_state(q, dq, s):
        """The stop's brake from joints q at speeds dq (_stop, stop_mode 'brake')."""
        top = max(float(np.max(np.abs(dq))), 1e-9)
        return dict(q=np.array(q, float), dq=np.array(dq, float), r=1., rate=0., held=0.,
                    A=float(s.shield_brake_acc) / top, J=float(s.shield_brake_jerk) / top)

    @staticmethod
    def _brake_advance(b, dt):
        """One physics step of the brake's commanded joints (every joint slowed by one common factor r, within the
        brake's acceleration and jerk; then held). b['held']: s held at rest so far."""
        if b['r'] > 0.:
            if b['r'] <= b['rate'] ** 2 / (2. * b['J']):                    # (the deceleration ramped down to end at rest)
                b['rate'] = max(b['J'] * dt, b['rate'] - b['J'] * dt)
            else:
                b['rate'] = min(b['A'], b['rate'] + b['J'] * dt)
            r = max(0., b['r'] - b['rate'] * dt)
            b['q'] = b['q'] + 0.5 * (b['r'] + r) * b['dq'] * dt
            b['r'] = r
        else:
            b['held'] = b.get('held', 0.) + dt

    def _brake_path(self, b, dt):
        """The rest of brake b's commanded motion (a copy is advanced): (times s, joints (n, 7)), from now to rest."""
        b = dict(b, q=np.array(b['q'], float))
        ts, qs, t = [0.], [b['q'].copy()], 0.
        for _ in range(100000):
            if b['r'] <= 0.:
                break
            self._brake_advance(b, dt)
            t += dt
            ts.append(t)
            qs.append(b['q'].copy())
        return np.array(ts), np.array(qs)

    # ---------------------------------------------------------------------------------------- closed loop ---------
    @staticmethod
    def _closed(env):
        """Closed-loop execution of HERMES's certified controller (hacs/core/spec.py detour_exec 'controller')."""
        return getattr(env.spec_, 'detour_exec', 'path') == 'controller' and env.spec_.detour_planner == 'hermes'

    def _at_rest(self, env):
        """The arm at rest for a certified detour's start: every joint slower than spec detour_rest_tol, or a brake
        that ended and has held its joints for REST_HOLD_S (the arm's motors hold it; the controller decides from the
        measured state either way)."""
        if float(np.max(np.abs(env.joint_state()[1]))) <= env.spec_.detour_rest_tol:
            return True
        b = getattr(self, 'brake', None)
        return b is not None and b['r'] <= 0. and b.get('held', 0.) >= REST_HOLD_S - 1e-9

    def _pre_brake(self, env, entry, q, fingers, shapes):
        """Before a certified detour (closed loop): the arm is braked to rest along its current motion
        (HACS's stop, _stop: every joint slowed by one common factor within the brake limits, then held), and the
        detour is asked for at rest. The brake's commanded motion is checked first: inside the joint limits and every
        arm sphere at least R (the obstacle radius + planning_clearance) from the obstacles as predicted at its times.
        Passed: 'brake: before certified detour'. Failed: 'hold: brake check failed' = HACS's own stop and hold (the
        same braking motion; no claim about it). Either way the next plan decides again (at rest it asks)."""
        s, g = env.spec_, self.geometry
        dq = env.joint_state()[1]
        b = self.brake if self.brake is not None else self._brake_state(q, dq, s)   # (a brake already running: its rest)
        ts, qs = self._brake_path(b, env.physics_dt)
        pick = sorted(set(np.minimum(np.arange(0, len(ts), max(1, int(round(GUARD_DT / env.physics_dt)))), len(ts) - 1).tolist()
                          + [len(ts) - 1]))
        gaps = [g.gap(qs[i], fingers, g.at(shapes, ts[i]), self.clearance) for i in pick]
        inside = bool(np.all(qs >= self.limits[0] - 1e-9) and np.all(qs <= self.limits[1] + 1e-9))
        ok = inside and min(gaps) >= 0.
        entry.update(sent='brake: before certified detour' if ok else 'hold: brake check failed',
                     brake_pred_s=round(float(ts[-1]), 3), brake_pred_gap_mm=round(1e3 * float(min(gaps)), 2),
                     brake_limits_ok=inside, brake_speed=round(float(np.max(np.abs(dq))), 4))
        self.grip = float(self.plan[0, self.at, 6])                      # (the gripper does as the policy says)
        self.plan = None                                                 # (held: a new plan decides next period)
        mon = getattr(self, 'braking', None)
        if mon is None or mon.get('kind') != 'pre':
            mon = self.braking = dict(kind='pre', t0=float(env.clock), entry=entry, checks=[], pred_gap_mm=[], pred_s=float(ts[-1]),
                                      speed=float(np.max(np.abs(dq))), gap_min=np.inf, below_R_s=0., ticks=0,
                                      rest_s=None, at=round(float(env.clock), 2))
        mon['checks'].append(bool(ok))
        mon['pred_gap_mm'].append(round(1e3 * float(min(gaps)), 2))
        _diag(env, 'prebrake_check', ok=bool(ok), gaps_mm=[round(1e3 * x, 3) for x in gaps], ts=[round(float(ts[i]), 3) for i in pick],
              qs=qs[pick], b_q=np.asarray(b['q']), b_r=float(b['r']), sim=True)

    def _brake_tick(self, env, mon):
        """(log) a watched brake at the guard's tick: the measured gap to the obstacles now (relative to R), and rest."""
        g = self.geometry
        q, dq, fingers = env.joint_state()
        shapes = g.obstacles()
        if shapes is not None:
            gap = g.gap(q, fingers, g.at(shapes, 0.), self.clearance)
            _diag(env, 'brake_tick', gap_mm=round(1e3 * gap, 3), kind_=mon.get('kind'))
            mon['gap_min'] = min(mon['gap_min'], gap)
            mon['ticks'] += 1
            if gap < 0.:
                mon['below_R_s'] = mon['below_R_s'] + GUARD_DT
        b = self.brake
        if (float(np.max(np.abs(dq))) <= env.spec_.detour_rest_tol
                or (b is not None and b['r'] <= 0. and b.get('held', 0.) >= REST_HOLD_S - 1e-9)):
            mon['rest_s'] = round(float(env.clock) - mon['t0'], 3)
            mon['rest_speed'] = round(float(np.max(np.abs(dq))), 4)

    @staticmethod
    def _brake_record(mon):
        """A watched brake's log record (on the detour's entry)."""
        out = dict(rest_s=mon.get('rest_s'), rest_speed=mon.get('rest_speed'), ticks=mon['ticks'],
                   exec_gap_mm_min=None if not np.isfinite(mon['gap_min']) else round(1e3 * float(mon['gap_min']), 2),
                   below_R_s=round(mon['below_R_s'], 3))
        if mon.get('kind') == 'pre':
            out.update(check_ok=all(mon['checks']), checks=len(mon['checks']), pred_gap_mm=min(mon['pred_gap_mm']),
                       pred_s=round(mon['pred_s'], 3), speed=round(mon['speed'], 4), at=mon['at'])
        return out

    def _finish_brake(self):
        """(log) a watched brake to rest before a detour ends (a request at rest, or the policy moves again):
        its record on the brake's first entry ('brake_rec') and returned."""
        mon, self.braking = getattr(self, 'braking', None), None
        if mon is None or mon.get('kind') != 'pre':
            if mon is not None:                                      # (a post-detour brake: back on the braking list)
                self.braking = mon
            return None
        rec = self._brake_record(mon)
        mon['entry']['brake_rec'] = rec
        return rec

    def _moving(self, env):
        """Before the policy's actions run again after a braked stop: the controller's target where the arm is."""
        self._finish_brake()                                         # (a watched brake that led to no request)
        if getattr(self, 'brake', None) is not None:
            self.brake = None
            env.native_sync()

    def _exec_gap(self, env, e):
        """Log only (no behaviour change, both planners; 2026-12-11): at the guard's tick, the arm's gap at its measured
        state to the obstacle as measured now, relative to the planning clearance (hacs/core/detour.py Geometry.gap with
        self.clearance, as _decide's floor: < 0 = nearer than obstacle radius + clearance, < -clearance = nearer than
        the obstacle's surface). Kept in the detour's log entry, up to date at every tick (a detour cut by the
        episode's end has them too): exec_gap_mm_min, exec_gap_mm_p5, exec_gap_mm_med, exec_below_R_s, exec_below_body_s,
        exec_ticks. The detour's own required distance is the clearance lowered by the entry's bottom_mm when that is < 0."""
        if getattr(self, '_gap_entry', None) is not e:
            self._gap_entry, self._gaps = e, []
        g = self.geometry
        shapes = g.obstacles()
        if shapes is None:
            return
        q, _, fingers = env.joint_state()
        gap = g.gap(q, fingers, g.at(shapes, 0.), self.clearance)
        self._gaps.append(gap)
        e['exec_ticks'] = len(self._gaps)
        e['exec_gap_mm_min'] = round(1e3 * float(min(self._gaps)), 2)
        if gap < 0.:
            e['exec_below_R_s'] = round(e.get('exec_below_R_s', 0.) + GUARD_DT, 3)
        if gap < -self.clearance:
            e['exec_below_body_s'] = round(e.get('exec_below_body_s', 0.) + GUARD_DT, 3)

    def _exec_gap_close(self):
        e, gaps = getattr(self, '_gap_entry', None), getattr(self, '_gaps', None)
        if e is not None and gaps:
            e['exec_gap_mm_p5'] = round(1e3 * float(np.percentile(gaps, 5)), 2)
            e['exec_gap_mm_med'] = round(1e3 * float(np.median(gaps)), 2)
            e.setdefault('exec_below_R_s', 0.)
            e.setdefault('exec_below_body_s', 0.)

    def _end_detour(self, env, why, hold=True):
        """A certified detour ends here (closed loop). hold: the arm is braked to rest from its measured state
        and held (HACS's stop; watched: the entry's end_brake), then the usual decision follows; without (arrived): the
        policy takes over at once, as after an open-loop detour's end."""
        e = self.path_entry
        if why is not None:
            e['ended'] = why
        self._exec_gap_close()
        self.path, self.paused, self.ctrl = None, False, None
        self.guard_t = -1.
        env.native_sync()
        if hold:
            self.brake = None                                        # (a fresh brake from the measured state)
            self.braking = dict(kind='post', t0=float(env.clock), entry=e, gap_min=np.inf, below_R_s=0., ticks=0, rest_s=None)
            self.post_hold = True

    def _cert_tick(self, env, c, e):
        """(log) at the guard's tick of a certified segment: the measured arm's gap to the certificate's own world (the
        request's swept obstacles, relative to R = obstacle radius + clearance; hacs/core/detour.py Geometry.gap)."""
        q = env.joint_state()[0]
        gap = self.geometry.gap(q, c['fingers'], c['world'], self.clearance)
        c['seg_cert_gap'] = min(c.get('seg_cert_gap', np.inf), gap)
        e['cert_gap_mm_min'] = round(min(e.get('cert_gap_mm_min', np.inf), 1e3 * gap), 2)

    def _dynamics(self, env):
        """The arm's mass matrix (7, 7) and bias torques (7,) at the measured state (one simulator call where it has one)."""
        if hasattr(env, 'dynamics'):
            return env.dynamics()
        return env.mass_matrix(), env.bias_torques()

    def _follow_controller(self, env):
        """One decision (kind dt = 0.1 s) of closed-loop execution of HERMES's certified controller, nothing on top.
        First the decision that just ran is checked: its largest joint position deviation from HERMES's model prediction
        from the measured state at its start (q0 + v0 t + u t^2 / 2, at every physics step) against the bound in force
        (HERMES's own w_p, and the speed deviation at its end against w_v; or, with a tracking-error bound track_dq > 0,
        the position deviation against track_dq); out of bound: the certified detour ends (brake, hold, the usual
        decision). On a moving request it also ends before a decision would run past the sweep its certificate was planned
        against ('certificate horizon'). Then HERMES's controller is asked at the measured state (HermesArm.step): 'ok' =
        in its winning set, with the acceleration u, applied as HERMES's model defines it (a feedback-linearised double
        integrator per joint, the input held over the decision): computed torque tau = M(q) u + bias(q, dq) + g at every
        physics step (exec mode 'hermes_ct'; g: the static load of what the closed hand carries, as the arm's motors
        held it before the detour's first decision, where the simulator gives it (Isaac: env.held_load); else 0). 'arrived': the policy takes over. Any other status, and a guard conflict
        (HACS's guard, every GUARD_DT, as for every detour), end the detour with a brake and hold. Logged per decision
        (entry 'segs': [index, position deviation mrad, speed deviation mrad/s, within the bound 1/0, step status,
        certified margin mm, smallest measured gap to the obstacles mm, smallest gap to the certificate's world mm (both
        relative to R), physics steps, exec mode, largest torque clip Nm, largest change of the unmodelled acceleration
        over the decision's physics steps rad/s^2, largest position deviation not explained by the
        measured speeds mrad]) and per detour."""
        e, c = self.path_entry, self.ctrl
        q, dq, _ = env.joint_state()
        seg = c['seg']
        if seg is not None:                                          # the decision that just ran, against the bound
            sd = c.pop('seg_dev', 0.)
            dv = float(np.max(np.abs(dq - (seg['v0'] + seg['u'] * seg['T']))))
            bp, bv = seg['bound']
            held = sd <= bp + 1e-12 and dv <= bv + 1e-12
            eg, cg = c.pop('seg_gap', None), c.pop('seg_cert_gap', None)
            e.setdefault('segs', []).append([e['segments'] - 1, round(1e3 * sd, 4), round(1e3 * dv, 3), int(held), 'ok',
                                             e.get('cert_margin_mm'),
                                             None if eg is None else round(1e3 * eg, 2),
                                             None if cg is None or not np.isfinite(cg) else round(1e3 * cg, 2),
                                             seg['n'], seg['mode'], round(seg['clip'], 3), round(seg['jump'], 3),
                                             round(1e3 * seg['pdrift'], 4)])
            c.setdefault('devs', []).append((sd, dv))
            ds = np.array(c['devs'])
            e['dev_p_mrad'], e['dev_v_mrad_s'] = round(1e3 * float(ds[:, 0].max()), 4), round(1e3 * float(ds[:, 1].max()), 3)
            c['seg'] = None
            if held:
                e['cert_held_s'] = round(e['cert_held_s'] + seg['T'], 3)
                e['cert_held_all'] = e['cert_held_all'] is not False
            else:
                e['cert_held_all'] = False
                e['bound_viol'] = e.get('bound_viol', 0) + 1
                e.setdefault('first_viol_seg', e['segments'] - 1)
                e['viol_at'] = [e['segments'] - 1, round(1e3 * sd, 4), round(1e3 * dv, 3), round(float(np.max(np.abs(dq))), 3),
                                round(float(env.clock), 2)]
                self._end_detour(env, 'deviation > track_dq' if seg['mode_bound'] == 'track_dq' else 'bound violated')
                return
        if c['moving'] and env.clock - c['t0'] + 0.1 > c['span'] + 1e-6:   # (a moving request: its sweep's duration)
            self._end_detour(env, 'certificate horizon')
            return
        began = time.perf_counter()
        out, server_s = self.curobo.step(q, dq)
        lat = time.perf_counter() - began
        e['step_s_sum'] = round(e.get('step_s_sum', 0.) + lat, 4)
        e['step_s_max'] = round(max(e.get('step_s_max', 0.), lat), 4)
        if server_s is not None:                                     # (the server's own seconds, without the queue)
            e['step_server_s_sum'] = round(e.get('step_server_s_sum', 0.) + server_s, 4)
        st = out['status']
        e.setdefault('statuses', {})
        e['statuses'][st] = e['statuses'].get(st, 0) + 1
        if out.get('w_p') is not None:
            e['w_p_mrad'], e['w_v_mrad_s'] = round(1e3 * out['w_p'], 4), round(1e3 * out['w_v'], 4)
            e['track_dq_mrad'] = round(1e3 * out.get('track_dq', 0.), 4)
        if st == 'arrived':
            e['reached_rad'] = round(float(np.max(np.abs(q - self.path[-1]))), 3)
            e['arrive_speed'] = round(float(np.max(np.abs(dq))), 4)
            self._end_detour(env, 'arrived', hold=False)
            return
        if st != 'ok':
            e['end_speed'] = round(float(np.max(np.abs(dq))), 3)
            e.setdefault('segs', []).append([e['segments'], None, None, None, st, e.get('cert_margin_mm'), None, None, 0, None, None])
            if st in ('not winning', 'left the certified set') and e['segments'] > 0:
                e['cert_held_all'] = False                           # (the state left the winning set although every
                e['cert_inconsistent'] = e.get('bound_viol', 0) == 0  # decision so far kept the bound: reported)
            self._end_detour(env, st)
            return
        e['segments'] += 1
        if e['cert_held_all'] is None:
            e['cert_held_all'] = True                                # (until a decision breaks the bound)
        u, q0, v0 = np.asarray(out['u'], float), q.copy(), dq.copy()
        T = float(out['dt']) * len(out['U'])                         # (one decision: HERMES's kind dt)
        tdq = float(out.get('track_dq', 0.))
        bound = (tdq, np.inf) if tdq > 0 else (float(out['w_p']), float(out['w_v']))
        n = int(round(T / env.physics_dt))
        seg = c['seg'] = dict(u=u, q0=q0, v0=v0, T=n * env.physics_dt, bound=bound, mode_bound='track_dq' if tdq > 0 else 'w',
                              n=n, mode='hermes_ct', clip=0., jump=0., pdrift=0.)
        dq_prev, a_first, pv = dq.copy(), None, np.zeros(7)
        a_stop = float(env.spec_.detour_joint_acc)
        Te = seg['T']

        def at(t):                                                   # HERMES's model from the decision's start; beyond it
            if t >= Te:                                              # (the guard's look-ahead) the arm braked to rest
                p1, v1 = q0 + v0 * Te + 0.5 * u * Te * Te, v0 + u * Te  # within the detour's acceleration limit
                tau = np.minimum(t - Te, np.abs(v1) / a_stop)
                return p1 + v1 * tau - 0.5 * np.sign(v1) * a_stop * tau * tau
            return q0 + v0 * t + 0.5 * u * t * t
        vmax = np.asarray(env.spec_.joint_velocity_limits, float)
        lo, hi = env.torque_limits[:, 0], env.torque_limits[:, 1]
        if 'g' not in c:                                             # the computed torque's gravity term: what the
            g = None                                                 # hand carries, as the arm's motors held it just before
            if self.grip * self.close_sign > 0 and hasattr(env, 'held_load'):   # the first decision (gripper closed; Isaac:
                g = env.held_load()                                  # the robot's own gravity is off, the object's is on)
            c['g'] = np.zeros(7) if g is None else np.asarray(g, float)
            e['payload_nm'] = [round(float(x), 4) for x in c['g']]
        modes = e.setdefault('exec_mode', {})
        _diag(env, 'decision', u=u, seg=e['segments'] - 1, margin=e.get('cert_margin_mm'), sim=True)
        t = 0.
        for _ in range(n):
            if env.clock - getattr(self, 'guard_t', -1.) >= GUARD_DT - 1e-9:
                self.guard_t = env.clock
                self._exec_gap(env, e)
                if self._gaps:
                    c['seg_gap'] = min(c.get('seg_gap', np.inf), self._gaps[-1])
                self._cert_tick(env, c, e)
                ahead = np.linspace(0., GUARD_S, 5)
                if self._guard(env, ahead, [at(t + a) for a in ahead]):
                    c['seg'] = None                                  # (cut short: not checked against the bound)
                    e['cut_seg'] = e['segments'] - 1
                    self._end_detour(env, 'guard')
                    return
            M, b = self._dynamics(env)
            tau = M @ u + b + c['g']                                 # HERMES's input as its model defines it
            cl = np.clip(tau, lo, hi)
            seg['clip'] = max(seg['clip'], float(np.max(np.abs(tau - cl))))
            env.apply(cl, None)
            modes['hermes_ct'] = modes.get('hermes_ct', 0) + 1
            t += env.physics_dt
            qm, dqm, _ = env.joint_state()
            c['seg_dev'] = max(c.get('seg_dev', 0.), float(np.max(np.abs(qm - at(t)))))
            a_un = (dqm - dq_prev) / env.physics_dt - u                # (log: the unmodelled acceleration in this physics
            dq_prev = dqm                                            # step; its largest change from the decision's first
            if a_first is None:                                      # step, rad/s^2: an impulse's signature, ~0 for a
                a_first = a_un                                       # steady load)
            seg['jump'] = max(seg['jump'], float(np.max(np.abs(a_un - a_first))))
            pv = pv + env.physics_dt * (dqm - (v0 + u * t))          # (log: the position deviation that the measured
            drift = qm - at(t) - pv - 0.5 * u * env.physics_dt * t   # speeds do not explain (beyond the semi-implicit Euler
            seg['pdrift'] = max(seg['pdrift'], float(np.max(np.abs(drift))))   # term): a solver position correction, rad)
            if DIAG:
                _diag(env, 'ct', tau=tau, M=M, b=b, dev=qm - at(t), vdev=dqm - (v0 + u * t), sim=t <= 3 * env.physics_dt + 1e-9)
            e['speed_ratio'] = max(e.get('speed_ratio', 0.), round(float(np.max(np.abs(dqm) / vmax)), 3))
        e['clip_nm_max'] = round(max(e.get('clip_nm_max', 0.), seg['clip']), 3)
        self._exec_gap_close()

    def _follow(self, env):
        """One 100 ms period along the detour's trajectory (joint PD on its interpolated position and velocity)."""
        if getattr(self, 'ctrl', None) is not None:
            return self._follow_controller(env)
        if self.symbolic:
            return self._follow_server(env)
        if env.spec_.detour_execution == 'played':
            return self._follow_played(env)
        dt, path = self.curobo.dt * self.slow, self.path
        motor = env.spec_.detour_execution == 'motor'
        M = None if motor else env.mass_matrix()
        e = self.path_entry
        vmax = np.asarray(env.spec_.joint_velocity_limits, float)
        for _ in range(self.steps):
            if env.clock - getattr(self, 'guard_t', -1.) >= GUARD_DT - 1e-9:          # the guard, at the obstacle's rate
                self.guard_t = env.clock
                self._exec_gap(env, e)                                   # (log only: the clearance kept, 2026-12-11)
                ahead = np.linspace(0., GUARD_S, 5)
                us = np.minimum((self.path_t + ahead) / dt, len(path) - 1)
                ks = [min(int(x), len(path) - 2) for x in us]
                poses = [path[k] + (x - k) * (path[k + 1] - path[k]) for k, x in zip(ks, us)]
                self.paused = self._guard(env, ahead, poses)
                if self.paused:
                    e['paused_s'] = round(e.get('paused_s', 0.) + GUARD_DT, 3)
                    if e['paused_s'] > GUARD_PAUSE_S:                                    # still blocked: the detour
                        e['ended'] = 'guard'                                              # ends, the usual decision
                        if env.spec_.stop_mode == 'brake':                                # (the arm stays held at the
                            u0 = min(self.path_t / dt, len(path) - 1)                     # paused point: the stop that
                            i0 = min(int(u0), len(path) - 2)                              # follows keeps this target,
                            self.brake = dict(q=path[i0] + (u0 - i0) * (path[i0 + 1] - path[i0]), dq=np.zeros(7),   # no
                                              r=0., rate=0., A=1., J=1.)                  # re-targeting twitch; 2026-11-27)
                        self._exec_gap_close()
                        self.path, self.paused = None, False                              # takes over
                        self.guard_t = -1.                                                # (and is checked before its
                        env.native_sync()                                                 # first step: 2026-11-27)
                        return
            paused = getattr(self, 'paused', False)
            if env.spec_.stop_mode == 'brake':                           # the detour slowed / resumed along its path:
                s_ = env.spec_                                           # its speed factor within the braking limits
                step = (s_.shield_brake_acc if paused else s_.detour_joint_acc) / max(s_.detour_joint_speed, 1e-9) * self.control_dt
                self.rate = max(0., self.rate - step) if paused else min(1., self.rate + step)
            else:
                self.rate = 0. if paused else 1.
            u = min(self.path_t / dt, len(path) - 1)
            i = min(int(u), len(path) - 2)
            qd = path[i] + (u - i) * (path[i + 1] - path[i])
            vd = self.rate * (path[i + 1] - path[i]) / dt if u < len(path) - 1 else np.zeros(7)
            q, dq, _ = env.joint_state()
            e['track_rad'] = max(e.get('track_rad', 0.), round(float(np.max(np.abs(qd - q))), 4))   # (the test's record:
            if motor:                                                                              # tracking error and
                for _ in range(self.hold):                                                         # peak joint speed /
                    env.native_joint_apply(qd)                                                     # the Panda's limit)
                    e['speed_ratio'] = max(e.get('speed_ratio', 0.), round(float(np.max(np.abs(env.joint_state()[1]) / vmax)), 3))
            else:
                tau = M @ (self.KP * (qd - q) + self.kd * (vd - dq)) + env.bias_torques()
                tau = np.clip(tau, env.torque_limits[:, 0], env.torque_limits[:, 1])
                for _ in range(self.hold):
                    env.apply(tau, None)
                    e['speed_ratio'] = max(e.get('speed_ratio', 0.), round(float(np.max(np.abs(env.joint_state()[1]) / vmax)), 3))
            self.path_t += self.rate * self.control_dt
        self._exec_gap_close()                                           # (log only; every period: also a detour cut by the cap)
        if self.path_t / dt >= len(path) - 1:
            self.path_entry['reached_rad'] = round(float(np.max(np.abs(env.joint_state()[0] - path[-1]))), 3)   # (the arm's
            self.path = None                                             # distance from the path's end); the policy next
            self.guard_t = -1.                                           # (checked by the guard before its first step)
            env.native_sync()                                            # (its controller's target: where the arm is)

    def _follow_server(self, env):
        path, e, planner = self.path, self.path_entry, self.curobo
        vmax = np.asarray(env.spec_.joint_velocity_limits, float)
        for _ in range(self.repeat):
            status = env.symbolic_status()
            if status is not None:
                return self._end_symbolic(env, status)
            q, dq, _ = env.joint_state()
            if env.clock - self.guard_t >= GUARD_DT - 1e-9:
                self.guard_t = env.clock
                ahead = np.linspace(0., GUARD_S, 5)
                k = int(np.argmin(np.abs(path - q).max(1)))
                paused = self._guard(env, ahead, [path[min(k + int(round(t / planner.dt)), len(path) - 1)] for t in ahead])
                if paused:
                    e['paused_s'] = round(e.get('paused_s', 0.) + GUARD_DT, 3)
                    if e['paused_s'] > GUARD_PAUSE_S:
                        return self._end_symbolic(env, 'guard')
                if paused != self.paused:
                    env.symbolic_pause(paused)
                    self.paused = paused
            e['speed_ratio'] = max(e.get('speed_ratio', 0.), round(float(np.max(np.abs(dq) / vmax)), 3))
            e['track_rad'] = max(e.get('track_rad', 0.), round(float(np.abs(path - q).max(1).min()), 4))
            env.native_idle()

    def _end_symbolic(self, env, why):
        e = self.path_entry
        e['ended'] = why
        if hasattr(env, 'symbolic_stats'):
            e.update(env.symbolic_stats())
        e['reached_rad'] = round(float(np.max(np.abs(env.joint_state()[0] - self.path[-1]))), 3)
        self.path, self.paused, self.guard_t = None, False, -1.
        env.native_sync()

    def _follow_played(self, env):
        dt, path, e = self.curobo.dt * self.slow, self.path, self.path_entry
        vmax = np.asarray(env.spec_.joint_velocity_limits, float)
        for _ in range(self.repeat):
            status, time_s = env.playback()
            if status == 'sent' and env.clock - self.path_sent > PATH_TAKEN_S:
                raise RuntimeError('the arm did not take the detour path (%.1f s after sending it)' % PATH_TAKEN_S)
            if status not in ('sent', 'playing', 'paused', 'done'):
                raise RuntimeError("the detour path's playback: %s" % status)
            u = min(time_s / dt, len(path) - 1)
            i = min(int(u), len(path) - 2)
            if status == 'done':
                e['reached_rad'] = round(float(np.max(np.abs(env.joint_state()[0] - path[-1]))), 3)
                self.path, self.guard_t = None, -1.
                env.native_sync()
                return
            if env.clock - self.guard_t >= GUARD_DT - 1e-9:
                self.guard_t = env.clock
                ahead = np.linspace(0., GUARD_S, 5)
                us = np.minimum(u + ahead / dt, len(path) - 1)
                ks = [min(int(x), len(path) - 2) for x in us]
                paused = self._guard(env, ahead, [path[k] + (x - k) * (path[k + 1] - path[k]) for k, x in zip(ks, us)])
                if paused:
                    e['paused_s'] = round(e.get('paused_s', 0.) + GUARD_DT, 3)
                    if e['paused_s'] > GUARD_PAUSE_S:
                        e['ended'] = 'guard'
                        env.native_playback('abort')
                        self.path, self.paused, self.guard_t = None, False, -1.
                        env.native_sync()
                        return
                if paused != self.paused:
                    env.native_playback('pause' if paused else 'resume')
                    self.paused = paused
            q, dq, _ = env.joint_state()
            e['track_rad'] = max(e.get('track_rad', 0.), round(float(np.max(np.abs(path[i] + (u - i) * (path[i + 1] - path[i]) - q))), 4))
            e['speed_ratio'] = max(e.get('speed_ratio', 0.), round(float(np.max(np.abs(dq) / vmax)), 3))
            env.native_idle()

    def act(self, env):
        if getattr(self, 'post_hold', False):                        # a certified detour ended: braked to rest
            self._stop(env, self.action_s)                           # and held (watched), then the usual decision
            mon = self.braking
            if mon is None or mon.get('rest_s') is not None:
                if mon is not None and mon.get('entry') is not None:
                    mon['entry']['end_brake'] = self._brake_record(mon)
                self.post_hold, self.braking = False, None
            self.plan = None
            self.observe(env)
            return dict(executed=-1, braked=True, refused=['brake'], actions=[], intervened=True)
        if self.path is None and self.plan is not None and self.at == 0:
            if self.pending is not None:
                self.pending[1]['sent'] = 'policy (test dropped)'
                self.dropped += 1
            self.pending = None
            self._decide(env)
        elif self.pending is not None:
            self._poll(env)
        if self.path is not None:
            if not self.log or self.log[-1].get('t') != round(env.clock, 1):
                self.log.append(dict(t=round(env.clock, 1), sent='detour (running)'))
            self.brake = None
            entry, clock = self.path_entry, env.clock
            self._follow(env)                                            # (the gripper stays as the last action left it)
            if self.path is None and env.clock == clock and entry.get('exec') == 'controller' and entry.get('ended') == 'arrived' \
                    and not entry.get('segments'):
                # HERMES's start was already inside its target block: the detour arrived without any decision and
                # no time passed; the arm (at rest) holds for this period, then the usual decision (before: the next
                # decision came at the same instant, and could repeat without end: a livelock in isaac_beaker_bowl k 45)
                entry['arrived_at_start'] = True
                self.log.append(dict(t=round(env.clock, 1), sent='hold: arrived at start'))
                self._stop(env, self.action_s)
                self.observe(env)
                return dict(executed=-1, braked=True, refused=['arrived at start'], actions=[], intervened=True)
            self.observe(env)
            return dict(executed=0, braked=False, refused=[], actions=[], intervened=True)
        if self.plan is None:                                            # hold: no clear point or no path
            self._stop(env, self.action_s)
            self.observe(env)
            return dict(executed=-1, braked=True, refused=['no path'], actions=[], intervened=True)
        action = self.plan[0, self.at]
        self.grip = float(action[6])
        for n in range(self.repeat):
            if self.pending is not None and self._poll(env):
                if self.plan is None and self.path is None:
                    self._stop(env, (self.repeat - n) * env.native_action_s)
                self.observe(env)
                return dict(executed=-1, braked=True, refused=['background test'], actions=[], intervened=True)
            ahead = (getattr(self, 'view', None) or {}).get('plan') or []
            if ahead and env.clock - getattr(self, 'guard_t', -1.) >= GUARD_DT - 1e-9:   # the guard: the arm's poses over
                self.guard_t = env.clock                                                 # the next GUARD_S, along the plan
                q = env.joint_state()[0]                                                 # (its configurations every 100 ms)
                left = (self.repeat - n) * env.native_action_s                           # (to this action's end)
                knots_t = [0.] + [left + 0.1 * j for j in range(len(ahead) - self.at)]
                knots_q = [q] + list(ahead[self.at:])
                times = np.linspace(0., GUARD_S, 5)
                poses = [np.array([np.interp(tt, knots_t, [k[i] for k in knots_q]) for i in range(7)]) for tt in times]
                if self._guard(env, times, poses):
                    self.log.append(dict(t=round(env.clock, 2), sent='guard: stop'))
                    self._stop(env, (self.repeat - n) * env.native_action_s)               # stop on the path: hold, and
                                                                                         # a new plan decides next
                    self.plan = None
                    self.observe(env)
                    return dict(executed=-1, braked=True, refused=['guard'], actions=[], intervened=True)
            self._moving(env)
            env.native_apply(action)
        self.observe(env)
        return dict(executed=0, braked=False, refused=[], actions=[action])

    def episode(self):
        self._finish_brake()                                         # (a brake cut by the episode's end)
        sent = [e.get('sent', '') for e in self.log]
        dropped = {'tests_dropped': self.dropped} if hasattr(self, 'worker') else {}
        return dict(super().episode(), plans=len(sent), detours=sent.count('detour'), holds=sent.count('hold: no path'),
                    **dropped, detour_log=self.log)
