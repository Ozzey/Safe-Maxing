"""HERMES (certified reach-avoid control for products of double integrators; its 14-D Franka joint-space
engine, hermes.robots.franka_cspace + hermes.world) as the detour's path planner, behind the interface of
hacs/core/curobo_arm.py CuroboArm, so that HACS runs unchanged with either (hacs/core/spec.py detour_planner; 2026-12-11).

The same problem as cuRobo's: a joint path from the current configuration to the earliest reachable hand pose of a list
(the hand link within the pose tolerance of it), every sphere of the arm at least the required distance R from the region
the obstacles sweep until the goal's time, and outside the scene's supports.

How HERMES is asked:
  arm        the environment's own arm cover (Environment.robot_model.spheres: what cuRobo plans with and the plan check
             tests), as boxes in the joint frames of HERMES's Franka kinematics: each run of spheres of one capsule, at
             most ARM_PIECE long, is one box that contains them (HERMES tests oriented boxes, not spheres). At start-up
             HERMES's kinematics are compared with the environment's arm model (every link at random configurations):
             a different arm raises.
  obstacles  the swept parallelogram of each segment, cut into pieces at most OBST_PIECE long, each piece's bounding box
             grown by R (HERMES's obstacles are axis-aligned boxes in the arm's base frame); the scene's supports with
             their tops lowered by SUPPORT_ALLOW (as cuRobo's).
  goals      per hand pose one configuration, by HERMES's own inverse kinematics (seeded and posture-regularised at the
             current configuration): the pose itself when that configuration is clear (the spheres R from the swept
             obstacles, outside the supports); else, as cuRobo's goal is any clear configuration with the hand link
             within the pose tolerance, the clearest of the solutions for the hand link moved by GOAL_OFFSETS x the
             position tolerance in 14 directions (accepted only with the hand link, by the arm's kinematics, within the
             tolerance of the pose asked). Tried in the poses' order (GOAL_ORDER). The target set is the block of joint
             cells around the goal configuration (one cell while one cell can hold HERMES's invariant set).
  grid       aligned to each goal (the goal: the centre of its target block), and GRID_PAD cells wider than the joint
             limits at both ends (a start at a limit needs a cell around it; a path that leaves the limits is refused).
  path       a goal whose target is not free in HERMES's boxes is skipped at once. Otherwise HERMES builds its
             boxes along a route and solves the game (BoxWorld.plan); its controller is then run in its own model
             from rest (no disturbance), proposals = a move toward the goal configuration (CFG proposal) projected
             into the progress set, until the target. HERMES projects onto the nearest of its rows (box, option)
             of least game rank; the row of the previous decision is kept while it is still one of them and has a
             progress input (_held_row: with a fixed proposal two rows of equal game rank can alternate for ever,
             each undoing the other's progress; every input is still one of HERMES's progress set). From the target
             a critically damped PD within the same speed and acceleration limits brings the arm to the goal
             configuration itself (settle_tol; it may leave the target while it brakes: HERMES's box test and
             the check below see those points too). The positions every DT are the timed trajectory HACS follows
             (retimed to its detour limits as cuRobo's).
  check      every point of that trajectory is tested with the arm's spheres against the swept set at the full required
             distance R, exactly as hacs/core/detour.py Geometry does, and against the supports as cuRobo's world does
             (_support_gap): a path is returned only if it passes both. HERMES's boxes are larger than the spheres
             (corners) and a cell of its grid is tested as a whole, so when the arm starts too near the obstacle for
             HERMES to hold a cell around it, the obstacle boxes' growth is reduced step by step (RELAX), and the support
             boxes are lowered (SUPPORT_RELAX, per goal: until they alone leave the start's and the goal's cells free),
             and the sphere tests decide what is returned.

What this is not: HERMES's guarantee is for its own model (disturbed double integrators, its boxes); HACS tracks the
path with its own controller and guard, so no certificate is claimed for the executed motion. HERMES's incremental
update for moving obstacles is not used: HACS gives the planner the swept region, a static problem. Planning time is not
simulated (the obstacle stands still while a planner works, hacs/core/method.py): report the planner's wall-clock next to any
result (the request dumps' `seconds`).

A query's work is bounded by counts, not by the clock (MAX_PLANS attempts that reach BoxWorld.plan; the router's
max_explore and rrt_iters; ATTEMPT_TESTS), so that an answer does not depend on how busy the machine is; the seconds are
measured only (stats). Each attempt (goal, relaxation) is recorded with its reason in stats[-1]['tries']; a query's
status is the furthest stage any attempt reached (STAGES), 'attempt limit' when MAX_PLANS ended it.

Settings: CFG below; HACS_HERMES_CFG (JSON) overrides fields for experiments (kind: field by field); an unknown field
raises. HACS_HERMES_PATH: the folder holding the `hermes` package, if it is not installed. HERMES_THREADS: the threads
of HERMES's kernels (hermes/native.py; default min(8, cores), not limited by OMP_NUM_THREADS). settings(): all of that
for a run's record.

THE DEFAULT SETTINGS SINCE 2026-12-11 (tuning rounds 1 to 3) DIFFER FROM THE TEXT ABOVE IN THESE POINTS. Each is a CFG field; its
old value gives the behaviour described above. Tier A = a setting of HERMES or of the adapter's existing glue; B = adapter
glue with unchanged guarantees; C = an override of the planner layer.
  C  free_test 'spheres' (_sphere_hits, _fk): the free test of a joint box that HERMES's router, box growing and model
     check call is not HERMES's compiled box test (the arm's boxes against obstacle boxes) but the same enclosure lemma
     applied to every sphere of the arm's cover against the swept parallelograms themselves (grown by R - relaxation) and
     the support boxes. Why: with HERMES's boxes the start's and the goal's cells were not free in most recorded requests
     (box corners cost 27-39 mm, the cell's enclosure 45 mm, the arm is 8-40 mm beyond R there).
     What HERMES's certificate still covers: its router, boxes, per-axis game and controller are its own and unchanged, so
     the controller keeps the state inside the union of boxes that the free test called free and reaches the target block,
     in HERMES's disturbed double-integrator model. What it no longer rests on: HERMES's own kernel for the free set. The
     free set is this file's NumPy implementation of the lemma; its soundness is argued in _sphere_hits and was checked by
     sampling only, not proved or reviewed.
     (B, speed only: the test's arithmetic after the frames runs in a compiled kernel, _SPHERES_CPP, built by HERMES's
     own hermes.native.build and used only when a self-test at its first use finds its numbers equal to the NumPy
     reference's bit for bit, else a NumPy version with fewer calls; spheres further from every parallelogram than a
     ball bound are not measured exactly. HACS_HERMES_KERNEL = fast (default), numpy, reference (the test as first
     written) or check (all three on every call; a difference raises).)
  C  relax_radius 0.15 (with free_test 'spheres'): a relaxation reduces the obstacles' growth only for joint boxes wholly
     within 0.15 rad (every joint) of the start or of the goal configuration; every other box is tested at the full R.
     The certificate therefore holds at distance R outside those two neighbourhoods and at R - relaxation (down to the
     bare swept set at the last level) inside them; there the distance R rests on the final sphere check alone.
  C  route_tries 8 (_router, a subclass of hermes.world.BoxWorld): the route that is covered with boxes is the shortest
     of up to 8 of HERMES's own RRT-Connect routes and its A* route (HERMES alone: A*, RRT only when A* fails). The route
     only says where boxes are built; the game is solved on those boxes by HERMES and the certificate is as before.
  C  route_tests (the same subclass; None = off): the search for a shorter route than the first one found ends after
     that many free tests of the attempt's routing (the further RRT-Connect routes and the A* are cut off by the
     free-test callback; the shortest route found so far is covered). Without it the eight routes and a failing A*
     took 40,000-48,000 of an attempt's 50,000 tests on hard requests and the cover ended 'router limit' after 4-21 of
     the 30-40 boxes it needed (2026-12-11, scene calvin_place_in_drawer 40). The certificate is as before.
     cover_reserve 200 (the default since round 2; None = off): the same cut-off, placed where the attempt's free tests left equal that many per cell of
     the shortest route found, so that only the routing that the cover cannot afford is given up.
  A  query_tests (None = off): the free tests of a query's planned attempts together; with max_plans a failing query is
     bounded by counts.
  C  start_zone / goal_zone (with free_test 'spheres'): when the start's cell (the goal's target block) is not free at
     the last relaxation (zone_at 'last'), the joint boxes wholly within relax_radius of the start (the goal
     configuration) are tested at the growth R - z, z = what that cell lacks by the enclosure lemma at R (measured) + 2 mm;
     the growth may be negative. HERMES's router, boxes, game and controller are unchanged and the controller stays in the
     boxes this test called free; but inside a zone the test does NOT prove the distance R (nor freedom from the swept
     set): there the final sphere check at the full R alone decides, and it refuses a path that comes nearer. Outside the
     zones, and for requests whose cells are free without them, nothing changes. (HACS asks with R = the present distance
     - 1 mm when the arm is already inside the clearance: such a start has 1 mm where a 0.035 rad cell needs about 40.)
  A  zone_moving False, zone_dv 0.02 (round 3; a switch of the tier-C zones above): a request whose obstacle sweeps by
     more than 20 mm gets no start or goal zone. It then ends 'no free cell at the start' as before the zones, and HACS
     holds while the obstacle passes. For such a request nothing rests on a zone: the certificate and the final sphere
     check stand as without zones. Why: in closed loop on the Isaac Lab moving sets the zone detours (the arm is already
     inside the moving obstacle's clearance; cuRobo mostly returns no path there and its episodes wait) cost episodes:
     15 of 25 with zones against 24 of 25 without. The price is the replay share of the moving requests cuRobo solved
     (zones on: 183 of 213). The threshold separates the sets: in the recorded static sets the sweep is the velocity
     estimate's noise (at most 7.7 mm in 804 requests), in the moving sets it is 40 mm or more in 9 of 10 requests.
     zone_moving True gives the zones to every request again.
  A  moving_path_max (None = off): a path for a moving request that lasts longer is not returned (nothing is shortened).
  B  path_long 10 s, long_plans 1 (round 3): an accepted path that lasts longer than 10 s is kept and the next goals are
     planned as well (one planned attempt beyond max_plans); the first accepted path of at most 10 s is returned, else
     the shortest accepted one. Every candidate is HERMES's own path to one of the request's poses and has passed the
     final sphere check at R and the support check; only which of them is returned changes (a later pose can replace an
     earlier one whose path is longer). Nothing is smoothed or shortened.
  B  skip_same: an attempt that ended without planning is not repeated at a relaxation whose floored growth is the same.
  B  start_align: the grid (and the target block with it) is moved by at most 1.25 eta per joint so that the start is not
     in the outermost eta cell of its cell (there HERMES's winning set is empty: 'not winning'). The goal configuration
     stays inside the target block.
  B  goal_rotations (0.9,), goal_improve: goal candidates also with the hand link turned within the rotation tolerance,
     also for poses whose own configuration is clear (the clearest wins); accepted as before only with the hand link
     within the position and rotation tolerance of the pose asked.
  B  goal_shift: a target block that is not free is tried moved by 0.3 of its width along each joint (the goal stays inside).
  B  search 'goal': every relaxation for the earliest goal before the next goal (the order of the attempts only).
  B  project_rows 'box' (_project): the controller's decision over the rows of the boxes within one step of the state
     only; HERMES's own steps, the same decisions (measured identical paths), a sixth of the time.
  A  budget 8, box_max 5, seed 29, settle_kp 200, max_plans 2, attempt_tests 50000.
Round 2 made cover_reserve 200, start_zone, goal_zone and skip_same the defaults; route_tests, query_tests and zone_tests
stay off. Round 3 made zone_moving False (with zone_dv 0.02) and path_long 10 the defaults; moving_path_max stays off.
Unchanged and still deciding what is returned: the check of every trajectory point with the arm's spheres against the
swept set at the full required distance R and against the supports (check_tol 0.5 mm). No other planner produces a path
and nothing smooths or shortens HERMES's route.

Measured 2026-12-11 on recorded CALVIN requests (hacs sim replay-plans): with HERMES's own box test and the default kind
(cell 0.035 rad) most starts had no free cell (21 of 201 requests that cuRobo solved were solved); with the settings above
of round 1 819 of the 1,017 requests cuRobo solved were solved (80.5%: static 91.9%, moving 37.6%; the moving starts are
1 mm beyond R, which start_zone addresses), at 1.6 s of wall-clock per solved query at the median on a core of its own
(cuRobo: 0.05 s). Round 2 (zones, cover_reserve, the compiled kernel): 974 of the 1,017 (95.8%: static 98.4%, moving 85.9%), no request left at a start or goal cell; 0.75 s per query
at the median and 2.36 s at the 90th percentile on a core of its own, a failing query up to 8.6 s (it plans twice); the
paths last twice cuRobo's at the median and 71 of the 974 more than 10 s. In closed loop (100 development episodes) the stalled
episodes that remain planner-caused are those whose detour does not complete in time, and on the Isaac Lab moving sets
the zones cost episodes (15 of 25 succeed against 24 of 25 with start_zone and goal_zone off), which is why round 3
switches them off for moving requests (zone_moving). 

ROUND 4 (2026-12-11, evening; the user's goal is now: SAFER than cuRobo first, FASTER PLANNING second, success must not
collapse, detour duration last). These defaults REPLACE the round-1 to round-3 values named above where they differ; the
round-3 drop-in is the JSON {"start_zone": true, "goal_zone": true, "path_tol": null, "goal_band": 0.0, "goal_rotations":
[0.9], "goal_offsets": [0.9], "goal_improve": true, "stay_within": null, "search": "goal", "route_tries": 8, "path_long":
10.0, "long_plans": 1, "query_tests": null, "moving_path_max": null} in HACS_HERMES_CFG.
  A  start_zone False, goal_zone False: no zone anywhere, so no box is ever tested below R - relaxation.
  A  path_tol 0.0: the final checks (swept obstacles at R, supports) accept no point nearer than R (was check_tol 0.5 mm).
     The start's own test keeps check_tol.
  A  goal_offsets (0.5,), goal_rotations (), goal_improve False: a pose's own configuration when clear, else candidates
     with the hand link moved by half the position tolerance only (no turn); the goals are at the pose asked or 10 mm
     from it, where the drop-in used 18 mm and 0.18 rad of the tolerance.
  B  goal_band 0.010: poses whose chosen configuration is at least 10 mm beyond R come first (the order of the attempts only).
  A  search 'relax': every goal at relaxation 0 first, then the next relaxation; a later goal planned in full-R boxes is
     preferred to an earlier relaxed one (the order of the attempts only; detours get longer, which the user accepts).
  C  stay_within 0.35 rad: a joint box not wholly inside [min(start, goal) - 0.35, max(start, goal) + 0.35] on every
     joint is not free (a wrapper of the free test that only shrinks the free set; against scene parts the request
     does not carry). HERMES's certificate is unchanged: fewer boxes are called free.
  A  route_tries 1, path_long None, long_plans 0, query_tests 60000: planning time; route_tries 1 covers HERMES's first
     RRT-Connect route (or its A* route) without choosing among several; a query is bounded by 60,000 free tests.
  A  moving_path_max 4.0: for a moving request (sweep above zone_dv) a path longer than 4 s is not returned (HACS holds);
     meant with hacs/core/spec.py detour_sweep_s 4.0, so that a returned path lies inside the horizon it was planned against.
  B  logging only (no behaviour change): per accepted attempt tier ('R', 'relaxed', 'zone'), relax_mm, far_share (share of
     path points further than relax_radius from both ends: a lower bound on the share in full-R boxes), tube_share
     (never a filter), err_mm / err_rad of the goals; _warm(): one detour-style warm-up request at construction (time in
     warmup_s, not in any request's seconds).
  C  prepare / handover (prepare-then-hand-over; hacs/core/spec.py detour_prepare, default False: its
     replay gate failed, 20-26 % valid handovers against 50 % required). A kept box counts as free when every piece
     HERMES's own grow tested passes the free test again; inside a handover only.
  Off: path_margin 0 (a 5 mm margin cost 11.7 points of the static share); start_blocked 'last' ('goal' raised the
  full-R share on the development set at the same solved count but was not tried in closed loop).
What HERMES's certificate covers with these defaults: its boxes, game and controller keep its model state in boxes free
at the full R outside 0.15 rad (relax_radius) of the start and goal, and at R minus the logged relaxation inside (no
zone). The final check at R with zero tolerance covers the nominal path. The executed motion is HACS's follower:
measured, not proved. The free test itself is this file's sphere lemma (tier C above), supported by sampling only.

V2 SCREEN KEYS (2026-12-12; for the offline replay screen, no evaluation uses them). Opt-in CFG keys, all off by default (then plan_pose runs the code path above unchanged): escalate / escalate_on
(further levels of settings after a cell or route refusal), goal_widen_on_refusal / goal_widen_on / ik_seeds (wider goal
candidates after 'no clear configuration'), shortcut 'R' | 'box' (a certificate-weakening post-pass: greedy joint-path
shortcutting checked densely at R, or inside HERMES's free boxes, then rest-to-rest retiming and the final checks; tier
'shortcut' / 'tube', never controller-certified), v2_static_only (the keys act on static requests only). See _v2.
Review fixes (2026-12-12): escalate_on default = the cell, margin and route refusals (with 'nearer than the required distance', 'not winning');
shortcut_margin (m, 'R'); the post-pass can never cost an accepted answer (exceptions caught; no boxes: skipped); stats
'level_status' (per level: status, tried, planned, cut) and cut / furthest cleared per level; prepare() records the answering
level / widening / tier and handover() refuses what it would not reproduce (the fresh plan then answers).

CLOSED-LOOP EXECUTION (2026-12-12 night; ported from the 2026-12-11 prototype; hacs/core/spec.py detour_exec
'controller', default 'path' = everything above unchanged). With keep_controller set (by the planner server in that mode)
plan_pose keeps the controller of the accepted GRID answer (generator, world, box model, row state, goal, target block,
the request's exact-check data, the relaxation it was certified at) in self.kept; v2 answers and handovers
keep none (no controller of HERMES's own produced them). Plans start from rest, as always (HACS brakes the arm to rest
before it asks; hacs/core/method.py). step(q, dq) is HERMES's decision at the MEASURED state (the proposal, _project with
progress, the _held_row rule, exactly as _drive), integrated over one decision (kind dt 0.1 s) at DT; inside the target
block the settle PD runs from the measured state. Every segment is tested before it is returned: joint limits, HERMES's
model, every predicted point inside a box of the game (else 'outside the boxes'), the arm's spheres at the request's R
against the swept obstacles and the supports (path_tol). Status 'left the certified set' = the measured state is in no box
of the game; 'not winning' = in a box but with no admissible progress input. The kind's disturbance bounds w_p, w_v are
returned with every segment: HACS checks the measured deviation against them (hacs/core/method.py _follow_controller).
"""
import json
import os
import sys
import time

import numpy as np

from .curobo_arm import GOALSET, SUPPORT_MIN

CFG = dict(
    kind=dict(eta=0.005, eta_v=0.02, v_max=0.5, a_max=1.5, levels=9, dt=0.1, d_max=0.02),   # one joint: a disturbed
    # double integrator; speed and acceleration = HACS's detour limits (hacs/core/spec.py detour_joint_speed, _acc); dt: a
    # whole multiple of DT
    cell=0.035,            # rad, the coarse joint cell (a multiple of eta). The default kind's smallest port is 0.035:
                           # at or above it a route cube is one cell (tested whole, no bisection); below it HERMES's
                           # cubes are ceil(port / cell) cells and are bisected
    target_cells=None,     # coarse cells per side of the target block around the goal configuration; None: 1 when one
                           # cell can hold a controlled-invariant set of the kind (default kind: cell >= 0.025), else
                           # HERMES's cells per port (ceil(port / cell))
    box_max=5,             # coarse cells per side of a box, at most (8 until 2026-12-11: twice the free tests, paths 0.3 s shorter)
    budget=8,              # bisection budget of a box's free test (64 until 2026-12-11: twice the wall-clock, paths 10-25% shorter)
    max_explore=3000,      # A* anchors (the router's budget per attempt)
    rrt_iters=4000, rrt_step=8,   # RRT-Connect after A* fails: iterations (0: none), cells per extension
    route_weight=3.0,      # BoxWorld's weighted A*
    repair_rounds=3,       # BoxWorld.plan's cover repairs
    brake_box=True,        # BoxWorld's brake box (without effect from rest)
    seed=29,               # the router's random generator, per attempt (29: its first RRT extension is toward the goal)
    route_tries=1,         # 0: HERMES's order (its A*, then its RRT-Connect when A* finds no route). K > 0 (_router, a
                           # planner-layer override): K routes of HERMES's RRT-Connect (seeds seed .. seed + K - 1,
                           # stopping at the first that is as short as a route can be) and its A* route; the one of
                           # fewest cells is covered (RRT at a tie). Why: HERMES's A* (weight 3, ties by cell index)
                           # routes one joint after the other, its RRT-Connect steps along the joint farthest from its
                           # target, so the joints move together and a box holds more of the route. The route only says
                           # where boxes are built: the game is solved on the boxes as before.
    route_tests=None,      # route_tries: once a route is found, the search for shorter ones (further RRT-Connect routes, then
                           # HERMES's A*) ends when it has cost this many free tests since the attempt's routing began
                           # (None: no limit). The first route is not limited by it; the shortest route found is covered.
    cover_reserve=200,     # route_tries: the same search also ends when the attempt's free tests left (attempt_tests) fall to
                           # this many per cell of the shortest route found, so that the route can still be covered
                           # (None: off; a cover took 130-190 tests per route cell on the development set's hard requests)
    query_tests=60000,     # free tests of a query's planned attempts together (per level), at most (None: no limit): an
                           # attempt gets what is left of it (and at most attempt_tests), and none is started when nothing
                           # is left ('attempt limit'). With max_plans it bounds a failing query by counts.
    attempt_tests=50000,   # free tests of HERMES's box model per attempt, at most (None: no limit): routing and covering
                           # stop with 'router limit' beyond it (the adapter's free-test callback raises; HERMES's
                           # solve stage is not interrupted)
    attempt_s=None,        # s, the same by wall-clock (None: no limit; it makes answers depend on the machine)
    arm_piece=0.04,        # m, the longest run of spheres covered by one box
    obst_piece=0.03,       # m, the longest piece of a swept parallelogram covered by one box
    max_obstacles=48,      # boxes (HERMES's bit mask holds 62)
    support_allow=0.02,    # m: a support surface's top lowered by this (curobo_arm.py SUPPORT_ALLOW)
    support_relax=(0., 0.02, 0.04, 0.06, 0.08),   # m: in HERMES's boxes a goal's supports are lowered further by the first
                           # of these for which the supports alone leave the start's and the goal's cells free
                           # ((0.,): never lowered, as before 2026-12-11)
    support_drop=False,    # no level does: the last level's boxes stay (the attempt ends 'no free cell'); True: HERMES
                           # plans without support boxes and the sphere test against the supports decides alone
                           # (201 recorded requests, 2026-12-11: 17 came to that, none was solved, and one planned
                           # through the table for 40 s before the sphere test refused it; the 5 paths that lowering
                           # gained used 0.04 or 0.08)
    support_follow=False,  # True: the supports are also lowered by the obstacles' relaxation of the attempt
    relax=(0., 0.01, 0.02, 0.03, 0.045),   # m, the obstacles' growth R reduced by these, in turn, until a path passes
                           # (the growth is never below 0.1 mm: values above R give the bare swept set)
    search='relax',        # the order of the attempts. 'relax': every goal at one relaxation, then the next relaxation
                           # (a later pose whose cells are free without relaxation is taken before an earlier pose
                           # that needs one). 'goal': every relaxation for the earliest goal, then the next goal (the
                           # earliest pose that has a path at any relaxation, as cuRobo's answer is the earliest
                           # reachable; a goal whose planned attempt failed is not tried at a further relaxation)
    start_blocked='last',  # a goal whose grid has no free cell at the start: 'relax' = on to the next relaxation at
                           # once, 'goal' = try the remaining goals first (each goal has its own grid, so its own start
                           # cell), 'last' = 'relax' while a further relaxation exists, 'goal' at the last
    limit_margin=0.,       # rad inside the joint limits: the goal configurations' range (and the inverse kinematics')
    grid_pad=2,            # coarse cells of grid beyond the joint limits at both ends
    ik_iterations=200, ik_posture_gain=0.2, ik_damping=1e-3, ik_step=0.7,   # hermes.robots.franka.ik
    goal_offsets=(0.5,),   # shares of the position tolerance by which the hand link is moved (14 directions each) for
                           # a pose whose own configuration is not clear; (): the exact poses only
    goal_rotations=(),     # shares of the rotation tolerance by which the hand link is turned about each of its own
                           # axes, both ways, alone and with each of the 14 moves of the last goal_offsets share (the
                           # pose tolerance is a position AND a rotation tolerance; cuRobo's goal uses both)
    goal_improve=False,    # True: those candidates also for a pose whose own configuration is clear; the clearest wins
    goal_pick='gap',       # of those: 'gap' = the clearest, 'first' = the first clear one (smaller offsets first)
    goal_order='earliest',   # the order goals are tried in: 'earliest' pose first (as cuRobo's answer: the earliest
                           # reachable), 'latest', 'nearest' (to the start, largest joint difference), 'clearest'
    kp=9., kd=6.,          # the proposals' PD (critically damped, 3 rad/s)
    settle_kp=200.,        # 1/s^2, the PD that brings the arm from the target to the goal configuration (critically damped)
    settle_tol=(5e-4, 5e-3),   # rad, rad/s: where that PD ends (0.5 mrad on every joint: the hand within 2 mm at any pose)
    settle_s=10.,          # s, at most
    proposal='brake',      # the proposals: 'pd', or 'brake' = toward the goal at the speed that can still be braked
    brake_share=0.7,       # ... with this share of the acceleration limit
    max_decisions=400,     # of HERMES's controller per path (40 s)
    project_rows='box',    # the controller's decision: 'all' = Generator.project over every box of the game (about
                           # 30 ms per decision with 40 boxes); 'box' = the same steps of project (_rows, _levels,
                           # _choose) on the rows of the boxes within one step's reach of the position only (_project:
                           # no other row can be chosen, so the decisions are the same; a few ms each)
    max_plans=2,           # attempts per query (and per level) that reach BoxWorld.plan: no further one is started after
                           # them (status 'attempt limit'). (Until 2026-12-11 a 6 s wall-clock budget, which made the
                           # answer depend on the machine's load: about 2-3 plans.)
    budget_s=None,         # s, wall-clock per query and level, None: no limit (status 'time' when it ends a query)
    path_long=None,        # s (None: off; 10 since round 3): an accepted path that lasts longer than this is kept, and the following goals
                           # are planned as well (within max_plans + long_plans); the shortest accepted path is the
                           # answer. Every candidate is HERMES's own path to one of the poses and has passed the final
                           # sphere check at R; only which of them is returned changes (a later pose may be returned
                           # in place of an earlier one whose path is longer)
    long_plans=0,          # path_long: planned attempts allowed beyond max_plans once a long path is in hand
    check_tol=5e-4,        # m, the sphere tests' tolerance
    # --- round 4, the SAFE configuration (every default = the behaviour before; logging apart) ---
    path_tol=0.0,          # tier A, m: the tolerance of the two final checks of a path (swept obstacles at R, supports);
                           # None: check_tol. 0.0 = no point of an accepted path is nearer than R. (The start's own test
                           # in plan_pose keeps check_tol.)
    path_margin=0.0,       # tier B (stricter acceptance only), m: with g_k the gap of path point k beyond R, a path is
                           # accepted iff g_k >= min(path_margin, max(0, max_{j<=k} g_j)) - path_tol for every k: beyond
                           # R + path_margin once it has got there, and never nearer than it has been before that (a
                           # start nearer than the margin must back away). 0: the plain check g_k >= -path_tol. (The
                           # max(0, .) keeps the rule from ever being weaker than the plain check at R.)
    stay_within=0.35,      # tier C (shrinks the free set only), rad: a joint box that is not wholly inside
                           # [min(start, goal) - stay_within, max(start, goal) + stay_within] on every joint is not free
                           # (against scene parts the request does not carry: the route stays near the straight move).
                           # None: no bound. HERMES's certificate is unchanged: fewer boxes are called free.
    goal_band=0.010,       # tier B, m: poses whose chosen goal configuration is at least this far beyond R (and outside
                           # the supports) come first, in goal_order; the others after them, in goal_order. 0: goal_order
    tube_half=0.003,       # rad, logging only (never a filter): tube_share = the share of an accepted path's points whose
                           # joint box of this half-width is free at the full R by the sphere test's enclosure lemma
                           # (swept obstacles only); None: not computed
    free_test='spheres',   # the free test of a joint box that HERMES's router and boxes use. 'boxes': HERMES's own
                           # (hermes.robots.franka_cspace: the arm's boxes, grown by the enclosure, against obstacle
                           # boxes). 'spheres' (a planner-layer override, 2026-12-11): the same enclosure lemma for each
                           # sphere of the arm's cover against the swept parallelograms themselves (_sphere_hits): no
                           # box around the spheres, none around the obstacle. HERMES's bisection, cache, router, boxes
                           # and game are unchanged; the test's soundness is then this file's, not HERMES's kernel's
    free_first=False,      # free_test 'spheres': HERMES's own box test (compiled) is asked first, with the obstacle boxes
                           # at the growth of the far boxes; a joint box it accepts is free (its boxes contain the
                           # spheres and the grown parallelograms), the sphere test (NumPy) decides only the others
    relax_radius=0.15,     # rad (free_test 'spheres' only). None: a relaxation reduces the obstacles' growth everywhere
                           # (as with HERMES's boxes). A number: only for joint boxes that lie wholly within this
                           # distance (largest joint difference) of the start or of the goal configuration; every
                           # other box is tested at the full required distance R. (The relaxation exists because a
                           # whole cell around the start and around the goal must be free, and the arm is there only
                           # centimetres beyond R; away from the two ends nothing needs it.)
    start_zone=False,      # tier C (free_test 'spheres'). True: a start whose cell is not free at a relaxation gets a START
                           # ZONE: the joint boxes wholly within start_zone_radius of the start are tested at the growth
                           # R - z, z = what the start's own cell lacks (measured: the enclosure lemma's slack of that
                           # cell at R) + start_zone_extra; the growth may be negative (below the bare swept set). Inside
                           # the zone HERMES's certificate does NOT cover the distance R (nor 0): the final sphere check
                           # at R alone decides there. Outside the zone, and for a start whose cell is free, no change.
    goal_zone=False,       # tier C, the same at the goal: a target block that is not free at a relaxation (the goal
                           # configuration itself passes the exact check at R) gets a zone around the goal configuration
                           # at the growth R - what the block lacks - start_zone_extra. The same statement holds there.
    zone_at='last',        # 'last': the zones only at the last relaxation of `relax` (the ladder first, as without zones);
                           # 'any': at every relaxation
    zone_tests=None,       # tier A: the free-test limit of an attempt that uses a zone (None: attempt_tests)
    zone_moving=False,     # tier A switch of the tier-C zones: False (the default since round 3) = no start or goal zone for a request whose obstacle
                           # sweeps (largest |dv| above zone_dv): the request then ends 'no free cell at the start' as
                           # without zones and HACS holds while the obstacle passes (round 3, Isaac Lab moving sets)
    zone_dv=0.02,          # m: the sweep above which a request counts as moving (zone_moving, moving_path_max). Not 0:
                           # the static sets' requests carry the velocity estimate's noise (sweep up to 7.7 mm in the 804
                           # recorded ones; the moving sets' are 40 mm or more in 9 of 10)
    moving_path_max=4.0,   # tier A, s: a path for a moving request that lasts longer than this is not returned (status
                           # 'path longer than moving_path_max'); None: no bound. Nothing is shortened: HACS holds instead
    skip_same=True,        # tier B: an attempt that ended without planning (no free cell) is not repeated at a further
                           # relaxation whose growth is the same (R - relax floored at 0.1 mm: the same worlds)
    start_zone_radius=None,  # rad; None: relax_radius
    start_zone_extra=0.002,  # m
    start_zone_max=0.25,     # m: a start cell that lacks more than this gets no zone
    start_align=True,      # True: the grid is moved (the target block with it, by at most 1.25 eta per joint; the goal
                           # configuration stays inside the block) so that the start is not in the outermost eta cell
                           # of its coarse cell on any joint. Why: the outermost eta cell of a box's side holds no
                           # state of its controlled-invariant set (a disturbed axis at rest there cannot be kept
                           # inside), so a start that lies in it on a side where its box ends is 'not winning' although
                           # every box of the route is; with the grid aligned to the goal alone that is chance, 2 / (eta
                           # cells per cell) per joint (the 'not winning' of 2026-12-11; another goal: another grid)
    goal_shift=True,       # True: a goal whose centred target block is not free is tried with the block moved (the
                           # goal configuration stays inside it): along each joint by goal_shift_cells both ways
    goal_shift_cells=0.3,  # (with start_align's 1.25 eta the goal stays inside the block)
    handover_tests=5000,   # tier C (prepare-then-hand-over, handover below): the free tests HERMES's own BoxWorld.refresh
                           # may use on a kept world at handover; more: the kept world is dropped and a fresh plan made
    exec_settle_tol=(2e-3, 0.02),   # closed-loop execution (step(); hacs/core/spec.py detour_exec 'controller'): rad, rad/s
                           # from the goal configuration at which the settle PD, run from the measured state, ends
                           # ('arrived'); wider than settle_tol, which the follower's own error would not let it reach
    exec_settle_s=3.0,     # s, at most, of that settle (then 'arrived' with settle_cut)
    track_dq=0.,           # rad: a joint tracking-error bound; > 0: every joint box of the free test grown by it
                           # (the box test's h + track_dq in HERMES's enclosure lemma: certified at the margin with
                           # every configuration within track_dq of a box). 0: HERMES's own certificate
    fallback=None,         # a dict of CFG fields: a second level of settings (e.g. a finer kind and cell), searched
                           # when the first ends without a path and with a status in fallback_on
    fallback_on=('no free cell at the start',),
    # --- v2 screen (2026-12-12, offline replay screen only; NOT used by any evaluation). Every key below is OFF by
    # default: with none of them set, plan_pose takes the unchanged stage-3 code path (byte-identical answers). ---
    escalate=(),           # ordered CFG overlays (dicts), each merged onto the level-0 settings (not onto each other):
                           # extra levels tried in turn, within the same request, after a refusal whose status is in
                           # escalate_on. The answering level is logged (stats 'level': 0 = the settings themselves,
                           # 1.. = the fallback / escalate levels in order; attempts carry 'level' as before). An overlay
                           # that sets a goal field (GOAL_FIELDS) gets goals of its own; otherwise level 0's are reused
    escalate_on=('no free cell at the start', 'no free cell at the goal', 'nearer than the required distance', 'no route',
                 'not winning', 'router limit', 'attempt limit', 'no clear configuration'),   # (the cell,
                           # margin and route refusals. Review 2026-12-12: without 'nearer than the required distance' a
                           # C4 level-0 / C1 level-1 margin refusal never reaches a path_margin-0 level)
    goal_widen_on_refusal=None,   # None: off. A dict of goal fields (GOAL_FIELDS) or True (= GOAL_WIDEN): when the request
                           # (after any escalation) ends with a status in goal_widen_on, the goals are rebuilt with
                           # these fields and every level is searched again with them (stats 'widened', 'goals_widened').
                           # Every candidate is still accepted only within the pose tolerance (cuRobo's 20 mm / 0.2 rad
                           # in HACS, hacs/core/spec.py detour_pose_tolerance)
    goal_widen_on=('no clear configuration',),
    ik_seeds=0,            # goal candidates (goal_offsets / goal_rotations): this many further IK seeds per candidate,
                           # q0 + uniform(+-ik_seed_rad) per joint (generator seeded with `seed`), the posture term at q0;
                           # all seeds' candidates of a pose compete (goal_pick). 0: one seed (q0), as before
    ik_seed_rad=0.3,       # rad
    shortcut=None,         # None: off. 'R' or 'box': a post-pass on the accepted path (CERTIFICATE-WEAKENING): greedy
                           # shortcutting of the joint path [q0, path] (farthest reachable vertex from each vertex, then
                           # the same over the new vertices, shortcut_rounds rounds), each straight joint segment
                           # accepted only if 'R': every point of it, interpolated so that no sphere moves more than
                           # shortcut_step between two tested points, is at least R from the swept obstacles (with
                           # path_margin > 0: that rule, along the dense points) and outside the supports (the
                           # adapter's sphere test, _gap / _support_gap); 'box': it lies in
                           # the union of the free boxes of HERMES's world of that answer (consecutive interpolated
                           # points, shortcut_box_step apart, share a box; boxes are convex). Then time-optimal
                           # rest-to-rest retiming of the polyline within kind v_max / a_max (HACS's detour limits),
                           # and the adapter's final checks (swept obstacles at R with path_tol / path_margin,
                           # supports) on the new trajectory. Kept only if it passes and is shorter in time; the
                           # answer's tier becomes 'shortcut' ('R') or 'tube' ('box') with 'cert_tier' = the tier of
                           # the HERMES path it replaced: NEVER counted as controller-certified (HERMES's controller did
                           # not produce it)
    shortcut_step=0.002,   # m, 'R': the largest motion of any sphere centre between two densely tested points (between
                           # them the gap can be at most shortcut_step / 2 below the tested one)
    shortcut_margin=0.0,   # m, 'R' (review 2026-12-12): a shortcut segment replacing the HERMES path's points i..j must
                           # keep every dense point at least min(shortcut_margin, the smallest gap of HERMES's points i..j)
                           # beyond R (minus path_tol): never nearer than the HERMES stretch it replaces, and at least the
                           # margin where that stretch was; the final check on the retimed path likewise with the HERMES
                           # path's smallest gap. 0: the gap rule alone (R, path_margin), as before
    shortcut_box_step=0.005,   # rad (largest joint), 'box': interpolation step
    shortcut_rounds=3,     # rounds of the greedy pass (a round over the vertices of the previous one; stops when unchanged)
    v2_static_only=True,   # the v2 keys act on static requests only (largest |dv| <= zone_dv); a moving request is
                           # answered by the unchanged code path
)
GOAL_FIELDS = ('goal_offsets', 'goal_rotations', 'goal_improve', 'goal_pick', 'goal_order', 'goal_band', 'ik_seeds', 'ik_seed_rad')
GOAL_WIDEN = dict(goal_offsets=(0.5, 0.95), goal_rotations=(0.5, 0.95), ik_seeds=2)   # goal_widen_on_refusal True:
                           # hand link moved up to 0.95 x the position tolerance, turned up to 0.95 x the rotation tolerance
                           # (19 mm / 0.19 rad of cuRobo's 20 mm / 0.2 rad), 3 IK seeds
DT = 0.025                 # s, the dense trajectory's step (as cuRobo's)
# an attempt's reasons, by how far it got (a query's status: the furthest of its attempts')
STAGES = ('no free cell at the start', 'no free cell at the goal', 'no route', 'router limit', 'not winning',
          'left the winning set', 'not arrived', 'not settled', 'joint limit', "collision in HERMES's model",
          'into a support', 'nearer than the required distance', 'ok')
# the 14 directions the hand link is moved in for a goal inside the pose tolerance (axes and diagonals, base frame)
BALL = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) in (1, 3)], float)
BALL /= np.linalg.norm(BALL, axis=1, keepdims=True)


def _rotation(w):
    """The rotation matrix of the rotation vector w (3,)."""
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / angle
    K = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + np.sin(angle) * K + (1. - np.cos(angle)) * K @ K


def _router(BoxWorld):
    """hermes.world.BoxWorld with the choice among its own two routers of CFG route_tries (route_tries 0: BoxWorld
    itself). Nothing else of BoxWorld is changed: plan() covers the route returned and solves the game."""
    class Routed(BoxWorld):
        tries, seed0, by, cs, route_tests, cover_reserve, trace = 0, 0, None, None, None, None, None

        def _note(self, what, n=None):
            if self.trace is not None and self.cs is not None:
                self.trace.append([what, int(self.cs.tests)] + ([] if n is None else [int(n)]))

        def _more(self, search, cap):
            """A further route (search()) once one is found, under the limit of route_tests: (route or None, the limit
            ended it). The attempt's own limits still raise."""
            cs = self.cs
            if cap is None or cs is None:
                return search(), False
            if cs.tests >= cap:
                return None, True
            outer = cs.guard
            cs.guard = (cap if outer is None or outer[0] is None else min(cap, outer[0]), None if outer is None else outer[1])
            try:
                return search(), False
            except _RouterLimit:
                if outer is not None and ((outer[0] is not None and cs.tests > outer[0])
                                          or (outer[1] is not None and time.perf_counter() > outer[1])):
                    raise
                return None, True
            finally:
                cs.guard = outer

        def route(self, start, goal_anchors):
            if not self.tries:
                return super().route(start, goal_anchors)
            self.by, best, stop = None, None, False
            began = self.cs.tests if self.cs is not None else 0

            def cap():                         # the free-test count at which the search for a shorter route ends
                caps = [] if self.route_tests is None else [began + self.route_tests]
                guard = None if self.cs is None else self.cs.guard
                if self.cover_reserve is not None and guard is not None and guard[0] is not None:
                    caps.append(guard[0] - int(self.cover_reserve * len(best)))    # (what covering the best route may take)
                return min(caps) if caps else None
            if goal_anchors:
                least = min(sum(abs(g[i] - start[i]) for i in range(self.D)) for g in goal_anchors) + 1
                self._note('route', least)
                for i in range(self.tries):
                    self.rng = np.random.default_rng(self.seed0 + i)
                    if best is None:                                       # (the first route: the attempt's limits only)
                        r = BoxWorld.route_rrt(self, start, goal_anchors)
                    else:
                        r, stop = self._more(lambda: BoxWorld.route_rrt(self, start, goal_anchors), cap())
                    self._note(f'rrt {self.seed0 + i}', -2 if stop else -1 if r is None else len(r))
                    if r is None:                                          # (its iterations used up: so would the next)
                        break
                    if best is None or len(r) < len(best):
                        best, self.by = r, f'rrt {self.seed0 + i}'
                    if len(best) <= least:
                        break
            if best is None:
                r = BoxWorld.route(self, start, goal_anchors)
                self._note('astar', -1 if r is None else len(r))
                best, self.by = r, None if r is None else 'astar'
            elif len(best) > least and not stop:
                r, stop = self._more(lambda: BoxWorld.route(self, start, goal_anchors), cap())
                self._note('astar', -2 if stop else -1 if r is None else len(r))
                if r is not None and len(r) < len(best):
                    best, self.by = r, 'astar'
            self.failed = best is None
            return best

        def cover(self, route, only=None):
            self._note('cover' if only is None else 'repair', len(self.boxes))
            try:
                return super().cover(route, only)
            finally:
                self._note('covered', len(self.boxes))

        def route_rrt(self, start, goal_anchors):
            if self.tries and getattr(self, 'failed', False):              # (plan() asks RRT again after route() fails)
                return None
            return super().route_rrt(start, goal_anchors)
    return Routed


class _RouterLimit(Exception):
    """An attempt's free tests went beyond attempt_tests or attempt_s (raised by the free-test callback)."""


def _merge(base, *overrides):
    """CFG fields overridden (kind: field by field); a field CFG does not have raises."""
    out = dict(base)
    for over in overrides:
        unknown = sorted(set(over) - set(CFG))
        if unknown:
            raise ValueError(f'HermesArm settings {unknown}: not fields of hacs/core/hermes_arm.py CFG')
        for k, v in over.items():
            out[k] = dict(out[k], **v) if k == 'kind' else v
    return out


def settings():
    """What a HERMES run depends on besides hacs/core/spec.py, for the run's record (hacs sim eval meta 'planner'; the
    planner server is spawned by the evaluating process and inherits its environment): the settings as HermesArm
    resolves them (CFG and HACS_HERMES_CFG), HERMES_THREADS, and content hashes of the HERMES source in
    HACS_HERMES_PATH and of this file (neither is identified by the repository's commit while they are not in it)."""
    import hashlib
    from pathlib import Path
    path = os.environ.get('HACS_HERMES_PATH')
    h = hashlib.sha256()
    for f in (sorted((Path(path) / 'hermes').rglob('*.py')) if path else []):   # (the package alone: the same on any machine)
        h.update(f.read_bytes())
    return dict(cfg=_merge(CFG, json.loads(os.environ.get('HACS_HERMES_CFG') or '{}')), threads=os.environ.get('HERMES_THREADS'),
                source=path, source_sha=h.hexdigest()[:12] if path else None,
                adapter_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12])


def _load_hermes():
    path = os.environ.get('HACS_HERMES_PATH')
    if path and path not in sys.path:
        sys.path.insert(0, path)
    import torch
    from hermes.axis import AxisKind
    from hermes.generator import Generator
    from hermes.robots import franka, franka_cspace
    from hermes.world import BoxWorld
    return torch, AxisKind, Generator, franka, franka_cspace, BoxWorld


def _cover_cspace(franka_cspace, torch, bodies, obstacles, lo, cell, margin=1e-6, budget=256):
    """hermes.robots.franka_cspace.FrankaCSpace with the bodies' boxes given (its constructor takes HERMES's own link
    and hand boxes): bodies = 8 lists of (lo, hi) boxes, bodies 0-6 in the frames of joints 1-7, body 7 in the TCP frame.
    The rest of its constructor, unchanged."""
    from hermes import native
    from hermes.sets import _corners
    cls = franka_cspace.FrankaCSpace
    self = cls.__new__(cls)
    self.lo = np.asarray(lo, dtype=np.float64)
    self.cell, self.margin, self.device = float(cell), float(margin), torch.device('cpu')
    dt = torch.float64
    self.obs = [(torch.tensor(a, dtype=dt), torch.tensor(b, dtype=dt)) for a, b in obstacles]
    self.boxes = bodies
    self.lo_b = [torch.tensor([b[0] for b in bs], dtype=dt) for bs in self.boxes]
    self.hi_b = [torch.tensor([b[1] for b in bs], dtype=dt) for bs in self.boxes]
    self.corners = [torch.cat([_corners(lo_, hi_) for lo_, hi_ in bs]) for bs in self.boxes]
    self.L = self._levers()
    self.C = torch.cat(self.corners)
    self.body_of = torch.cat([torch.full((c.shape[0],), j) for j, c in enumerate(self.corners)])
    n_bodies = franka_cspace.N_BODIES
    self.moves = torch.tensor([[k <= min(j, 6) for j in range(n_bodies)] for k in range(7)])
    L0 = np.where(np.isfinite(self.L), self.L, 0.0)
    self.L0 = torch.tensor(L0)
    self.U = torch.triu(torch.ones(7, 7, dtype=torch.float64), diagonal=1)
    self.mid = torch.cat([0.5 * (lo_ + hi_) for lo_, hi_ in zip(self.lo_b, self.hi_b)])
    self.half = torch.cat([0.5 * (hi_ - lo_) for lo_, hi_ in zip(self.lo_b, self.hi_b)])
    self.box_body = torch.cat([torch.full((lo_.shape[0],), j) for j, lo_ in enumerate(self.lo_b)])
    self._nat = {'C': self.C.numpy().copy(), 'body_of': self.body_of.numpy().astype(np.int64),
                 'mid': self.mid.numpy().copy(), 'half': self.half.numpy().copy(),
                 'box_body': self.box_body.numpy().astype(np.int64), 'L0': self.L0.numpy().copy(),
                 'moves': self.moves.numpy().astype(np.uint8)}
    for k in list(self._nat):
        self._nat['p' + k] = self._nat[k].ctypes.data
    self._nat['nC'], self._nat['nNB'] = self.C.shape[0], self.mid.shape[0]
    self._obs_np = {}
    self._nt = native.threads()
    self.budget = int(budget)
    self.cache, self.cache_ver = {}, {}
    self.ver = [0] * len(self.obs)
    self.tests = 0
    return self


def _quad_distance(points, c, u, w):
    """hacs/core/detour.py _quad_distance (imported there with the baselines): distances (P, B) from points to the
    parallelograms c + s u + t w."""
    from .detour import _quad_distance as f
    return f(points, c, u, w)


def _quad_kernel(c, u, w):
    """hacs/core/detour.py _quad_distance for fixed parallelograms: points (P, 3) -> distances (P, B), the same arithmetic
    per element (what depends on the parallelograms alone is computed once; the four edges go through one stacked
    call in place of four; np.linalg.norm written out). The sphere test calls it tens of thousands of times per plan
    with a handful of points, where the cost is the number of NumPy calls (about 80 there, about 25 here)."""
    uu, uw, ww = (u * u).sum(1), (u * w).sum(1), (w * w).sum(1)
    det = uu * ww - uw * uw
    flat = det > 1e-12 * np.maximum(uu * ww, 1e-30)
    den = np.where(flat, det, 1.)
    c_, u_, w_ = c[None], u[None], w[None]
    a4 = np.stack([c, c + w, c, c + u])[None]                              # (1, 4, B, 3): the edges' first ends
    ab4 = np.stack([c + u, c + w + u, c + w, c + u + w]) - a4[0]           # (4, B, 3)
    den4 = np.maximum((ab4 * ab4).sum(2), 1e-12)[None]
    ab4_ = ab4[None]
    none_flat = not flat.any()

    def distance(points):
        x = points[:, None, None] - a4                                     # (P, 4, B, 3)
        t4 = np.einsum('pebk,ebk->peb', x, ab4) / den4
        y = points[:, None, None] - (a4 + np.clip(t4, 0., 1.)[..., None] * ab4_)
        edges = np.sqrt(np.add.reduce(y * y, axis=-1)).min(1)              # (P, B)
        if none_flat:                                                      # (segments and points: never inside)
            return edges
        d = points[:, None] - c_
        du, dw = np.einsum('pbk,bk->pb', d, u), np.einsum('pbk,bk->pb', d, w)
        s = np.where(flat, (ww * du - uw * dw) / den, -1.)
        t = np.where(flat, (uu * dw - uw * du) / den, -1.)
        inside = (s >= 0.) & (s <= 1.) & (t >= 0.) & (t <= 1.)
        if not inside.any():
            return edges
        z = d - s[..., None] * u_ - t[..., None] * w_
        return np.where(inside, np.sqrt(np.add.reduce(z * z, axis=-1)), edges)
    distance.consts = [np.ascontiguousarray(x, np.float64) for x in (a4[0], ab4, den4[0], c, u, w, uu, uw, ww, den)] + [np.ascontiguousarray(flat, np.uint8)]
    return distance


_SPHERES_CPP = r"""
// hacs/core/hermes_arm.py _sphere_hits, the part after the frames: the same operations in the same order as the NumPy
// reference there (built by hermes.native.build: IEEE rounding per operation, no fused multiply-adds, no reordering).
#include <cmath>
#include <cstdint>
static inline double sum3(double a, double b, double c) { return SUM3; }
static inline double dot3(double a, double b, double c) { return DOT3; }
static inline double seg(const double* p, const double* a, const double* ab, double den) {
    double t = dot3((p[0] - a[0]) * ab[0], (p[1] - a[1]) * ab[1], (p[2] - a[2]) * ab[2]) / den;
    t = t > 0. ? t : 0.;
    t = t < 1. ? t : 1.;
    double y0 = p[0] - (a[0] + t * ab[0]), y1 = p[1] - (a[1] + t * ab[1]), y2 = p[2] - (a[2] + t * ab[2]);
    return std::sqrt(sum3(y0 * y0, y1 * y1, y2 * y2));
}
struct Quads { long B; const double *a4, *ab4, *den4, *c, *u, *w, *uu, *uw, *ww, *den; const unsigned char* flat; };
static inline double quad(const Quads& Q, const double* p, long b) {
    double e = seg(p, Q.a4 + 3 * b, Q.ab4 + 3 * b, Q.den4[b]);
    for (long k = 1; k < 4; ++k) {
        double x = seg(p, Q.a4 + 3 * (k * Q.B + b), Q.ab4 + 3 * (k * Q.B + b), Q.den4[k * Q.B + b]);
        e = x < e ? x : e;
    }
    if (!Q.flat[b]) return e;
    const double *c = Q.c + 3 * b, *u = Q.u + 3 * b, *w = Q.w + 3 * b;
    double d0 = p[0] - c[0], d1 = p[1] - c[1], d2 = p[2] - c[2];
    double du = dot3(d0 * u[0], d1 * u[1], d2 * u[2]), dw = dot3(d0 * w[0], d1 * w[1], d2 * w[2]);
    double s = (Q.ww[b] * du - Q.uw[b] * dw) / Q.den[b], t = (Q.uu[b] * dw - Q.uw[b] * du) / Q.den[b];
    if (!(s >= 0. && s <= 1. && t >= 0. && t <= 1.)) return e;
    double z0 = d0 - s * u[0] - t * w[0], z1 = d1 - s * u[1] - t * w[1], z2 = d2 - s * u[2] - t * w[2];
    return std::sqrt(sum3(z0 * z0, z1 * z1, z2 * z2));
}
extern "C" void hacs_sphere_hits(long M, long S, long B, long K, long NF, const double* F, const double* C, const double* second,
        const double* q, const double* hh, const int64_t* frame, const double* radius, double margin,
        const double* a4, const double* ab4, const double* den4, const double* qc, const double* qu, const double* qw,
        const double* uu, const double* uw, const double* ww, const double* den, const unsigned char* flat,
        const double* mid, const double* reach, const double* grow, const double* grow_far, const double* far_q, double far_r,
        const double* sup_lo, const double* sup_hi, int64_t* out, double* need_out, double* value_out) {
    Quads Q{B, a4, ab4, den4, qc, qu, qw, uu, uw, ww, den, flat};
    for (long m = 0; m < M; ++m) {
        const double *Fm = F + 112 * m, *h = hh + 7 * m;
        const double* g = grow;
        if (NF > 0) {                                  // a box not wholly near the start or the goal: the far growth
            bool near = false;
            for (long n = 0; n < NF && !near; ++n) {
                bool all = true;
                for (long j = 0; j < 7; ++j) all = all && (std::fabs(q[7 * m + j] - far_q[7 * n + j]) + h[j] <= far_r);
                near = all;
            }
            if (!near) g = grow_far;
        }
        bool hit = false;
        for (long s = 0; s < S && (!hit || value_out); ++s) {
            const double* c = C + 3 * (m * S + s);
            double delta = 0.;
            for (long k = 0; k <= frame[s] && k < 7; ++k) {
                const double* T = Fm + 16 * k;
                double rx = c[0] - T[3], ry = c[1] - T[7], rz = c[2] - T[11], zx = T[2], zy = T[6], zz = T[10];
                double cx = ry * zz - rz * zy, cy = rz * zx - rx * zz, cz = rx * zy - ry * zx;
                double rho = std::sqrt(cx * cx + cy * cy + cz * cz);
                delta += h[k] * (rho + second[(m * 7 + k) * S + s]);
            }
            double need = radius[s] + delta + margin;
            if (need_out) need_out[m * S + s] = need;
            bool cand = value_out != nullptr;
            for (long b = 0; b < B && !cand; ++b) {
                double e0 = c[0] - mid[3 * b], e1 = c[1] - mid[3 * b + 1], e2 = c[2] - mid[3 * b + 2];
                cand = std::sqrt(e0 * e0 + e1 * e1 + e2 * e2) - need <= reach[b];
            }
            if (cand)
                for (long b = 0; b < B; ++b) {
                    double v = quad(Q, c, b) - need - g[b];
                    if (value_out) value_out[(m * S + s) * B + b] = v;
                    hit = hit || v <= 0.;
                }
            for (long k = 0; k < K; ++k) {
                const double *lo = sup_lo + 3 * k, *hi = sup_hi + 3 * k;
                double x[3];
                for (int i = 0; i < 3; ++i) {
                    double a = lo[i] - c[i], b2 = c[i] - hi[i];
                    a = a >= b2 ? a : b2;
                    x[i] = a >= 0. ? a : 0.;
                }
                hit = hit || std::sqrt(sum3(x[0] * x[0], x[1] * x[1], x[2] * x[2])) - need <= 0.;
            }
        }
        out[m] = hit;
    }
}
"""


def _sphere_kernel():
    """The compiled sphere test, or None (NumPy then): HERMES's native kernels are off, the compiler fails, or its
    numbers are not bit for bit those of the NumPy reference on this machine. NumPy's einsum adds the three products of
    a dot product in an order of its own ((a + c) + b here), so the order is found by trial on random frames, spheres
    and parallelograms (every value of need and of distance - need - growth compared), and no order found means None."""
    import ctypes
    from hermes import native
    if not native.enabled():
        return None
    V, L, D = ctypes.c_void_p, ctypes.c_long, ctypes.c_double
    ptr = lambda x: x.ctypes.data
    rng = np.random.default_rng(0)
    cases = []
    for trial in range(24):
        M, S, B = 3, 24, 1 + trial % 4
        F, c, hh = rng.uniform(-1, 1, (M, 7, 4, 4)), rng.uniform(-1, 1, (M, S, 3)), rng.uniform(0, 0.09, (M, 7))
        frame, radius, L0 = np.sort(rng.integers(0, 7, S)).astype(np.int64), rng.uniform(0.03, 0.1, S), rng.uniform(0, 1, (7, S))
        a, u, w = rng.uniform(-1, 1, (B, 3)), rng.uniform(-.5, .5, (B, 3)), rng.uniform(-.3, .3, (B, 3))
        if trial % 3 == 1:
            w[:] = 0.
        c[:, :S // 2] = a[0] + rng.uniform(0, 1, (M, S // 2, 1)) * u[0] + rng.uniform(0, 1, (M, S // 2, 1)) * w[0] + rng.normal(0, .05, (M, S // 2, 3))
        grow = rng.uniform(1e-4, 0.05, B)
        rel, z = c[:, :, None] - F[:, None, :, :3, 3], F[:, None, :, :3, 2]            # (the reference: _sphere_hits)
        rx, ry, rz, zx, zy, zz = rel[..., 0], rel[..., 1], rel[..., 2], z[..., 0], z[..., 1], z[..., 2]
        cx, cy, cz = ry * zz - rz * zy, rz * zx - rx * zz, rx * zy - ry * zx
        second = np.einsum('ki,mi,is->mks', np.triu(np.ones((7, 7)), 1), hh, L0)
        delta = (hh[:, :, None] * (np.sqrt(cx * cx + cy * cy + cz * cz).transpose(0, 2, 1) + second) * (np.arange(7)[:, None] <= frame[None])[None]).sum(1)
        need = radius[None] + delta + 1e-6
        value = _quad_distance(c.reshape(-1, 3), a, u, w).reshape(M, S, -1) - need[:, :, None] - grow[None, None]
        cases.append((M, S, B, F, c, second, hh, frame, radius, _quad_kernel(a, u, w).consts, np.ascontiguousarray(a), grow, need, value))
    for dot in ('(a + c) + b', '(a + b) + c', 'a + (b + c)'):
        try:
            f = native.build('hacs_spheres', _SPHERES_CPP.replace('SUM3', '(a + b) + c').replace('DOT3', dot)).hacs_sphere_hits
        except Exception:
            return None
        f.argtypes, f.restype = [L] * 5 + [V] * 7 + [D] + [V] * 16 + [D] + [V] * 5, None
        same = True
        for M, S, B, F, c, second, hh, frame, radius, consts, mid, grow, need, value in cases:
            out, need_, value_ = np.empty(M, np.int64), np.empty((M, S)), np.empty((M, S, B))
            f(M, S, B, 0, 0, ptr(F), ptr(c), ptr(second), ptr(hh), ptr(hh), ptr(frame), ptr(radius), 1e-6, *[ptr(x) for x in consts],
              ptr(mid), ptr(grow), ptr(grow), ptr(grow), ptr(grow), 0., ptr(grow), ptr(grow), ptr(out), ptr(need_), ptr(value_))
            same = same and np.array_equal(need_, need) and np.array_equal(value_, value) and np.array_equal(out > 0, (value <= 0.).any((1, 2)))
        if same:
            return f
    return None


class HermesArm:
    """HERMES's planner for the environment's arm, with CuroboArm's interface (plan_pose, hand_pose, support,
    reset_seed, dense, dt)."""

    def __init__(self, robot, tolerance=(0.005, 0.05), waypoint_rad=0.05, **cfg):
        torch, AxisKind, Generator, franka, franka_cspace, BoxWorld = _load_hermes()
        self.torch, self.AxisKind, self.Generator, self.franka = torch, AxisKind, Generator, franka
        self.franka_cspace, self.BoxWorld = franka_cspace, _router(BoxWorld)
        self.cfg = _merge(CFG, json.loads(os.environ.get('HACS_HERMES_CFG') or '{}'), cfg)
        self.robot, self.tolerance, self.waypoint_rad = robot, tuple(map(float, tolerance)), float(waypoint_rad)
        # the settings' levels: the first, and CFG fallback's (each with its kind, engine and target size)
        self.levels = [self._level(self.cfg)]
        if self.cfg['fallback']:
            self.levels.append(self._level(_merge(self.cfg, dict(self.cfg['fallback'], fallback=None))))
            self.levels[-1]['on'] = tuple(self.cfg['fallback_on'])         # (v2 path: what leads to this level)
        for over in self.cfg['escalate']:                                  # (v2: escalation levels; the engine is shared
            level = self._level(_merge(self.cfg, dict(over, fallback=None, escalate=())), like=self.levels[0])   # when the kind is)
            level.update(on=tuple(self.cfg['escalate_on']), goals_own=bool(set(over) & set(GOAL_FIELDS)))
            self.levels.append(level)
        self._use(self.levels[0])
        self.support, self.dt, self.dense = [], DT, None
        self.hand_index = robot.link_names.index(robot.hand_link) if robot.hand_link is not None else None
        self.offset = np.asarray(getattr(robot, 'joint_offset', np.zeros(7)), float)
        lim = np.asarray(franka.JOINT_LIMITS, float)
        lo, hi = np.asarray(robot.q_limits, float)
        m = self.cfg['limit_margin']
        # the joint limits (the arm model's within HERMES's; a path stays inside them), and the goals' range
        self.lim_lo, self.lim_hi = np.maximum(lo + self.offset, lim[:, 0]), np.minimum(hi + self.offset, lim[:, 1])
        self.lo, self.hi = self.lim_lo + m, self.lim_hi - m
        self.base = tuple(np.asarray(x, float) for x in robot.base_pose())
        self._calibrate()
        from .detour import hand_spheres
        s = robot.spheres
        self.is_hand = hand_spheres(robot)
        # the spheres fixed to the arm, in their joint frames (the fingers' are placed at each plan's opening)
        self.fixed = np.flatnonzero(~s.finger)
        self.frame = np.array([self.link_frame[i][0] for i in s.link])
        self.local = np.array([self.link_frame[i][1][:3, :3] @ c + self.link_frame[i][1][:3, 3] for i, c in zip(s.link, s.local)])
        self.stats = []
        self._accepted, self.kept = {}, None                        # (closed-loop execution: plan_pose, step)
        began = time.perf_counter()                                 # the kernels compile on first use
        mid = (self.lo + self.hi) / 2 - self.offset
        far = np.array([[5., 5., 5.]])
        self.plan_pose(mid, [self.hand_pose(mid + 0.05, np.zeros(2))], np.zeros(2), far, far, np.zeros((1, 3)), np.array([0.05]))
        self.warmup_s = time.perf_counter() - began
        self.warmup_s += self._warm()                               # (one detour-style request, as CuroboArm's warm-up)
        self.stats = []

    def _level(self, cfg, like=None):
        """One level of settings: its kind, the kind's engine (one per level: its fixpoints are memoised) and the
        target's size in coarse cells. Raises for settings the adapter cannot run. like (v2 escalation): a level whose
        kind, engine and target size are reused when kind, cell and target_cells are the same."""
        torch = self.torch
        if cfg['max_obstacles'] > 62:
            raise ValueError(f"max_obstacles {cfg['max_obstacles']}: HERMES's obstacle bit mask holds 62")
        if not cfg['support_relax'] or not cfg['relax']:
            raise ValueError('relax and support_relax need at least one level (0.)')
        for name, values in (('start_blocked', ('relax', 'goal', 'last')), ('goal_pick', ('gap', 'first')),
                             ('goal_order', ('earliest', 'latest', 'nearest', 'clearest')), ('proposal', ('pd', 'brake')),
                             ('free_test', ('boxes', 'spheres')), ('search', ('relax', 'goal')),
                             ('project_rows', ('all', 'box')),
                             ('zone_at', ('last', 'any'))):
            if cfg[name] not in values:
                raise ValueError(f'{name} {cfg[name]!r}: one of {values}')
        if cfg['shortcut'] not in (None, 'R', 'box'):
            raise ValueError(f"shortcut {cfg['shortcut']!r}: one of (None, 'R', 'box')")
        if like is not None and all(cfg[k] == like['cfg'][k] for k in ('kind', 'cell', 'target_cells')):
            return dict(cfg=cfg, kind=like['kind'], engines=like['engines'], need=like['need'], port=like['port'])
        kind = self.AxisKind.from_acceleration_bound(**cfg['kind'])
        sub = kind.dt / DT          # (the rollout samples a decision at DT: another dt would not be HERMES's successor)
        if sub < 1 - 1e-9 or abs(sub - round(sub)) > 1e-9:
            raise ValueError(f'kind dt = {kind.dt} s must be a whole multiple of the dense step DT = {DT} s')
        cells = cfg['cell'] / kind.eta
        if abs(cells - round(cells)) > 1e-9:
            raise ValueError(f"cell {cfg['cell']} is not a multiple of the kind's eta {kind.eta}")
        cells = int(round(cells))
        engines = self.Generator({'joint': kind}).engines
        eng = engines['joint']
        # the kind's smallest port, in eta cells (BoxWorld._min_port)
        port = next(n for n in range(1, 4096) if bool(eng.invariant(torch.ones(n, dtype=torch.bool)).any()))
        need = cfg['target_cells']
        if need is None:
            # a target of one coarse cell inside a wider free box: does it hold a controlled-invariant set? (Else
            # HERMES gives the box no target and every plan ends 'not winning': default kind, cell <= 0.02; 2026-12-11)
            inside = torch.zeros(cells + 2 * port, eng.nv, dtype=torch.bool)
            inside[port:port + cells] = True
            one = bool(eng.invariant(torch.ones(cells + 2 * port, dtype=torch.bool), inside).any())
            need = 1 if one else max(1, int(np.ceil(port / cells - 1e-9)))
        return dict(cfg=cfg, kind=kind, engines=engines, need=int(need), port=port * kind.eta)

    def _use(self, level):
        self.cfg, self.kind, self.engines, self.need = level['cfg'], level['kind'], level['engines'], level['need']

    # ------------------------------------------------------------------------------------------------ kinematics
    def _frames(self, Q):
        """HERMES's joint frames (N, 7, 4, 4) and TCP frames (N, 4, 4) at the environment's joint angles Q (N, 7), in
        the arm's base frame."""
        frames, _, tcp = self.franka.forward(self.torch.as_tensor(np.atleast_2d(Q) + self.offset, dtype=self.torch.float64))
        return np.stack([f.numpy() for f in frames], 1), tcp.numpy()

    def _calibrate(self):
        """Each link of the environment's arm model as a fixed transform in one of HERMES's joint frames, found at
        random configurations; raises when a link is fixed to none of them (a different arm)."""
        robot, (x0, r0) = self.robot, self.base
        rng = np.random.default_rng(0)
        Q = rng.uniform(self.lo, self.hi, (6, 7)) - self.offset
        F, tcp = self._frames(Q)
        poses = [robot.link_poses(np.r_[q, 0.02, 0.02]) for q in Q]
        self.link_frame = []
        for i, name in enumerate(robot.link_names):
            L = np.tile(np.eye(4), (len(Q), 1, 1))
            for n, (pos, rot) in enumerate(poses):
                L[n, :3, :3], L[n, :3, 3] = r0.T @ rot[i], (pos[i] - x0) @ r0
            found = None
            for k in range(6, -1, -1):
                T = np.linalg.inv(F[:, k]) @ L
                if np.abs(T - T[0]).max() < 1e-4:
                    found = (k, T.mean(0))
                    break
            if found is None:
                raise RuntimeError(f"HERMES's Franka kinematics do not match this arm (link {name})")
            self.link_frame.append(found)
        if self.hand_index is None or self.link_frame[self.hand_index][0] != 6:
            raise RuntimeError("the arm's hand link is not fixed to joint 7")
        # the hand link's frame in HERMES's TCP frame (the inverse kinematics' target)
        self.tcp_from_hand = np.linalg.inv(self.link_frame[self.hand_index][1]) @ (np.linalg.inv(F[0, 6]) @ tcp[0])
        self.tcp_in_7 = np.linalg.inv(F[0, 6]) @ tcp[0]

    def hand_pose(self, q, fingers):
        """World pose (position, rotation) of the hand link at arm joints q (as CuroboArm.hand_pose)."""
        pos, rot = self.robot.link_poses(np.r_[q, fingers])
        return pos[self.hand_index], rot[self.hand_index]

    def reset_seed(self):
        """(Nothing to reset: a plan depends on its inputs only; the router's random generator is seeded per plan.)"""

    # ------------------------------------------------------------------------------------------------ the problem
    def _spheres(self, q0, fingers, hand_extra):
        """The arm's spheres as (joint frame 0-6, centre in that frame, radius): the fixed ones, and the fingers' at
        this opening (in joint 7's frame)."""
        s = self.robot.spheres
        frame, local = self.frame.copy(), self.local.copy()
        radius = s.radius + hand_extra * self.is_hand
        if s.finger.any():
            F, _ = self._frames(q0)
            x0, r0 = self.base
            c = (s.centres(np.r_[q0, fingers])[s.finger] - x0) @ r0
            inv = np.linalg.inv(F[0, 6])
            frame[s.finger], local[s.finger] = 6, c @ inv[:3, :3].T + inv[:3, 3]
        return frame, local, radius

    def _bodies(self, frame, local, radius):
        """HERMES's bodies: per joint frame, boxes that contain runs of spheres (consecutive spheres of one link and
        radius, the run at most arm_piece long); the TCP body: one millimetre at the hand link's origin."""
        s, piece = self.robot.spheres, self.cfg['arm_piece']
        bodies = [[] for _ in range(8)]
        run = []

        def close():
            if run:
                c, r = local[run], radius[run][:, None]
                bodies[frame[run[0]]].append((tuple((c - r).min(0)), tuple((c + r).max(0))))
                run.clear()
        for i in range(len(radius)):
            if run and (s.link[i] != s.link[run[0]] or frame[i] != frame[run[0]] or abs(radius[i] - radius[run[0]]) > 1e-9
                        or np.linalg.norm(local[i] - local[run[0]]) > piece or np.linalg.norm(local[i] - local[run[-1]]) > piece):
                close()
            run.append(i)
        close()
        o = np.linalg.inv(self.tcp_in_7)[:3, 3]                           # joint 7's origin in the TCP frame
        bodies[7].append((tuple(o - 5e-4), tuple(o + 5e-4)))
        for k in range(7):
            if not bodies[k]:
                bodies[k].append(((-5e-4,) * 3, (5e-4,) * 3))
        return bodies

    def _obstacles(self, a, u, d, grow):
        """Boxes (base frame) that contain the parallelograms a + s u + t d grown by `grow` (B,): pieces at most
        obst_piece long, fewer and longer when there would be more than max_obstacles with the supports; None when
        one box per segment is already too many."""
        piece = self.cfg['obst_piece']
        while True:
            boxes = []
            for ai, ui, di, gi in zip(a, u, d, grow):
                nu = max(1, int(np.ceil(np.linalg.norm(ui) / piece)))
                nd = max(1, int(np.ceil(np.linalg.norm(di) / piece)))
                for i in range(nu):
                    for j in range(nd):
                        pts = np.array([ai + (i + x) / nu * ui + (j + y) / nd * di for x in (0, 1) for y in (0, 1)])
                        g = max(float(gi), 1e-4)
                        boxes.append((tuple(pts.min(0) - g), tuple(pts.max(0) + g)))
            if len(boxes) + len(self.support) <= self.cfg['max_obstacles']:
                return boxes
            if len(boxes) == len(a):                                       # (one box per segment: it cannot get fewer)
                return None
            piece *= 1.5

    def _supports(self, lower=0.):
        """The supports as HERMES's boxes (base frame), their tops lowered by support_allow + lower."""
        x0, r0 = self.base
        out = []
        for lo, hi in self.support:
            lo, hi = np.array(lo, float), np.array(hi, float)
            hi[2] -= self.cfg['support_allow'] + lower
            lo[2] = min(lo[2], hi[2] - SUPPORT_MIN)
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            c = (corners - x0) @ r0
            out.append((tuple(c.min(0)), tuple(c.max(0))))
        return out

    def _centres(self, Q, frame, local):
        """The spheres' centres (N, S, 3) at the configurations Q (N, 7), in the arm's base frame."""
        F, _ = self._frames(Q)
        Fs = F[:, frame]                                                   # (N, S, 4, 4)
        return np.einsum('nsij,sj->nsi', Fs[..., :3, :3], local) + Fs[..., :3, 3]

    def _gap(self, Q, frame, local, radius, a, u, d, R):
        """Per configuration of Q (N, 7): the smallest (distance of a sphere's surface to a swept parallelogram - R)."""
        centres = self._centres(Q, frame, local)
        dist = _quad_distance(centres.reshape(-1, 3), a, u, d).reshape(len(Q), len(radius), -1)
        return (dist - radius[None, :, None] - R[None, None]).min((1, 2))

    def _support_gap(self, Q, frame, local, radius, grow):
        """Per configuration of Q (N, 7): how far the nearest sphere is outside the supports by cuRobo's rule
        (CuroboArm._world: the spheres grown by `grow`, each support's top lowered by grow + support_allow, so a bare
        sphere may go support_allow into a top and stays `grow` from the sides); minus the depth inside; inf without
        supports. grow: the obstacles' smallest required distance (cuRobo's growth before its spacing correction)."""
        out = np.full(len(Q), np.inf)
        if not self.support:
            return out
        x0, r0 = self.base
        c = self._centres(Q, frame, local) @ r0.T + x0                     # world
        for lo, hi in self.support:
            lo, hi = np.array(lo, float), np.array(hi, float)
            hi[2] -= self.cfg['support_allow'] + grow
            lo[2] = min(lo[2], hi[2] - SUPPORT_MIN)
            dist = np.linalg.norm(np.maximum(np.maximum(lo - c, c - hi), 0.), axis=-1)
            dist = np.where(dist > 0., dist, -np.minimum(c - lo, hi - c).min(-1))      # (inside: minus the depth)
            out = np.minimum(out, (dist - radius[None] - grow).min(1))
        return out

    # ------------------------------------------------------------------------------------------------ the goals
    def _targets(self, poses):
        """The hand poses (world) as the hand link's frames (M, 4, 4) in the arm's base frame."""
        x0, r0 = self.base
        T = np.tile(np.eye(4), (len(poses), 1, 1))
        for n, (p, R_) in enumerate(poses):
            T[n, :3, :3], T[n, :3, 3] = r0.T @ R_, (np.asarray(p) - x0) @ r0
        return T

    def _solve(self, q0, T, seeds=None):
        """HERMES's inverse kinematics for the hand link's frames T (M, 4, 4, base frame), every row seeded and
        posture-regularised at q0: configurations (M, 7, the environment's joint angles). seeds (M, 7; v2 ik_seeds):
        each row's own seed, the posture term still at q0."""
        torch, cfg = self.torch, self.cfg
        seed = torch.tensor(np.tile(q0 + self.offset, (len(T), 1)))
        posture = seed[0]
        if seeds is not None:
            seed = torch.tensor(np.asarray(seeds, float) + self.offset)
        r = self.franka.ik(torch.tensor(T @ self.tcp_from_hand), seed, posture=posture, iterations=cfg['ik_iterations'],
                           damping=cfg['ik_damping'], step=cfg['ik_step'], limit_margin=cfg['limit_margin'],
                           posture_gain=cfg['ik_posture_gain'])
        return r['q'].numpy() - self.offset

    def _hand_error(self, Q, P, Rm):
        """The hand link (the frame the pose tolerance is for, as cuRobo's tool frame) at the configurations Q (N, 7)
        against the world poses P (N, 3), Rm (N, 3, 3): position errors (m) and rotation angles (rad)."""
        x0, r0 = self.base
        F, _ = self._frames(Q)
        H = F[:, 6] @ self.link_frame[self.hand_index][1]
        pos, rot = H[:, :3, 3] @ r0.T + x0, r0 @ H[:, :3, :3]
        trace = np.einsum('nij,nij->n', Rm, rot)
        return np.linalg.norm(pos - P, axis=1), np.arccos(np.clip((trace - 1.) / 2., -1., 1.))

    def _inside(self, Q):
        return ((Q + self.offset >= self.lo - 1e-9) & (Q + self.offset <= self.hi + 1e-9)).all(1)

    def _ik_all(self, q0, poses):
        """HERMES's inverse kinematics of the hand poses themselves: configurations (M, 7), which reach their pose
        within the tolerance (at the hand link), which are inside the goals' joint range."""
        P, Rm = np.array([p for p, _ in poses], float).reshape(-1, 3), np.array([r for _, r in poses], float).reshape(-1, 3, 3)
        q = self._solve(q0, self._targets(poses))
        e_p, e_r = self._hand_error(q, P, Rm)
        return q, (e_p <= self.tolerance[0]) & (e_r <= self.tolerance[1]), self._inside(q)

    def _ik(self, q0, poses):
        """[(index, configuration)] of the hand poses HERMES's inverse kinematics reaches exactly (within the pose
        tolerance at the hand link) inside the joint range."""
        q, reached, inside = self._ik_all(q0, poses)
        return [(int(n), q[n]) for n in np.flatnonzero(reached & inside)]

    def _goals(self, q0, poses, clear):
        """The goal configurations, one per pose that has one, in the order they are tried: ([(pose index,
        configuration)], what was found). clear(Q) -> (N,) how clear the configurations Q are (m, >= -check_tol
        passes). A pose's own configuration when it is clear; else the clearest (goal_pick) configuration whose hand
        link is within the pose tolerance of it, among HERMES's inverse kinematics of the hand link moved by
        goal_offsets x the position tolerance along BALL (cuRobo's goal is any clear configuration within the
        tolerance, and its answers use it: 16 mm median from the pose, 2026-12-11)."""
        cfg, tol = self.cfg, self.cfg['check_tol']
        if not len(poses):
            return [], dict(reached=0, inside=0, clear=0, moved=[], order=[], gap_mm=[])
        P, Rm = np.array([p for p, _ in poses], float).reshape(-1, 3), np.array([r for _, r in poses], float).reshape(-1, 3, 3)
        q, reached, inside = self._ik_all(q0, poses)
        g = clear(q)
        ok = reached & inside & (g >= -tol)
        chosen = {int(n): (q[n], float(g[n]), False) for n in np.flatnonzero(ok)}
        need = np.arange(len(poses)) if cfg['goal_improve'] else np.flatnonzero(~ok)
        if len(need) and (len(cfg['goal_offsets']) or len(cfg['goal_rotations'])):
            off = [s * self.tolerance[0] * v for s in cfg['goal_offsets'] for v in BALL]
            turn = [np.eye(3)] * len(off)
            for s in cfg['goal_rotations']:
                for w in np.vstack([np.eye(3), -np.eye(3)]):
                    Rw = _rotation(s * self.tolerance[1] * w)
                    moves = [np.zeros(3)] + ([cfg['goal_offsets'][-1] * self.tolerance[0] * v for v in BALL] if len(cfg['goal_offsets']) else [])
                    off += moves
                    turn += [Rw] * len(moves)
            off, turn = np.array(off), np.array(turn)
            seeds, S_ = None, int(cfg['ik_seeds'])
            if S_:                                                         # (v2 ik_seeds: every candidate from 1 + S_ seeds)
                rng = np.random.default_rng(cfg['seed'])
                starts = np.vstack([q0] + [q0 + rng.uniform(-cfg['ik_seed_rad'], cfg['ik_seed_rad'], 7) for _ in range(S_)])
                seeds = np.tile(np.repeat(starts, len(off), 0), (len(need), 1))
                off, turn = np.tile(off, (S_ + 1, 1)), np.tile(turn, (S_ + 1, 1, 1))
            K = len(off)
            T = np.repeat(self._targets([poses[n] for n in need]), K, 0)
            T[:, :3, 3] += np.tile(off, (len(need), 1))
            T[:, :3, :3] = T[:, :3, :3] @ np.tile(turn, (len(need), 1, 1))     # (about the hand link's own axes)
            Q = self._solve(q0, T) if seeds is None else self._solve(q0, T, seeds)
            rows = np.repeat(need, K)
            e_p, e_r = self._hand_error(Q, P[rows], Rm[rows])            # (against the pose asked, not the moved one)
            gq = clear(Q)
            good = self._inside(Q) & (e_p <= self.tolerance[0]) & (e_r <= self.tolerance[1]) & (gq >= -tol)
            for j, n in enumerate(need):
                k = j * K + np.flatnonzero(good[j * K:(j + 1) * K])
                if len(k):
                    k = k[0] if cfg['goal_pick'] == 'first' else k[np.argmax(gq[k])]
                    if int(n) not in chosen or gq[k] > chosen[int(n)][1]:      # (goal_improve: the pose's own stays if clearer)
                        chosen[int(n)] = (Q[k], float(gq[k]), True)
        order = sorted(chosen)
        if cfg['goal_order'] == 'latest':
            order = order[::-1]
        elif cfg['goal_order'] == 'nearest':
            order = sorted(order, key=lambda n: float(np.abs(chosen[n][0] - q0).max()))
        elif cfg['goal_order'] == 'clearest':
            order = sorted(order, key=lambda n: -chosen[n][1])
        if cfg['goal_band'] > 0:                                           # (goal_band: the poses clear by the band first)
            order = [n for n in order if chosen[n][1] >= cfg['goal_band']] + [n for n in order if chosen[n][1] < cfg['goal_band']]
        found = dict(reached=int(reached.sum()), inside=int((reached & inside).sum()), clear=int(ok.sum()),
                     moved=[n for n in order if chosen[n][2]], order=order, gap_mm=[round(1e3 * chosen[n][1], 1) for n in order])
        if order:                                                          # (logging: each goal's distance from the pose asked)
            e_p, e_r = self._hand_error(np.array([chosen[n][0] for n in order]), P[order], Rm[order])
            found.update(err_mm=[round(1e3 * float(x), 2) for x in e_p], err_rad=[round(float(x), 4) for x in e_r])
        return [(n, chosen[n][0]) for n in order], found

    # ------------------------------------------------------------------------------------------------ one path
    def _fk(self):
        """HERMES's joint frames (hermes.robots.franka.forward, frames only) in NumPy: (M, 7) -> (M, 7, 4, 4). The sphere
        test asks them about ten thousand times per plan, one or two configurations at a time, where the call's overhead
        is the cost (PyTorch: 0.28 ms, this: about 0.04 ms). Checked against franka.forward when first built (1e-12)."""
        if getattr(self, '_fk_made', None) is not None:
            return self._fk_made
        torch, franka = self.torch, self.franka
        a, d, alpha = np.array(franka.DH, float).T
        ca, sa = np.cos(alpha), np.sin(alpha)

        def fk(q):
            ct, st = np.cos(q), np.sin(q)
            T = np.zeros((len(q), 7, 4, 4))
            T[:, :, 0, 0], T[:, :, 0, 1], T[:, :, 0, 3] = ct, -st, a
            T[:, :, 1, 0], T[:, :, 1, 1], T[:, :, 1, 2], T[:, :, 1, 3] = st * ca, ct * ca, -sa, -d * sa
            T[:, :, 2, 0], T[:, :, 2, 1], T[:, :, 2, 2], T[:, :, 2, 3] = st * sa, ct * sa, ca, d * ca
            T[:, :, 3, 3] = 1.
            for k in range(1, 7):
                T[:, k] = T[:, k - 1] @ T[:, k]
            return T
        q = np.random.default_rng(0).uniform(-2.8, 2.8, (64, 7))
        ref = np.stack([f.numpy() for f in franka.forward(torch.as_tensor(q))[0]], 1)
        if np.abs(fk(q) - ref).max() > 1e-12:
            raise RuntimeError('hacs/core/hermes_arm.py _fk differs from hermes.robots.franka.forward')
        self._fk_made = fk
        return fk

    def _sphere_hits(self, cs, grow, supports, far=None, first=None):
        """The free test of joint boxes qc +/- h by the arm's spheres (free_test 'spheres'), in place of
        FrankaCSpace._hits: HERMES's enclosure lemma (hermes/robots/franka_cspace.py: a point of a body is within
        delta = sum_k h_k (rho_k + sum_{i>k} L_i h_i) of its place at qc; rho_k its distance from joint k's axis at qc,
        L_i a bound of its distance from joint i's origin) for each sphere's centre, so a box is free when every sphere
        at qc is further than its radius + delta + the growth from every swept parallelogram, and further than its
        radius + delta from every support box. grow (B,) or None (no swept obstacle); supports: boxes, base frame.
        far = (configurations (K, 7), radius, growth (B,)): a box not wholly within the radius of one of the
        configurations is tested with that growth instead (relax_radius)."""
        torch, franka = self.torch, self.franka
        frame, local, radius, a_, u_, d_ = self._exact
        tr = np.array([np.hypot(a, d) for a, d, _ in franka.DH])           # origin of frame m in frame m - 1
        norm = np.linalg.norm(local, axis=1)
        L0 = np.array([[tr[i + 1:f + 1].sum() + n if i <= f else 0. for f, n in zip(frame, norm)] for i in range(7)])   # (7, S)
        moves = np.arange(7)[:, None] <= frame[None]                       # joint k moves sphere s
        U = np.triu(np.ones((7, 7)), 1)
        sup = [(np.asarray(lo, float), np.asarray(hi, float)) for lo, hi in supports]
        fk = self._fk()
        mode = os.environ.get('HACS_HERMES_KERNEL') or 'fast'               # 'fast': compiled (NumPy without a compiler);
        radius_, moves_, S = radius[None], moves[None], len(radius)        # 'numpy'; 'reference': as first written;
        if getattr(self, '_kernel_made', None) is None:                    # 'check': all three, and they must agree
            self._kernel_made = (_sphere_kernel(),)
            print('hacs/core/hermes_arm.py: sphere test', 'compiled' if self._kernel_made[0] is not None else 'NumPy (no compiled kernel)',
                  file=sys.stderr, flush=True)
        kernel = self._kernel_made[0] if mode in ('fast', 'check') else None
        zero = np.zeros(3)
        keep = dict(frame=np.ascontiguousarray(frame, np.int64), radius=np.ascontiguousarray(radius, np.float64), mid=zero,
                    reach=zero, grow=zero, grow_far=zero, far_q=zero, sup_lo=zero, sup_hi=zero, quad=[zero] * 11)
        if grow is not None:
            quad = _quad_kernel(a_, u_, d_)
            mid = (a_ + 0.5 * (u_ + d_))[None, None]                       # each parallelogram within a ball: (1, 1, B, 3)
            ball = 0.5 * np.maximum(np.linalg.norm(u_ + d_, axis=1), np.linalg.norm(u_ - d_, axis=1))[None, None]
            grow_ = grow[None, None]
            reach = ball + (grow_ if far is None else np.maximum(grow_, far[2][None, None])) + 1e-9   # (1, 1, B)
            keep.update(quad=quad.consts, mid=np.ascontiguousarray(mid[0, 0]), reach=np.ascontiguousarray(reach[0, 0]),
                        grow=np.ascontiguousarray(grow, np.float64))
            if far is not None:
                keep.update(grow_far=np.ascontiguousarray(far[2], np.float64), far_q=np.ascontiguousarray(far[0], np.float64))
            if np.shape(grow) != (len(a_),) or (far is not None and np.shape(far[2]) != (len(a_),)):
                kernel = None                                              # (the kernel reads one growth per parallelogram)
        if sup:
            sup_lo, sup_hi = np.array([lo for lo, _ in sup])[None, :, None], np.array([hi for _, hi in sup])[None, :, None]   # (1, K, 1, 3)
            keep.update(sup_lo=np.ascontiguousarray(sup_lo[0, :, 0]), sup_hi=np.ascontiguousarray(sup_hi[0, :, 0]))
        fixed = (len(a_) if grow is not None else 0, len(sup), len(far[0]) if far is not None and grow is not None else 0)
        ptr = lambda x: x.ctypes.data
        tail = ([ptr(x) for x in keep['quad']] + [ptr(keep[k]) for k in ('mid', 'reach', 'grow', 'grow_far', 'far_q')]
                + [float(far[1]) if far is not None else 0., ptr(keep['sup_lo']), ptr(keep['sup_hi'])])
        p_frame, p_radius, margin = ptr(keep['frame']), ptr(keep['radius']), float(cs.margin)

        def compiled(F, c, q, hh):
            second = np.ascontiguousarray(np.einsum('ki,mi,is->mks', U, hh, L0))        # (M, 7, S; einsum's memory order is its own)
            F, c, q, hh, out = np.ascontiguousarray(F), np.ascontiguousarray(c), np.ascontiguousarray(q), np.ascontiguousarray(hh), np.empty(len(q), np.int64)
            kernel(len(q), S, fixed[0], fixed[1], fixed[2], F.ctypes.data, c.ctypes.data, second.ctypes.data, q.ctypes.data,
                   hh.ctypes.data, p_frame, p_radius, margin, *tail, out.ctypes.data, None, None)
            return out
        compiled.keep = keep                                                  # (the arrays behind the pointers)

        def compiled_zoned(F, c, q, hh):
            # with a start or goal zone the growth depends on the box: the boxes are grouped by (near the ends, in which
            # zones) and each group goes through the kernel with its own growth (the reference's choice, one value per
            # parallelogram; the ball bound `reach` stays valid because a zone only lowers the growth)
            M, B = len(q), fixed[0]
            g, code = np.broadcast_to(grow_[0], (M, B)), np.zeros(M, np.int64)
            if far is not None:
                near = (np.abs(q[:, None] - far[0][None]) + hh[:, None] <= far[1]).all(-1).any(1)   # (M,)
                g, code = np.where(near[:, None], g, far[2][None]), code + near
            for i, (zc, zr, zg) in enumerate(cs.zones):
                inz = (np.abs(q - zc[None]) + hh <= zr).all(-1)
                g = np.where(inz[:, None], np.minimum(g, np.broadcast_to(np.asarray(zg, float), (B,))[None]), g)
                code = code + (inz.astype(np.int64) << (i + 1))
            second = np.einsum('ki,mi,is->mks', U, hh, L0)
            out = np.empty(M, np.int64)
            for k in np.unique(code):
                idx = np.flatnonzero(code == k)
                gk, o = np.ascontiguousarray(g[idx[0]], np.float64), np.empty(len(idx), np.int64)
                Fk, ck, sk, qk, hk = [np.ascontiguousarray(x[idx], np.float64) for x in (F, c, second, q, hh)]
                kernel(len(idx), S, B, fixed[1], 0, ptr(Fk), ptr(ck), ptr(sk), ptr(qk), ptr(hk), p_frame, p_radius, margin,
                       *tail[:13], ptr(gk), ptr(gk), *tail[15:], ptr(o), None, None)
                out[idx] = o
            return out

        def hits(qc, h, which):
            q = np.asarray(qc.numpy() if isinstance(qc, torch.Tensor) else qc, float)
            hh = np.asarray(h.numpy() if isinstance(h, torch.Tensor) else h, float)
            if self.cfg['track_dq']:                                       # the joint tracking-error bound: every box
                hh = hh + float(self.cfg['track_dq'])                      # grown by it (the enclosure lemma's h + delta_q),
                h = h + float(self.cfg['track_dq'])                        # for HERMES's own box test (free_first) as well
            if first is not None and which and len(q):                     # HERMES's box test first (free_first)
                mask = np.zeros(len(q), np.int64)
                idx = np.flatnonzero(first(qc, h, which))
                if len(idx):
                    mask[idx] = spheres(q[idx], hh[idx])
                return mask
            return spheres(q, hh)

        def spheres(q, hh, slack=None):
            if mode == 'reference' or slack is not None:
                return reference(q, hh, slack)
            M = len(q)
            cs.tests += M
            if M == 0:
                return np.zeros(0, np.int64)
            F = fk(q)                                                                   # (M, 7, 4, 4)
            Fs = F[:, frame]
            c = np.einsum('msij,sj->msi', Fs[..., :3, :3], local) + Fs[..., :3, 3]     # (M, S, 3)
            if cs.zones and grow is not None:                                          # (start_zone, goal_zone)
                if kernel is None or mode == 'numpy':
                    cs.tests -= M
                    return reference(q, hh)
                hit = compiled_zoned(F, c, q, hh)
                if mode == 'check':
                    cs.tests -= M
                    if not np.array_equal(hit > 0, reference(q, hh) > 0):
                        raise RuntimeError('hacs/core/hermes_arm.py _sphere_hits: the compiled test with zones differs from the reference')
                return hit
            if kernel is not None and mode == 'fast':
                return compiled(F, c, q, hh)
            rel = c[:, :, None] - F[:, None, :, :3, 3]                                  # (M, S, 7, 3)
            z = F[:, None, :, :3, 2]
            rx, ry, rz, zx, zy, zz = rel[..., 0], rel[..., 1], rel[..., 2], z[..., 0], z[..., 1], z[..., 2]
            cx, cy, cz = ry * zz - rz * zy, rz * zx - rx * zz, rx * zy - ry * zx
            rho = np.sqrt(cx * cx + cy * cy + cz * cz)                                  # (M, S, 7)
            second = np.einsum('ki,mi,is->mks', U, hh, L0)                              # (M, 7, S)
            delta = (hh[:, :, None] * (rho.transpose(0, 2, 1) + second) * moves_).sum(1)   # (M, S)
            need = radius_ + delta + cs.margin
            hit = np.zeros(M, bool)
            if grow is not None:
                # only the spheres within reach of a parallelogram's ball go to the exact distance (the others are
                # further than need + growth by the triangle inequality, with 1e-9 m to spare for rounding)
                e = c[:, :, None] - mid                                                 # (M, S, B, 3)
                near_ = (np.sqrt(np.add.reduce(e * e, axis=-1)) - need[:, :, None] <= reach).any(2)   # (M, S)
                if near_.any():
                    m_, s_ = np.nonzero(near_)
                    dist = quad(c[m_, s_]) - need[m_, s_][:, None]                      # (P, B)
                    if far is None:
                        dist = dist - grow_[0]
                    else:
                        inside = (np.abs(q[:, None] - far[0][None]) + hh[:, None] <= far[1]).all(-1).any(1)   # (M,)
                        dist = dist - np.where(inside[m_, None], grow_[0], far[2][None])
                    hit[m_[(dist <= 0.).any(1)]] = True
            if sup:
                x = np.maximum(np.maximum(sup_lo - c[:, None], c[:, None] - sup_hi), 0.)   # (M, K, S, 3)
                hit |= (np.sqrt(np.add.reduce(x * x, axis=-1)) - need[:, None] <= 0.).any((1, 2))
            if mode == 'check':
                cs.tests -= M
                ref = reference(q, hh).astype(bool)
                if not np.array_equal(hit, ref) or (kernel is not None and not np.array_equal(compiled(F, c, q, hh).astype(bool), ref)):
                    raise RuntimeError('hacs/core/hermes_arm.py _sphere_hits: the fast test differs from the reference')
            return hit.astype(np.int64)

        def reference(q, hh, slack=None):
            M = len(q)
            cs.tests += M
            if M == 0:
                return np.zeros(0, np.int64)
            F = fk(q)                                                                   # (M, 7, 4, 4)
            Fs = F[:, frame]
            c = np.einsum('msij,sj->msi', Fs[..., :3, :3], local) + Fs[..., :3, 3]     # (M, S, 3)
            rel = c[:, :, None] - F[:, None, :, :3, 3]                                  # (M, S, 7, 3)
            z = F[:, None, :, :3, 2]                                                    # (the joints' axes; rel x z by hand:
            rx, ry, rz, zx, zy, zz = rel[..., 0], rel[..., 1], rel[..., 2], z[..., 0], z[..., 1], z[..., 2]   # np.cross is slow)
            cx, cy, cz = ry * zz - rz * zy, rz * zx - rx * zz, rx * zy - ry * zx
            rho = np.sqrt(cx * cx + cy * cy + cz * cz)                                  # (M, S, 7)
            second = np.einsum('ki,mi,is->mks', U, hh, L0)                              # (M, 7, S)
            delta = (hh[:, :, None] * (rho.transpose(0, 2, 1) + second) * moves[None]).sum(1)   # (M, S)
            need = radius[None] + delta + cs.margin
            hit = np.zeros(M, bool)
            if slack is not None:                                          # (start_zone: what the boxes have beyond `slack`)
                dist = _quad_distance(c.reshape(-1, 3), a_, u_, d_).reshape(M, len(radius), -1)
                return (dist - need[:, :, None] - slack[None, None]).min((1, 2))
            if grow is not None:
                dist = _quad_distance(c.reshape(-1, 3), a_, u_, d_).reshape(M, len(radius), -1)
                g = grow[None, None]
                if far is not None:
                    near = (np.abs(q[:, None] - far[0][None]) + hh[:, None] <= far[1]).all(-1).any(1)   # (M,)
                    g = np.where(near[:, None, None], g, far[2][None, None])
                for zc, zr, zg in cs.zones:                                # the start's / goal's zone: its own (smaller) growth
                    inz = (np.abs(q - zc[None]) + hh <= zr).all(-1)
                    g = np.where(inz[:, None, None], np.minimum(g, zg[None, None]), g)
                hit |= (dist - need[:, :, None] - g <= 0.).any((1, 2))
            for lo, hi in sup:
                dist = np.linalg.norm(np.maximum(np.maximum(lo - c, c - hi), 0.), axis=-1)
                hit |= (dist - need <= 0.).any(1)
            return hit.astype(np.int64)
        hits.slack = lambda q, hh, R: spheres(np.asarray(q, float), np.asarray(hh, float), np.asarray(R, float))
        return hits

    def _world(self, bodies, obstacles, q_goal, shift=None, grow=None, supports=(), ends=None):
        """HERMES's box model, generator and world for one goal: the grid aligned so that the goal configuration is the
        centre of its target block (self.need cells per side), grid_pad cells beyond the joint limits at both ends.
        shift (7,), in cells, each below need / 2: the block's centre is the goal configuration minus shift x cell (the
        goal stays inside the block; goal_shift)."""
        cfg, cell, k = self.cfg, self.cfg['cell'], self.need
        g = q_goal + self.offset
        far = None
        if ends is not None and ends[1] is not None and cfg['relax_radius'] is not None:          # ends = (start, the full growth (B,))
            far = (np.array([ends[0], g]), float(cfg['relax_radius']), ends[1])
        sub = cell / self.kind.eta
        if ends is not None and cfg['start_align'] and 1.25 / sub < 0.5:
            moved = np.zeros(7) if shift is None else np.asarray(shift, float)   # (a moved block, goal_shift: kept)
            x = np.mod((ends[0] - (g - moved * cell - k * cell / 2)) / cell, 1.)   # the start's place in its cell, per joint
            edge = 1.25 / sub
            shift = np.clip(moved + np.where(x < edge, edge - x, np.where(x > 1. - edge, 1. - edge - x, 0.)), -k / 2 + 0.02, k / 2 - 0.02)
        if shift is not None:
            g = g - np.asarray(shift, float) * cell
        pad = cfg['grid_pad'] * cell
        lo = g - cell * (np.floor((g - (self.lim_lo - pad)) / cell - k / 2) + k / 2)
        spheres = cfg['free_test'] == 'spheres'
        if spheres and far is not None and ends[2] is not None:            # (HERMES's boxes: at the far boxes' growth)
            obstacles = ends[2] + list(supports)
        cs = _cover_cspace(self.franka_cspace, self.torch, bodies, obstacles if not spheres or cfg['free_first'] else [],
                           lo=lo, cell=cell, budget=cfg['budget'])
        cs.zones, cs.zone_z = [], {}          # (centre, radius, growth (B,)): start_zone and goal_zone, set below
        if spheres:                           # (the obstacles: the swept set grown by `grow`, and the support boxes)
            cs._hits = self._sphere_hits(cs, grow, supports, far, cs._hits if cfg['free_first'] else None)
        cs.centre = g - self.offset           # the target block's centre (the goal configuration unless moved)
        cs.guard = None                       # (free tests at most, wall-clock until): an attempt's limits, _search

        def check():
            if cs.guard is not None and ((cs.guard[0] is not None and cs.tests > cs.guard[0])
                                         or (cs.guard[1] is not None and time.perf_counter() > cs.guard[1])):
                raise _RouterLimit()

        stay = None                           # (stay_within: the joint range a free box must lie in, grid coordinates)
        if cfg['stay_within'] is not None and ends is not None:
            s_, g_ = np.asarray(ends[0], float), q_goal + self.offset
            stay = (np.minimum(s_, g_) - float(cfg['stay_within']), np.maximum(s_, g_) + float(cfg['stay_within']))

        def within(boxes):
            qc, h = cs._boxes(boxes)
            qc, h = np.asarray(qc, float), np.asarray(h, float)
            return ((qc - h >= stay[0] - 1e-9) & (qc + h <= stay[1] + 1e-9)).all(1)

        def free_box(a, b):
            check()
            if stay is not None and not within([(a, b)])[0]:
                return False
            return cs.free_box(a, b)

        def free_boxes(boxes):
            check()
            if stay is None:
                return cs.free_boxes(boxes)
            boxes = list(boxes)
            out = [False] * len(boxes)
            idx = np.flatnonzero(within(boxes)) if boxes else []
            if len(idx):
                for i, f in zip(idx, cs.free_boxes([boxes[i] for i in idx])):
                    out[int(i)] = bool(f)
            return out
        gen = self.Generator({'joint': self.kind})
        gen.engines = self.engines                                        # (one engine: its fixpoints are memoised)
        world = self.BoxWorld(gen, ['joint'] * 7, lo.tolist(), (self.lim_hi + pad).tolist(), cell=cell, obstacles=[],
                              target=((g - k * cell / 2).tolist(), (g + k * cell / 2).tolist()), box_max=cfg['box_max'],
                              max_explore=cfg['max_explore'], repair_rounds=cfg['repair_rounds'],
                              route_weight=cfg['route_weight'], free_box=free_box, free_boxes=free_boxes,
                              rrt_iters=cfg['rrt_iters'], rrt_step=cfg['rrt_step'], seed=cfg['seed'], brake_box=cfg['brake_box'])
        world.tries, world.seed0 = int(cfg['route_tries']), int(cfg['seed'])
        if world.tries:                       # (the choice among routes, its limits in free tests, and where the tests went)
            world.cs, world.trace = cs, []
            world.route_tests, world.cover_reserve = cfg['route_tests'], cfg['cover_reserve']
        zoned = spheres and grow is not None and ends is not None and len(ends) > 3
        radius = cfg['start_zone_radius'] if cfg['start_zone_radius'] is not None else cfg['relax_radius']
        radius = float(radius if radius is not None else np.inf)

        def zone(name, centre, cubes):
            # a zone (tier C): the growth at which the best of `cubes` is just free by the sphere test, for the boxes
            # wholly within the radius of `centre`. Only the swept obstacles' growth changes (a support that blocks
            # the cell is left to support_relax).
            cubes = [(a, b) for a, b in cubes if world._in_grid(a, b)]
            if not cubes or len(cubes) > 128:
                return
            qc, h = cs._boxes(cubes)
            z = -float(cs._hits.slack(np.asarray(qc), np.asarray(h), ends[3]).max()) + float(cfg['start_zone_extra'])
            if z <= cfg['start_zone_max']:
                cs.zones.append((np.asarray(centre, float), radius, ends[3] - z))
                cs.zone_z[name] = z
                cs.cache.clear()
                cs.cache_ver.clear()
        if zoned and cfg['start_zone'] and world.start_anchor(ends[0]) is None:
            c = world.cell_of(ends[0])
            zone('start', ends[0], [world._cube(tuple(c[i] - o[i] for i in range(7))) for o in np.ndindex(*world.m)])
        if zoned and cfg['goal_zone'] and world.start_anchor(ends[0]) is not None and not world.goal_anchors():
            a, b = world.cell_of(world.target[0] + 1e-9), world.cell_of(world.target[1] - 1e-9)
            lo_ = [min(a[i], b[i] + 1 - world.m[i]) for i in range(7)]
            hi_ = [max(a[i], b[i] + 1 - world.m[i]) for i in range(7)]
            if np.prod([hi_[i] - lo_[i] + 1 for i in range(7)]) <= 128:
                zone('goal', q_goal + self.offset,
                     [world._cube(tuple(lo_[i] + o[i] for i in range(7))) for o in np.ndindex(*[hi_[i] - lo_[i] + 1 for i in range(7)])])
        return cs, gen, world

    def _support_boxes(self, bodies, start, q_goal, extra):
        """The supports for HERMES's boxes with this goal's grid: (boxes, how far their tops are lowered beyond
        support_allow) at the first level of support_relax (+ extra) for which the supports alone leave the start's
        cell and the goal's free; no level does: the last level's, or with support_drop no boxes (None). (HERMES
        tests a whole cell of boxed spheres: about 5 cm more than the spheres need at a 0.035 rad cell, so a hand a
        few centimetres above a table has no free cell although cuRobo's rule is met; the sphere test decides.)"""
        for lower in self.cfg['support_relax']:
            boxes = self._supports(lower + extra)
            world = self._world(bodies, boxes, q_goal, supports=boxes, ends=(start, None, None))[2]
            if world.start_anchor(start) is not None and world.goal_anchors():
                return boxes, lower + extra
        return ([], None) if self.cfg['support_drop'] else (boxes, lower + extra)

    def _proposal(self, e, v, dt):
        """The acceleration proposed at joint error e (7,) and speed v."""
        cfg, a_max, v_max = self.cfg, self.cfg['kind']['a_max'], self.cfg['kind']['v_max']
        if cfg['proposal'] == 'pd':
            return np.clip(cfg['kp'] * e - cfg['kd'] * v, -a_max, a_max)
        want = np.sign(e) * np.minimum(v_max, np.sqrt(2. * cfg['brake_share'] * a_max * np.abs(e)))
        return np.clip((want - v) / dt, -a_max, a_max)

    def _held_row(self, gen, st, node, prop, prog, held, least):
        """HERMES's projection onto the row (box, option) `held` alone, when that row is still of the least game rank
        (`least`) and has a progress input at this state; else None. Why: Generator.project returns the nearest point of
        all its rows of least game rank, and with a fixed proposal two rows of equal game rank can alternate for ever,
        each undoing the other's progress (seen 2026-12-11: 400 decisions between two boxes, the arm 0.48 rad from the
        goal). Kept to one row, every axis rank falls until the row's port, where the game rank falls. Made of the
        generator's own steps of project (_rows, _levels, _choose); the input is one of HERMES's progress set."""
        if gen.g.get(held) != least:
            return None
        rows = [r for r in gen._rows(st, node) if (r['node'], r['option'], r['via']) == (held[0], held[1], -1)]
        if not rows:
            return None
        gen._levels(rows, prog)
        res = gen._choose(rows, 1, prop, None, prog)
        return res if bool(res['ok'][0]) else None

    def _project(self, gen, world, st, node, prop, prog, p):
        """Generator.project; with project_rows 'box' its own steps (_rows, _levels, _choose) on the rows of the boxes
        that hold the position p or lie within one step of it (v_max dt + a_max dt^2 / 2 on every axis). The choice is
        the same: _choose takes a row only if it has an admissible input level on every axis, and a level is admissible
        only if every successor cell lies on the row's grid (hermes/fastfix.py rows: kp_lo >= 0 && kp_hi < n); from
        farther than one step no successor does. Such a row's rank is RANK_INF (rank_bank: off the grid), so it does
        not enter the least game rank either. (`intervened` is not computed; the adapter does not use it.)"""
        if self.cfg['project_rows'] == 'all' or world is None:
            return gen.project(st, node, prop, progress=prog)
        if gen._dirty:
            gen.solve()
        kind = self.cfg['kind']
        reach = kind['v_max'] * self.kind.dt + 0.5 * kind['a_max'] * self.kind.dt ** 2 + 1e-9
        keep = set()
        for nid, (lo, hi) in world.boxes.items():
            ml, mh = world._metric(lo, hi)
            if np.all(ml - reach <= p) and np.all(p <= mh + reach):
                keep.add(nid)
        rows = [r for r in gen._rows(st, node) if r['node'] in keep]
        if not rows:
            return dict(ok=self.torch.zeros(1, dtype=self.torch.bool))
        gen._levels(rows, prog)
        return gen._choose(rows, 1, prop.to(self.torch.float64), None, prog)

    def _drive(self, gen, node, q0, q_goal, cs, centre=None, world=None):
        """HERMES's controller in its own model from (q0, rest) to the target, then a PD to q_goal: (positions
        every DT (N, 7, the environment's joint angles) or None, why, what happened)."""
        torch, cfg = self.torch, self.cfg
        dt, a_max, v_max = self.kind.dt, cfg['kind']['a_max'], cfg['kind']['v_max']
        sub = int(round(dt / DT))
        half = self.need * cfg['cell'] / 2                                 # the target block's half width
        p, v, g = q0 + self.offset, np.zeros(7), q_goal + self.offset
        mid = g if centre is None else centre + self.offset               # the target block's centre (goal_shift)
        node = torch.tensor([node])
        prog = torch.ones(1, dtype=torch.bool)
        out, held, what = [], None, dict(decisions=0, rows=0)
        for _ in range(cfg['max_decisions']):
            if np.all(np.abs(p - mid) <= half - 1e-9):
                break
            st = {'p': torch.tensor(p[None]), 'v': torch.tensor(v[None])}
            prop = torch.tensor(self._proposal(g - p, v, dt)[None])
            res = self._project(gen, world, st, node, prop, prog, p)
            if not bool(res['ok'][0]):
                return None, 'left the winning set', what
            row = (int(res['node'][0]), int(res['option'][0]))
            if held is not None and row != held:
                kept = self._held_row(gen, st, node, prop, prog, held, gen.g.get(row))
                if kept is not None:
                    res, row = kept, held
            what['decisions'] += 1
            what['rows'] += row != held
            held = row
            u, node = res['u'][0, :7].numpy(), res['node']
            for k in range(1, sub + 1):
                t = k * DT
                out.append(p + v * t + 0.5 * u * t * t)
            p, v = out[-1], v + u * dt
        else:
            return None, 'not arrived', what
        arrived = len(out)
        what.update(arrive_s=round(arrived * DT, 3), arrive_speed=round(float(np.abs(v).max()), 4))
        kp, (tol_p, tol_v) = cfg['settle_kp'], cfg['settle_tol']
        for _ in range(int(round(cfg['settle_s'] / DT))):                  # the target reached: to q_goal itself
            if np.abs(g - p).max() <= tol_p and np.abs(v).max() <= tol_v:
                break
            u = np.clip(kp * (g - p) - 2. * np.sqrt(kp) * v, -a_max, a_max)
            u = np.clip(u, (-v_max - v) / DT, (v_max - v) / DT)            # (the speed limit, by the acceleration)
            p, v = p + v * DT + 0.5 * u * DT * DT, v + u * DT
            out.append(p)
        else:
            return None, 'not settled', what
        out = np.array(out or [p])                                         # (already there: the one point)
        # rad, how far the PD went outside the target while it braked (0: it stayed inside)
        what['outside'] = round(float(max(0., np.abs(out[arrived:] - mid).max(initial=0.) - half)), 4)
        if (out < self.lim_lo - 1e-6).any() or (out > self.lim_hi + 1e-6).any():   # (the grid is wider than the limits)
            return None, 'joint limit', what
        if bool(cs.collides(torch.tensor(out)).any()):
            return None, "collision in HERMES's model", what
        return out - self.offset, 'ok', what

    def _waypoints(self, traj):
        """As CuroboArm._waypoints: points of the dense path at least waypoint_rad apart, and its end."""
        keep, last = [], traj[0]
        for i in range(1, len(traj) - 1):
            if np.max(np.abs(traj[i] - last)) >= self.waypoint_rad:
                keep.append(i)
                last = traj[i]
        return traj[keep + [len(traj) - 1]].astype(float)

    def _search(self, q0, goals, problem, info, level):
        """The goals in their order at each relaxation in turn, with the settings in use (self.cfg): ((trajectory,
        pose index) or None, status)."""
        cfg, tol = self.cfg, self.cfg['check_tol']
        frame, local, radius, bodies, a_, u_, d_, R, grow = problem
        self._exact = (frame, local, radius, a_, u_, d_)
        began, start = time.perf_counter(), q0 + self.offset
        planned, cut, result, support, mine, spent = 0, None, None, {}, [], 0
        long = None                                                        # (path_long: the shortest accepted path so far)
        swept_full = self._obstacles(a_, u_, d_, R)                       # (the boxes at the full required distance)
        by_goal = cfg['search'] == 'goal'
        rounds = [(r, [goal]) for goal in goals for r in cfg['relax']] if by_goal else [(r, goals) for r in cfg['relax']]
        dead = set()                                                       # (search 'goal': goals whose planned attempt failed)
        unplanned = set()                                                  # (skip_same: (goal, growth) that had no free cell)
        for relax, some in rounds:
            swept = self._obstacles(a_, u_, d_, R - relax)
            G = np.maximum(R - relax, 1e-4)                                # (the growth, as _obstacles')
            zone_ok = cfg['zone_moving'] or not (len(d_) and float(np.abs(d_).max()) > cfg['zone_dv'])   # (zone_moving)
            ends = (start, np.maximum(R, 1e-4), swept_full) + ((R,) if zone_ok and (cfg['zone_at'] == 'any' or relax == cfg['relax'][-1]) else ())
            extra = relax if cfg['support_follow'] else 0.
            for n, q_goal in some:
                if n in dead:
                    continue
                if (planned >= cfg['max_plans'] + (cfg['long_plans'] if long is not None else 0)
                        or (cfg['query_tests'] is not None and spent >= cfg['query_tests'])):
                    cut = 'attempt limit'
                    break
                if cfg['budget_s'] is not None and time.perf_counter() - began > cfg['budget_s']:
                    cut = 'time'
                    break
                same = (int(n), G.tobytes(), extra, len(ends))
                if cfg['skip_same'] and same in unplanned:
                    continue
                info['tried'] += 1
                t_try = time.perf_counter()
                attempt = dict(goal=int(n), relax=relax)
                if level:
                    attempt['level'] = level
                info['tries'].append(attempt)
                mine.append(attempt)
                # the supports' boxes: at the first level; lowered (once per goal) when a cell is not free with them
                key = (n, extra)
                if not self.support:
                    boxes, lower = [], None
                elif key in support:
                    boxes, lower = support[key]
                else:
                    lower = cfg['support_relax'][0] + extra
                    boxes = self._supports(lower)
                cs, gen, world = self._world(bodies, swept + boxes, q_goal, grow=G, supports=boxes, ends=ends)
                at_start = world.start_anchor(start) is not None
                at_goal = at_start and bool(world.goal_anchors())
                if self.support and key not in support:
                    support[key] = (boxes, lower) if at_goal else self._support_boxes(bodies, start, q_goal, extra)
                    if support[key][1] != lower:
                        boxes, lower = support[key]
                        cs, gen, world = self._world(bodies, swept + boxes, q_goal, grow=G, supports=boxes, ends=ends)
                        at_start = world.start_anchor(start) is not None
                        at_goal = at_start and bool(world.goal_anchors())
                if at_start and not at_goal and cfg['goal_shift']:         # the target block moved around the goal
                    for k in range(14):
                        shift = np.zeros(7)
                        shift[k // 2] = cfg['goal_shift_cells'] * self.need * (1 - 2 * (k % 2))
                        other = self._world(bodies, swept + boxes, q_goal, shift=shift, grow=G, supports=boxes, ends=ends)
                        if other[2].start_anchor(start) is not None and other[2].goal_anchors():
                            cs, gen, world = other
                            at_goal = True
                            attempt['shift'] = [k // 2, float(shift[k // 2])]
                            break
                if self.support:
                    attempt['support_lower'] = lower
                if cs.zone_z:
                    attempt['zone_mm'] = round(1e3 * max(cs.zone_z.values()), 1)
                    attempt['zones'] = {k: round(1e3 * v, 1) for k, v in cs.zone_z.items()}
                if not at_start:
                    attempt['reason'] = 'no free cell at the start'
                    unplanned.add(same)
                    # (each goal has its own grid, so another goal's start cell may be free: 13 of 43 recorded
                    # requests, 2026-12-11; relaxing is the cheaper next step while a further level exists)
                    if cfg['start_blocked'] == 'relax' or (cfg['start_blocked'] == 'last' and relax != cfg['relax'][-1]):
                        break
                    continue
                if not at_goal:                                            # (the router would search to its limits)
                    attempt['reason'] = 'no free cell at the goal'
                    unplanned.add(same)
                    continue
                planned += 1
                info['planned'] += 1
                if by_goal:
                    dead.add(n)
                tests = cfg['zone_tests'] if cs.zone_z and cfg['zone_tests'] is not None else cfg['attempt_tests']
                if cfg['query_tests'] is not None:                         # (what the query's planned attempts have left)
                    tests = cfg['query_tests'] - spent if tests is None else min(tests, cfg['query_tests'] - spent)
                before = cs.tests
                cs.guard = (None if tests is None else cs.tests + tests,
                            None if cfg['attempt_s'] is None else time.perf_counter() + cfg['attempt_s'])
                try:
                    first = world.plan(start, np.zeros(7))
                except _RouterLimit:
                    first = None
                finally:
                    cs.guard = None
                    spent += cs.tests - before
                attempt.update(plan_s=round(time.perf_counter() - t_try, 3), free_tests=cs.tests)
                if getattr(world, 'trace', None):
                    attempt['trace'] = world.trace
                if first is None:
                    attempt['reason'] = 'router limit'
                    continue
                attempt.update(winning=bool(first['winning']), route_cells=first.get('route_cells'), boxes=first.get('boxes'))
                if world.by:
                    attempt['router'] = world.by
                if not first['winning']:
                    attempt['reason'] = 'no route' if first.get('route', 0) is None else 'not winning'
                    continue
                traj, why, what = self._drive(gen, first['node'], q0, q_goal, cs, cs.centre, world)
                self._worlds[int(n)] = (cs, gen, world, q_goal, relax, boxes, lower)   # (prepare: the world of a driven goal)
                attempt.update(what, reason=why, drive_s=round(time.perf_counter() - t_try - attempt['plan_s'], 3),
                               path_s=None if traj is None else round(len(traj) * DT, 2))
                if traj is None:
                    continue
                gaps = self._gap(traj, frame, local, radius, a_, u_, d_, R)
                gap = float(gaps.min())
                attempt['gap_mm'] = round(1e3 * gap, 2)
                tol_p = tol if cfg['path_tol'] is None else float(cfg['path_tol'])   # (path_tol)
                bound = -tol_p
                if cfg['path_margin'] > 0:                                 # (path_margin: beyond the margin, or backing away)
                    bound = np.minimum(cfg['path_margin'], np.maximum(np.maximum.accumulate(gaps), 0.)) - tol_p
                if (gaps < bound).any():
                    if gap >= -tol_p:
                        attempt['margin_fail'] = True
                    attempt['reason'] = 'nearer than the required distance'
                    continue
                if self.support:
                    gap = float(self._support_gap(traj, frame, local, radius, grow).min())
                    attempt['support_gap_mm'] = round(1e3 * gap, 2)
                    if gap < -tol_p:
                        attempt['reason'] = 'into a support'
                        continue
                # (closed-loop execution: the synthesised controller of an accepted path, kept by plan_pose)
                self._accepted[int(n)] = dict(cs=cs, gen=gen, world=world, node=int(first['node']), q_goal=q_goal,
                                              centre=cs.centre, level=level or 0, relax=float(relax),
                                              tier='zone' if cs.zone_z else ('R' if relax == 0 else 'relaxed'))
                # logging only (round 4): what HERMES's certificate covered on this accepted path
                attempt['tier'] = 'zone' if cs.zone_z else ('R' if relax == 0 else 'relaxed')
                attempt['relax_mm'] = round(1e3 * float(relax), 1)
                if cfg['relax_radius'] is not None:                        # (points further than relax_radius from both ends
                    away = np.minimum(np.abs(traj - q0[None]).max(1), np.abs(traj - q_goal[None]).max(1))   # lie in full-R boxes)
                    attempt['far_share'] = round(float((away > cfg['relax_radius']).mean()), 3)
                if cfg['tube_half'] is not None and len(a_):
                    t_tube, kept = time.perf_counter(), cs.tests
                    try:
                        pts = traj + self.offset                           # (the grid's coordinates, as cs._boxes')
                        tube = cs._hits.slack(pts, np.full(pts.shape, float(cfg['tube_half'])), R)
                        attempt['tube_share'] = round(float((tube > 0.).mean()), 3)
                    except Exception as error:                             # (never a reason to lose a path)
                        attempt['tube_error'] = repr(error)
                    cs.tests = kept
                    attempt['tube_s'] = round(time.perf_counter() - t_tube, 4)
                logged = ('tier', 'relax_mm', 'far_share', 'tube_share', 'gap_mm')
                if cfg['path_long'] is not None:                           # a long path: the next goals as well
                    dead.add(n)
                    if long is None or len(traj) < len(long[0]):
                        long = (traj, n, relax, attempt)
                    info.update({k: long[3].get(k) for k in logged})       # (the answer is the shortest accepted so far)
                    if len(traj) * DT > cfg['path_long']:
                        attempt['kept'] = 'long'
                        continue
                    result = long[:2]
                    info['relax'] = long[2]
                    break
                info.update({k: attempt.get(k) for k in logged})
                result = (traj, n)
                info['relax'] = relax
                break
            if result is not None or cut:
                break
        if result is None and long is not None:                            # (no shorter one: the shortest long path)
            result, cut = long[:2], None
            info['relax'] = long[2]
        if long is not None:
            long[3]['picked'] = True
        if result is not None:
            return result, 'ok'
        reasons = [t['reason'] for t in mine]
        status = max(reasons, key=STAGES.index) if reasons else None       # the furthest stage an attempt reached
        if cut:
            info.update(cut=cut, furthest=status)
            status = cut
        return None, status

    def plan_pose(self, q0, poses, fingers, a, b, dv, R, hand_extra=0., prepared=None, configs=None):
        """As CuroboArm.plan_pose: joint waypoints (n, 7, without q0) from q0 to the EARLIEST of `poses` that HERMES
        reaches (the hand link within the pose tolerance) with a path whose every point keeps the arm's spheres at
        least R from the swept obstacles and outside the supports; (waypoints or None, status, index of the pose
        reached). self.dense: the timed trajectory (every self.dt)."""
        self._worlds, self._handed = {}, {}
        self._accepted, self.kept = {}, None                               # (closed-loop execution)
        if prepared is not None:                                           # (prepare-then-hand-over: handover below)
            done = self.handover(prepared, q0, poses, fingers, a, b, dv, R, hand_extra)
            if len(done) == 3:                                             # (else ('invalid', why): the fresh plan)
                return done
        began = time.perf_counter()
        self.dense = None
        cfg, tol = self.cfg, self.cfg['check_tol']
        x0, r0 = self.base
        q0 = np.asarray(q0, float)
        a_, b_, d_ = (np.atleast_2d(a) - x0) @ r0, (np.atleast_2d(b) - x0) @ r0, np.atleast_2d(dv) @ r0
        u_ = b_ - a_
        R = np.broadcast_to(np.asarray(R, float), (len(a_),)).copy()
        grow = float(R.min())
        frame, local, radius = self._spheres(q0, np.asarray(fingers, float), hand_extra)

        def clear(Q):                # how clear configurations are: of the swept obstacles at R, and of the supports
            return np.minimum(self._gap(Q, frame, local, radius, a_, u_, d_, R), self._support_gap(Q, frame, local, radius, grow))
        info = dict(poses=len(poses), tried=0, planned=0, relax=None, status=None, cut=None, tries=[])
        info['start_gap_mm'] = round(1e3 * float(self._gap(q0[None], frame, local, radius, a_, u_, d_, R)[0]), 2)
        if self.support:
            info['start_support_gap_mm'] = round(1e3 * float(self._support_gap(q0[None], frame, local, radius, grow)[0]), 2)
        goals, result, joint = [], None, set()
        if info['start_gap_mm'] < -1e3 * tol:
            status = 'start nearer than the required distance'
        elif info.get('start_support_gap_mm', 0.) < -1e3 * tol:
            status = 'start inside a support'                              # (cuRobo's start is in collision there too)
        elif len(a_) + len(self.support) > cfg['max_obstacles']:
            status = f"{len(a_) + len(self.support)} obstacles > max_obstacles {cfg['max_obstacles']}"
        else:
            goals, info['goals'] = self._goals(q0, list(poses)[:GOALSET], clear)
            given = [(i, np.asarray(c, float)) for i, c in enumerate(list(configs or [])[:min(len(poses), GOALSET)]) if c is not None]
            given = [(i, c) for i, c in given if self._inside(c[None])[0] and clear(c[None])[0] >= -tol]
            if given:
                joint = {i for i, _ in given}
                goals = given + [g for g in goals if g[0] not in joint]
            info['goals_s'] = round(time.perf_counter() - began, 4)
            status = 'no clear configuration'
        moving = bool(len(d_) and float(np.abs(d_).max()) > cfg['zone_dv'])   # (the adapter's static rule)
        v2 = ((cfg['escalate'] or cfg['goal_widen_on_refusal'] or cfg['shortcut'])   # (v2 screen keys; static requests
              and not (cfg['v2_static_only'] and moving))                  # only by default)
        problem, status_grid = None, status
        if result is None:                                                 # (the grid)
            if v2:                                                         # (the grid with the v2 keys)
                info['v2'] = True
                if problem is None:
                    problem = (frame, local, radius, self._bodies(frame, local, radius), a_, u_, d_, R, grow)
                result, status = self._v2(q0, list(poses)[:GOALSET], goals, status_grid, clear, problem, info)
            elif goals:
                if problem is None:
                    problem = (frame, local, radius, self._bodies(frame, local, radius), a_, u_, d_, R, grow)
                try:
                    for i, level in enumerate(self.levels):
                        self._use(level)
                        result, status = self._search(q0, goals, problem, info, i)
                        if result is not None or status not in self.cfg['fallback_on']:
                            break
                finally:
                    self._use(self.levels[0])
        if (result is not None and cfg['moving_path_max'] is not None and len(d_) and float(np.abs(d_).max()) > cfg['zone_dv']
                and len(result[0]) * DT > cfg['moving_path_max']):         # (moving_path_max: refused, not shortened)
            info['refused_path_s'] = round(len(result[0]) * DT, 2)
            result, status = None, 'path longer than moving_path_max'
        info.update(status='ok' if result is not None else status, s=round(time.perf_counter() - began, 4))
        self.stats.append(info)
        info.update(self._handed)                                          # (a kept world that was not used: why)
        if result is None:
            return None, status, None
        traj, n = result
        self.dense = traj
        # (closed-loop execution: the grid answer's controller; none for v2 answers, which HERMES's
        # controller did not produce as they are returned)
        if getattr(self, 'keep_controller', False) and int(n) in self._accepted and not v2:
            self.kept = dict(self._accepted[int(n)], problem=(frame, local, radius, a_, u_, d_, R, grow),
                             support=list(self.support), held=None, phase='reach', decisions=0, settle_n=0)
        return self._waypoints(np.vstack([q0, traj])), 'ok: joint goal' if int(n) in joint else 'ok', int(n)

    # ------------------------------------------------------------------------------------------------ closed loop
    def step(self, q, dq, kept=None):
        """Closed-loop execution of the kept controller (hacs/core/spec.py detour_exec 'controller'; the server keeps
        self.kept per client and passes it back): HERMES's decision AT THE MEASURED STATE (q, dq) (environment's joint
        angles and speeds), as _drive's (the proposal, _project with progress, the _held_row rule), integrated over one
        decision (kind dt) at DT; inside the target block the settle PD from the measured state. Every returned segment
        is tested: joint limits, HERMES's model, every point inside a box of the game, the arm's spheres at the request's
        R against the swept obstacles and the supports (path_tol). A dict: status 'ok' (P (sub+1, 7) positions from the
        measured state, V speeds, U (sub, 7) accelerations, every dt = DT), 'arrived', 'left the certified set' (the
        measured state in no box of the game), 'not winning' (in a box but no admissible progress input), 'not arrived',
        'outside the boxes', 'segment check failed' (with why), 'no controller'; w_p, w_v = the kind's disturbance
        bounds over one decision; relax_mm, tier, level of the certificate."""
        k = self.kept if kept is None else kept
        if k is None:
            return dict(status='no controller')
        self._use(self.levels[k['level']])
        try:
            return self._step(k, np.asarray(q, float), np.asarray(dq, float))
        finally:
            self._use(self.levels[0])

    def controller(self):
        kept = self.kept
        if kept is None:
            return lambda q, dq: (None, 'exit')

        def control(q, dq):
            out = self.step(q, dq, kept)
            if out['status'] == 'ok':
                return out['u'], 'run'
            return None, 'done' if out['status'] == 'arrived' else 'exit'
        return control

    @property
    def decision_s(self):
        k = self.kept
        return float((self.levels[k['level']]['kind'] if k is not None else self.kind).dt)

    def _in_boxes(self, world, P):
        """Per point (grid coordinates): inside some box of the game (its metric bounds)."""
        out = np.zeros(len(P), bool)
        for lo, hi in world.boxes.values():
            ml, mh = world._metric(lo, hi)
            out |= np.all((ml - 1e-9 <= P) & (P <= mh + 1e-9), axis=1)
        return out

    def _step(self, k, q, dq):
        """HERMES's decision at the measured state, nothing on top: inside the target block 'arrived'; else the
        proposal projected onto HERMES's progress set (_project, with the _held_row rule of _drive, the rule the nominal
        plan was made with); 'ok' with the acceleration u (7,) held over one decision (zero-order hold, kind dt) and the
        model's nominal prediction of that decision from the measured state (P, V every DT; for the deviation check and
        the guard's look-ahead); 'left the certified set' / 'not winning' when HERMES has no progress input."""
        torch, cfg = self.torch, self.cfg
        dt = self.kind.dt
        sub = int(round(dt / DT))
        half = self.need * cfg['cell'] / 2
        p, v = q + self.offset, dq.copy()
        g, mid = k['q_goal'] + self.offset, k['centre'] + self.offset
        gen, world = k['gen'], k['world']
        info = dict(w_p=float(self.kind.w_p), w_v=float(self.kind.w_v), relax_mm=round(1e3 * k['relax'], 1),
                    tier=k['tier'], level=k['level'], track_dq=float(cfg['track_dq']))
        if np.all(np.abs(p - mid) <= half - 1e-9):
            return dict(info, status='arrived')
        k['decisions'] += 1
        if k['decisions'] > cfg['max_decisions']:
            return dict(info, status='not arrived')
        st = {'p': torch.tensor(p[None]), 'v': torch.tensor(v[None])}
        prop = torch.tensor(self._proposal(g - p, v, dt)[None])
        prog = torch.ones(1, dtype=torch.bool)
        node = torch.tensor([k['node']])
        res = self._project(gen, world, st, node, prop, prog, p)
        if not bool(res['ok'][0]):
            inside = bool(self._in_boxes(world, p[None])[0])
            return dict(info, status='not winning' if inside else 'left the certified set')
        row = (int(res['node'][0]), int(res['option'][0]))
        held = k['held']
        if held is not None and row != held:
            kept = self._held_row(gen, st, node, prop, prog, held, gen.g.get(row))
            if kept is not None:
                res, row = kept, held
        k['held'], k['node'] = row, int(res['node'][0])
        u = res['u'][0, :7].numpy().astype(float)
        t = np.arange(sub + 1)[:, None] * DT
        P = p + v * t + 0.5 * u * t * t - self.offset
        V = v + u * t
        return dict(info, status='ok', u=u, P=P, V=V, U=np.tile(u, (sub, 1)), dt=DT)

    # ------------------------------------------------------------------------------------------------ v2 screen
    def _v2(self, q0, poses, goals, status, clear, problem, info):
        """(v2 screen) plan_pose's search with escalation (escalate), goal widening (goal_widen_on_refusal) and the
        shortcut post-pass (shortcut): ((trajectory, pose index) or None, status). With escalate and goal widening off
        it searches the same levels in the same way as plan_pose's own loop."""
        base = self.cfg
        widen = base['goal_widen_on_refusal']
        state = dict(status=status)

        def levels(goals, own):                                            # every level in turn, as plan_pose's loop
            for i, level in enumerate(self.levels):
                if i and state['status'] not in level['on']:
                    break
                self._use(level)
                g = goals
                if i and own and level.get('goals_own'):                   # (an overlay with goal fields: its own goals)
                    g, info.setdefault('level_goals', {})[str(i)] = self._goals(q0, poses, clear)
                info['level'] = i
                for k in ('cut', 'furthest'):                              # (set per level by _search: the answering /
                    info.pop(k, None)                                      # last level's only)
                tried, planned = info['tried'], info['planned']
                if g:
                    res, state['status'] = self._search(q0, g, problem, info, i)
                elif i:
                    res, state['status'] = None, 'no clear configuration'
                else:
                    res = None
                info.setdefault('level_status', []).append(              # (per level searched, in order; a second pass
                    dict(level=i, widened=not own, status='ok' if res is not None else state['status'],   # with widened goals
                         tried=info['tried'] - tried, planned=info['planned'] - planned, cut=info.get('cut')))   # appends)
                if res is not None:
                    return res, i
            return None, None
        try:
            result, i = levels(goals, True)
            if result is None and widen and state['status'] in base['goal_widen_on']:
                self._use(self.levels[0])
                self.cfg = _merge(base, GOAL_WIDEN if widen is True else widen)
                try:
                    wide, info['goals_widened'] = self._goals(q0, poses, clear)
                finally:
                    self.cfg = base
                info.update(widened=True, status_before_widening=state['status'])
                if wide:                                                   # (every level again, with the widened goals)
                    result, i = levels(wide, False)
            if result is not None and self.levels[i]['cfg']['shortcut']:
                try:                                                       # (a post-pass never costs an accepted answer)
                    result = self._shortcut(q0, result, problem, self.levels[i]['cfg'], info)
                except Exception as error:
                    rec = info.get('shortcut')
                    if not isinstance(rec, dict):
                        rec = info['shortcut'] = dict(mode=self.levels[i]['cfg']['shortcut'])
                    rec['why'] = f'error: {error!r}'
                    if info.get('cert_tier') is not None:                  # (never set before the post-pass returns)
                        info['tier'] = info.pop('cert_tier')
        finally:
            self._use(self.levels[0])
        return result, ('ok' if result is not None else state['status'])

    def _reach(self, local, frame):
        """(v2) per joint k, a bound of the distance of every sphere centre that joint k moves from joint k's axis
        (the same chain bound as _sphere_hits' L0): a joint step dq moves no centre more than sum_k |dq_k| reach_k."""
        tr = np.array([np.hypot(a, d) for a, d, _ in self.franka.DH])
        norm = np.linalg.norm(local, axis=1)
        L0 = np.array([[tr[i + 1:f + 1].sum() + n if i <= f else 0. for f, n in zip(frame, norm)] for i in range(7)])
        return L0.max(1)

    def _dense(self, P, reach, step):
        """(v2) the polyline P (N, 7) interpolated so that no sphere moves more than `step` (m) between consecutive
        points (reach: _reach)."""
        if len(P) < 2:
            return np.asarray(P, float)
        D = np.diff(P, axis=0)
        n = np.maximum(1, np.ceil((np.abs(D) @ reach) / step - 1e-12).astype(int))   # pieces per segment
        t = np.concatenate([np.arange(k) / k for k in n])
        seg = np.repeat(np.arange(len(D)), n)
        return np.vstack([P[seg] + t[:, None] * D[seg], P[-1:]])

    def _clearance(self, Q, problem):
        """(v2) the smallest gap beyond R of the swept obstacles and the smallest support gap over Q (chunked)."""
        frame, local, radius, _, a_, u_, d_, R, grow = problem
        g = s = np.inf
        for k in range(0, len(Q), 2000):
            q = Q[k:k + 2000]
            if len(a_):
                g = min(g, float(self._gap(q, frame, local, radius, a_, u_, d_, R).min()))
            if self.support:
                s = min(s, float(self._support_gap(q, frame, local, radius, grow).min()))
        return g, s

    def _retime(self, V, v_max, a_max):
        """(v2) the polyline V (m, 7) as a trajectory every DT (without V[0]): each segment a synchronised rest-to-rest
        trapezoid (or triangle) of the largest joint, at most v_max and a_max on every joint (the fastest exact
        traversal: a corner of a polyline must be passed at rest)."""
        T, segs = [0.], []
        for p, q in zip(V[:-1], V[1:]):
            L = float(np.abs(q - p).max())
            if L < 1e-12:
                continue
            vs, as_ = v_max / L, a_max / L                                 # (in path parameter s per s, s per s^2)
            if vs * vs / as_ >= 1.:                                        # triangle
                tau, ta = 2. * np.sqrt(1. / as_), np.sqrt(1. / as_)
                vs = as_ * ta
            else:
                ta = vs / as_
                tau = 1. / vs + ta
            segs.append((p, q - p, tau, ta, vs, as_))
            T.append(T[-1] + tau)
        if not segs:
            return np.asarray(V[-1:], float)
        steps = int(np.ceil(T[-1] / DT - 1e-9))
        out, j = [], 0
        for k in range(1, steps + 1):
            t = min(k * DT, T[-1])
            while j < len(segs) - 1 and t > T[j + 1]:
                j += 1
            p, D, tau, ta, vs, as_ = segs[j]
            u = min(max(t - T[j], 0.), tau)
            if u < ta:
                s = 0.5 * as_ * u * u
            elif u > tau - ta:
                s = 1. - 0.5 * as_ * (tau - u) ** 2
            else:
                s = 0.5 * as_ * ta * ta + vs * (u - ta)
            out.append(p + min(max(s, 0.), 1.) * D)
        out[-1] = V[-1].astype(float)
        return np.array(out)

    def _shortcut(self, q0, result, problem, cfg, info):
        """(v2 shortcut, CERTIFICATE-WEAKENING) the accepted HERMES path (trajectory, pose index) shortened (CFG
        shortcut); the original when no shorter one passes."""
        traj, n = result
        frame, local, radius, _, a_, u_, d_, R, grow = problem
        began, mode = time.perf_counter(), cfg['shortcut']
        tol_p = cfg['check_tol'] if cfg['path_tol'] is None else float(cfg['path_tol'])
        P = np.vstack([q0, traj])
        rec = dict(mode=mode, path_s_before=round(len(traj) * DT, 3), checks=0)
        info['shortcut'] = rec
        reach = self._reach(local, frame)
        boxes = None
        if mode == 'box':
            kept = getattr(self, '_worlds', {}).get(int(n))
            if kept is None or np.abs(kept[3] - traj[-1]).max() > 1e-2:   # (the world of this answer's goal)
                rec.update(why='no world for the answer', s=round(time.perf_counter() - began, 4))
                return result
            world = kept[2]
            if not len(world.boxes):                                       # (review: nothing to stay inside)
                rec.update(why='no boxes in the world', s=round(time.perf_counter() - began, 4))
                return result
            boxes = np.array([np.array(world._metric(lo, hi)) for lo, hi in world.boxes.values()])   # (B, 2, 7), q + offset
            rec['boxes'] = len(boxes)

        margin = float(cfg['path_margin'])
        s_margin = float(cfg['shortcut_margin']) if mode == 'R' and len(a_) else 0.
        gP = self._gap(P, frame, local, radius, a_, u_, d_, R) if s_margin > 0 else None   # (HERMES's own points' gaps)
        if s_margin > 0:
            rec['shortcut_margin_mm'] = round(1e3 * s_margin, 2)

        def ok(p, q, top, a=None, b=None):                                 # one straight joint segment (P's points a..b
            rec['checks'] += 1                                             # replaced): (passes, the running largest gap
            if mode == 'R':                                                # at its end)
                Q = self._dense(np.array([p, q]), reach, cfg['shortcut_step'])
                g = self._gap(Q, frame, local, radius, a_, u_, d_, R) if len(a_) else np.full(len(Q), np.inf)
                if self.support and float(self._support_gap(Q, frame, local, radius, grow).min()) < -tol_p:
                    return False, top
                run = np.maximum.accumulate(np.r_[top, g])[1:]
                bound = -tol_p if margin <= 0 else np.minimum(margin, np.maximum(run, 0.)) - tol_p   # (path_margin's rule,
                good = bool((g >= bound).all())                            # on the dense points)
                if good and s_margin > 0 and b is not None and b > a + 1:  # (shortcut_margin: a real shortcut, not two
                    good = bool((g >= min(s_margin, float(gP[a:b + 1].min())) - tol_p).all())   # adjacent HERMES points)
                return good, float(run[-1])
            k = max(1, int(np.ceil(np.abs(q - p).max() / cfg['shortcut_box_step'])))
            Q = p[None] + np.linspace(0., 1., k + 1)[:, None] * (q - p)[None] + self.offset
            inside = ((Q[:, None] >= boxes[None, :, 0] - 1e-12) & (Q[:, None] <= boxes[None, :, 1] + 1e-12)).all(-1)   # (k+1, B)
            return bool((inside[:-1] & inside[1:]).any(1).all()), top

        def greedy(V, I):                                                  # from each vertex, the farthest reachable one
            keep, i = [0], 0                                               # (I: the vertices' indices in P)
            top = float(self._gap(V[:1], frame, local, radius, a_, u_, d_, R)[0]) if len(a_) else np.inf
            while i < len(V) - 1:
                j = len(V) - 1
                good, nxt = ok(V[i], V[j], top, I[i], I[j])
                if not good:
                    good, nxt = ok(V[i], V[i + 1], top, I[i], I[i + 1])
                    if not good:
                        return None
                    lo, hi = i + 1, j                                      # (lo reachable, hi not: bisection)
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        good, t = ok(V[i], V[mid], top, I[i], I[mid])
                        lo, hi, nxt = (mid, hi, t) if good else (lo, mid, nxt)
                    j = lo
                keep.append(j)
                i, top = j, nxt
            return keep
        V, I = P, np.arange(len(P))
        for r in range(int(cfg['shortcut_rounds'])):
            keep = greedy(V, I)
            if keep is None:
                rec.update(why='a segment of the path itself fails the test' if r == 0 else 'round failed', rounds=r)
                if r == 0:
                    rec['s'] = round(time.perf_counter() - began, 4)
                    return result
                break
            done = len(keep) == len(V)
            V, I = V[keep], I[keep]
            if done:
                break
        new = self._retime(V, 0.999 * cfg['kind']['v_max'], 0.999 * cfg['kind']['a_max'])
        rec.update(vertices=len(V), path_s_after=round(len(new) * DT, 3))
        # the adapter's final checks on the new trajectory, as in _search (swept obstacles at R, supports)
        gaps = self._gap(new, frame, local, radius, a_, u_, d_, R) if len(a_) else np.full(len(new), np.inf)
        bound = -tol_p
        if cfg['path_margin'] > 0:
            bound = np.minimum(cfg['path_margin'], np.maximum(np.maximum.accumulate(gaps), 0.)) - tol_p
        why = None
        if (gaps < bound).any():
            why = 'final check: nearer than the required distance'
        elif s_margin > 0 and float(gaps.min()) < min(s_margin, float(gP.min())) - tol_p:
            why = 'final check: shortcut_margin'
        elif self.support and float(self._support_gap(new, frame, local, radius, grow).min()) < -tol_p:
            why = 'final check: into a support'
        elif (new + self.offset < self.lim_lo - 1e-6).any() or (new + self.offset > self.lim_hi + 1e-6).any():
            why = 'joint limit'
        elif len(new) >= len(traj):
            why = 'not shorter'
        if why is None and mode == 'R':                                    # (logging: the dense clearance of the polyline)
            g, s = self._clearance(self._dense(V, reach, cfg['shortcut_step']), problem)
            rec['dense_gap_mm'] = round(1e3 * min(g, s), 3)
            rec['dense_bound_mm'] = round(1e3 * (min(g, s) - 0.5 * cfg['shortcut_step']), 3)   # (between tested points)
        rec.update(why=why, s=round(time.perf_counter() - began, 4), gap_mm=round(1e3 * float(gaps.min()), 2) if len(a_) else None)
        if why is not None:
            return result
        info.update(cert_tier=info.get('tier'), tier='shortcut' if mode == 'R' else 'tube')
        return new, n

    # ------------------------------------------------------------------------------------------------ warm-up, prepare
    def _warm(self):
        """One detour-style request at construction, with a swept obstacle beside the move and a support (as
        CuroboArm.__init__: planner.warmup plus one detour-style call, outside every request's seconds): the support
        test, the goals inside the pose tolerance and the relaxed worlds run once here. Seconds; whatever it answers
        is dropped (self.warm = its status)."""
        began = time.perf_counter()
        keep, self.warm = self.support, None
        try:
            mid = (self.lo + self.hi) / 2 - self.offset
            end = mid.copy()
            end[0] += 0.3
            ends = [self.hand_pose(mid + f * (end - mid), np.zeros(2)) for f in (0., 0.6, 0.8, 1.)]
            x0 = self.base[0]
            c = 0.5 * (ends[0][0] + ends[-1][0])
            c = c + 0.25 * (c - x0) / max(np.linalg.norm(c - x0), 1e-9)   # (beyond the hand's arc, seen from the base)
            self.support = [(x0 + np.array([-2., -2., -3.]), x0 + np.array([2., 2., -2.5]))]
            self.warm = self.plan_pose(mid, ends[1:], np.zeros(2), c[None], c[None] + [0., 0., 0.05], np.zeros((1, 3)), np.array([0.05]))[1]
        except Exception as error:                                         # (a warm-up never stops the planner's start)
            self.warm = f'error: {error!r}'
        self.support, self._worlds = keep, {}
        return time.perf_counter() - began

    def prepare(self, q_pred, poses, fingers, a, b, dv, R, hand_extra=0.):
        """Work ahead of need (hacs/core/method.py _prepare, spec detour_prepare): the plan from the configuration q_pred
        the arm is predicted to have when the detour will be asked for. Returns what handover() needs of it (the
        world of the pose reached: HERMES's boxes, generator and solved game, the goal configuration, the
        relaxation and the supports' boxes), or None when there is no path. The path itself is not kept: the
        handover rolls HERMES's controller out again from the measured start."""
        plain = self.BoxWorld
        self.BoxWorld = self._recording(plain)                             # (the same plan; each box's pieces are noted)
        try:
            way, status, n = self.plan_pose(q_pred, poses, fingers, a, b, dv, R, hand_extra)
        finally:
            self.BoxWorld = plain
        kept = self._worlds.get(n) if way is not None else None
        self._worlds = {}
        if kept is None:
            return None
        cs, gen, world, q_goal, relax, boxes, lower = kept
        last = self.stats[-1] if self.stats else {}
        level = last.get('level') or 0                                     # (v2, review 2026-12-12: what answered; the
        v2 = dict(on=bool(last.get('v2')), level=level, level_cfg=self.levels[level]['cfg'],   # handover refuses an
                  widened=bool(last.get('widened')), tier=last.get('tier'))   # answer it would not reproduce)
        return dict(cs=cs, gen=gen, world=world, q_goal=np.array(q_goal, float), n=int(n), relax=relax, boxes=boxes, lower=lower,
                    fingers=np.array(fingers, float), q_pred=np.array(q_pred, float), cfg=self.cfg, v2=v2)

    def _recording(self, World):
        """`World` (the adapter's BoxWorld) noting, for every box it grows, the pieces whose freedom made it: the seed
        box and each face slab that BoxWorld.grow accepted (hermes/world.py grow: a box is the union of those, each
        tested free on its own). With `retest` set (handover), free() of a kept box is the same test again, piece by
        piece, instead of one test of the whole box. Why: BoxWorld.refresh re-tests each kept box whole (world.py
        refresh: `self.free(blo, bhi)`), and FrankaCSpace.free_boxes calls a box not free when its bisection needs more
        than `budget` sub-boxes (8 here): a grown box of up to box_max cells a side then fails although every piece is
        free, and refresh dropped all 12 of 12 kept boxes with the obstacle unchanged (2026-12-11). Tier C: the kept
        boxes' freedom at handover is HERMES's free test applied to the pieces HERMES's own grow tested, not to the
        whole box at once; route, cover, grow, game and controller are HERMES's."""
        made = getattr(self, '_rec_made', None)
        if made is not None and made[0] is World:
            return made[1]

        class Recording(World):
            pieces, _now, retest = None, None, False

            def grow(self, seed_lo, seed_hi=None, prefer=None):
                self._now = []
                try:
                    box = super().grow(seed_lo, seed_hi, prefer)
                finally:
                    now, self._now = self._now, None
                if box is not None:
                    if self.pieces is None:
                        self.pieces = {}
                    self.pieces.setdefault(box, now)
                return box

            def free(self, a, b):
                key = (tuple(a), tuple(b))
                if self.retest and self._now is None and self.pieces and key in self.pieces:
                    return all(World.free(self, x, y) for x, y in self.pieces[key])
                ok = super().free(a, b)
                if ok and self._now is not None:
                    self._now.append(key)
                return ok
        self._rec_made = (World, Recording)
        return Recording

    def handover(self, kept, q0, poses, fingers, a, b, dv, R, hand_extra=0.):
        """The request answered from a world kept by prepare() (tier C; nothing of the kept PATH is used):
          1. the fingers as prepared, the settings the same;
          2. the kept goal configuration's hand link within the pose tolerance of one of THIS request's poses (the
             earliest: the index returned) and clear of this request's obstacles at R and of the supports;
          3. the free test rebound to this request's obstacles, growth and start (as _world builds it), its cache
             emptied, no zone;
          4. HERMES's own BoxWorld.refresh (hermes/world.py) from the measured start at rest: every kept box is
             tested again with the new free test and dropped if not free, the game is solved again, and the start is
             made winning (a route and boxes from the start's cell where it is not), within handover_tests free tests;
          5. HERMES's controller rolled out from the measured start (_drive) and the same final checks as _search
             (every point at R from the swept obstacles, outside the supports).
        (waypoints, 'ok', pose index) as plan_pose, or ('invalid', why): plan_pose then plans afresh. What HERMES's
        certificate covers is as for a fresh plan: the boxes are those its free test accepts NOW, the game is solved
        on them now, the controller runs from the measured state."""
        t0 = time.perf_counter()
        cfg = self.cfg
        tol = cfg['check_tol']
        tol_path = cfg['path_tol'] if cfg.get('path_tol') is not None else tol
        info = dict(poses=len(poses), tried=0, planned=0, relax=kept.get('relax'), status=None, cut=None, tries=[], handover=True)

        def invalid(why):
            self._handed = dict(prepared=why, handover_s=round(time.perf_counter() - t0, 4),
                                **{k: info[k] for k in ('refresh_s', 'drive_s', 'check_s', 'dropped', 'boxes_added', 'handover_tests') if k in info})
            return 'invalid', why
        try:
            if kept.get('cfg') is not cfg or cfg['free_test'] != 'spheres' or cfg['free_first']:
                return invalid('other settings')
            fingers = np.asarray(fingers, float)
            if kept['fingers'].shape != fingers.shape or np.abs(kept['fingers'] - fingers).max(initial=0.) > 1e-4:
                return invalid('fingers moved')
            x0, r0 = self.base
            q0 = np.asarray(q0, float)
            a_, b_, d_ = (np.atleast_2d(a) - x0) @ r0, (np.atleast_2d(b) - x0) @ r0, np.atleast_2d(dv) @ r0
            u_ = b_ - a_
            # (v2, review 2026-12-12) the handover rolls level 0's controller out again and never shortcuts: it refuses
            # (-> the fresh plan, i.e. the screened method) a prepared answer from an escalation level, from widened
            # goals or shortened, and any request the shortcut would act on
            pv2 = kept.get('v2') or {}
            v2_here = ((cfg['escalate'] or cfg['goal_widen_on_refusal'] or cfg['shortcut'])
                       and not (cfg['v2_static_only'] and len(d_) and float(np.abs(d_).max()) > cfg['zone_dv']))
            if pv2.get('level') or pv2.get('widened') or pv2.get('tier') in ('shortcut', 'tube'):
                return invalid(f"v2: prepared answer from level {pv2.get('level')}, widened {pv2.get('widened')}, tier {pv2.get('tier')}")
            if v2_here and cfg['shortcut']:
                return invalid('v2: shortcut on for this request')
            R = np.broadcast_to(np.asarray(R, float), (len(a_),)).copy()
            grow = float(R.min())
            frame, local, radius = self._spheres(q0, fingers, hand_extra)
            info['start_gap_mm'] = round(1e3 * float(self._gap(q0[None], frame, local, radius, a_, u_, d_, R)[0]), 2)
            if info['start_gap_mm'] < -1e3 * tol or len(a_) + len(self.support) > cfg['max_obstacles']:
                return invalid('start or obstacles (the fresh plan says)')
            if self.support and float(self._support_gap(q0[None], frame, local, radius, grow)[0]) < -tol:
                return invalid('start or obstacles (the fresh plan says)')
            poses = list(poses)[:GOALSET]
            q_goal, relax, lower = kept['q_goal'], kept['relax'], kept['lower']
            P, Rm = np.array([p for p, _ in poses], float).reshape(-1, 3), np.array([r for _, r in poses], float).reshape(-1, 3, 3)
            e_p, e_r = self._hand_error(np.tile(q_goal, (len(poses), 1)), P, Rm)
            match = np.flatnonzero((e_p <= self.tolerance[0]) & (e_r <= self.tolerance[1]))
            if not len(match):
                return invalid('goal outside the new poses')
            n = int(match[0])
            g_gap = min(float(self._gap(q_goal[None], frame, local, radius, a_, u_, d_, R)[0]),
                        float(self._support_gap(q_goal[None], frame, local, radius, grow)[0]))
            if g_gap < -tol:
                return invalid('goal not clear')
            cs, gen, world = kept['cs'], kept['gen'], kept['world']
            start, g = q0 + self.offset, q_goal + self.offset
            self._exact = (frame, local, radius, a_, u_, d_)
            boxes = self._supports(lower) if self.support and lower is not None else []
            far = None if cfg['relax_radius'] is None else (np.array([start, g]), float(cfg['relax_radius']), np.maximum(R, 1e-4))
            cs._hits = self._sphere_hits(cs, np.maximum(R - relax, 1e-4), boxes, far, None)
            cs.cache.clear()
            cs.cache_ver.clear()
            cs.zones, cs.zone_z = [], {}
            had, before = len(world.boxes), cs.tests
            if getattr(world, 'trace', None) is not None:
                world.trace = []
            cs.guard = (cs.tests + int(cfg['handover_tests']), None)
            if hasattr(world, 'retest'):                                   # (kept boxes: tested piece by piece, _recording)
                world.retest = True
            t1 = time.perf_counter()
            try:
                res = world.refresh(start, np.zeros(7))
            except _RouterLimit:
                res = None
            finally:
                cs.guard = None
            info.update(refresh_s=round(time.perf_counter() - t1, 4), handover_tests=int(cs.tests - before), boxes_kept=had,
                        dropped=None if res is None else int(res.get('dropped', 0)),
                        boxes_added=None if res is None else int(res.get('boxes_added', 0)))
            if res is None:
                return invalid('router limit')
            if not res['winning']:
                return invalid('not winning')
            t2 = time.perf_counter()
            traj, why, what = self._drive(gen, res['node'], q0, q_goal, cs, cs.centre, world)
            info.update(drive_s=round(time.perf_counter() - t2, 4))
            if traj is None:
                return invalid(why)
            t3 = time.perf_counter()
            gap = float(self._gap(traj, frame, local, radius, a_, u_, d_, R).min())      # (the final checks, as _search)
            info['gap_mm'] = round(1e3 * gap, 2)
            if self.support:
                sgap = float(self._support_gap(traj, frame, local, radius, grow).min())
                info['support_gap_mm'] = round(1e3 * sgap, 2)
            info.update(check_s=round(time.perf_counter() - t3, 4))
            if gap < -tol_path:
                return invalid('nearer than the required distance')
            if self.support and sgap < -tol_path:
                return invalid('into a support')
            if (cfg['moving_path_max'] is not None and len(d_) and float(np.abs(d_).max()) > cfg['zone_dv']
                    and len(traj) * DT > cfg['moving_path_max']):
                return invalid('path longer than moving_path_max')
        except Exception as error:                                         # (anything unforeseen: the fresh plan)
            return invalid(f'error: {error!r}')
        info.update(what, status='ok', prepared='valid', goal=n, path_s=round(len(traj) * DT, 2), boxes=len(world.boxes),
                    s=round(time.perf_counter() - t0, 4))
        self.stats.append(info)
        self.dense = traj
        return self._waypoints(np.vstack([q0, traj])), 'ok', n
