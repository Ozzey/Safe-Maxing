"""Lazy boxes and local updates for systems of decoupled double-integrator axes (``docs/plans/2026-10-26-paper-plan.md``
§3.2; generalises Safe-Maxxing's kitchen world from 3 axes to ``D`` and from a cached occupancy grid to box tests).

The workspace is ``D`` position axes over ``[lo, hi]`` with obstacles given as closed axis-aligned boxes. Nothing is
gridded globally: a **coarse cell** has side ``cell`` (a multiple of every axis kind's ``η``), and every safety test is
"does this box of coarse cells meet an obstacle" (closed boxes, touching counts — conservative).

- ``build(p0, v0)``: A* over coarse cells from the start to the target region; boxes grown greedily around the route
  (each as large as the obstacles and ``box_max`` allow), every pair of boxes overlapping by at least the smallest
  port width joined by overlap ports, the target box given the target set, the game solved. Cost grows with the region
  the route uses, not with the workspace.
- ``move_obstacle(i, lo, hi)``: the boxes that meet the obstacle's new position are dropped (with their ports) —
  every other box, port and rank map stays — then, if the current state is no longer winning, a route from it is
  covered by new boxes and the game re-solved. Per-axis fixpoints are memoised by content, so boxes of a size seen
  before cost nothing; an update costs what it changes.

Every node is a box: its per-axis safe sets are all-true, so the product structure (``docs/reference/soundness.md``
O2) is exact. Positions outside every box are treated as unsafe.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .generator import T_OPT, Generator, Node


class IdentityChart:
    """The node's axes are the measured state's: ``st["p"], st["v"] (N, D)``; the action is the acceleration."""

    exact = True

    def coords(self, st):
        return st["p"].double(), st["v"].double()

    def inputs(self, st, u_raw):
        return u_raw.double()

    def compose(self, st, u):
        return u

    def to_raw(self, p, v, st):
        return {"p": p, "v": v}


@dataclass
class WorldStats:
    boxes_added: int = 0
    boxes_dropped: int = 0
    route_cells: int = 0
    explored: int = 0
    timings: dict = field(default_factory=dict)


class BoxWorld:
    def __init__(self, gen: Generator, kinds: list[str], lo: list[float], hi: list[float], cell: float,
                 obstacles: list[tuple[list[float], list[float]]], target: tuple[list[float], list[float]],
                 box_max: int = 16, cls: str = "free", chart=None, max_explore: int = 200_000,
                 repair_rounds: int = 3, route_weight: float = 3.0, free_box=None, free_boxes=None,
                 rrt_iters: int = 0, rrt_step: int = 8, seed: int = 0, brake_box: bool = False):  # fmt: skip
        """``free_box(a, b) -> bool`` (optional): a further test of the coarse-cell box ``[a, b)`` — obstacles that are
        not boxes in the axis coordinates (an arm in joint space, ``hermes.robots.franka_cspace``); it must be sound
        (True only if every state of the box is safe) and is combined with the box ``obstacles``. After its obstacles
        change, ``refresh`` drops the boxes it no longer accepts and re-plans. ``free_boxes(list of (a, b)) -> list of
        bool`` (optional): the same predicate batched, used by ``route`` for all neighbours of an expanded anchor.
        ``rrt_iters > 0``: when A* (``max_explore``) finds no route, ``route_rrt`` (bidirectional RRT-Connect on the
        same anchor lattice, ``rrt_step`` cells per extension, seeded with ``seed``) tries; 0 keeps A* only.
        ``brake_box``: when planning from a moving state, first grow a box from the start cube along the velocity
        (room to brake); off by default (the tier-3 tasks were run without it)."""
        self.gen, self.kinds, self.D = gen, list(kinds), len(kinds)
        self.free_box, self.free_boxes = free_box, free_boxes
        self.rrt_iters, self.rrt_step, self.rng = int(rrt_iters), int(rrt_step), np.random.default_rng(seed)
        self.brake_box = bool(brake_box)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.cell = float(cell)
        self.ncell = np.floor((self.hi - self.lo) / self.cell + 1e-9).astype(np.int64)
        self.sub = []
        for k in self.kinds:
            r = self.cell / gen.engines[k].kind.eta
            if abs(r - round(r)) > 1e-9:
                raise ValueError(f"cell {cell} is not a multiple of kind {k}'s eta {gen.engines[k].kind.eta}")
            self.sub.append(round(r))
        self.obs = [(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)) for a, b in obstacles]
        self.ncell = [int(x) for x in self.ncell]
        self._refresh_obstacles()
        self.target = (np.asarray(target[0], dtype=np.float64), np.asarray(target[1], dtype=np.float64))
        self.box_max, self.cls, self.chart = int(box_max), cls, chart or IdentityChart()
        self.max_explore, self.repair_rounds, self.route_weight = max_explore, repair_rounds, route_weight
        self.boxes: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}  # node id → (lo, hi) coarse cells
        self.target_node: int | None = None
        self.need = [max(1, math.ceil(self._min_port(k) / self.cell)) for k in self.kinds]
        self.m = list(self.need)
        self.stats = WorldStats()

    # ------------------------------------------------------------------------------------------ geometry
    def _min_port(self, kind: str) -> float:
        """Smallest axis length (m) whose all-safe invariant set is non-empty: an overlap thinner holds no port."""
        eng = self.gen.engines[kind]
        for n in range(1, 4096):
            if bool(eng.invariant(torch.ones(n, dtype=torch.bool)).any()):
                return n * eng.kind.eta
        raise RuntimeError(f"kind {kind}: no invariant set below 4096 cells")

    def _metric(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        return self.lo + np.asarray(a) * self.cell, self.lo + np.asarray(b) * self.cell

    def _obstacle_cells(self, ol: np.ndarray, oh: np.ndarray) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Inclusive coarse-cell bounds of the cells whose closed extent meets the closed obstacle: cell ``c`` meets it
        iff ``lo + c·cell ≤ oh`` and ``ol ≤ lo + (c+1)·cell``; rounded outward by ``1e-9`` cells (a near-touch counts as
        touching — conservative)."""
        cmin = np.ceil((ol - self.lo) / self.cell - 1 - 1e-9).astype(np.int64)
        cmax = np.floor((oh - self.lo) / self.cell + 1e-9).astype(np.int64)
        return tuple(int(x) for x in cmin), tuple(int(x) for x in cmax)

    def _refresh_obstacles(self) -> None:
        self._ocells = [self._obstacle_cells(ol, oh) for ol, oh in self.obs]

    def _in_grid(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        return all(0 <= a[i] < b[i] <= self.ncell[i] for i in range(self.D))

    def free(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        """The closed box of coarse cells ``[a, b)`` lies in the workspace and meets no obstacle (integer tests on the
        obstacles' outward-rounded cell bounds)."""
        D, nc = self.D, self.ncell
        for i in range(D):
            if a[i] < 0 or b[i] > nc[i] or b[i] <= a[i]:
                return False
        for omin, omax in self._ocells:
            meets = True
            for i in range(D):
                if a[i] > omax[i] or b[i] - 1 < omin[i]:
                    meets = False
                    break
            if meets:
                return False
        return self.free_box is None or bool(self.free_box(tuple(a), tuple(b)))

    def cell_of(self, p) -> tuple[int, ...]:
        c = np.floor((np.asarray(p, dtype=np.float64) - self.lo) / self.cell).astype(np.int64)
        return tuple(int(min(max(x, 0), n - 1)) for x, n in zip(c, self.ncell))

    # ------------------------------------------------------------------------------------------ route
    def _cube(self, c: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The route's moving cube at anchor ``c``: ``m = need`` coarse cells per axis (the smallest port width), so
        every routed corridor can hold a port."""
        return c, tuple(c[i] + self.m[i] for i in range(self.D))

    def route(self, start: tuple[int, ...], goal_anchors: set) -> list | None:
        """Weighted A* (``route_weight``: the route only has to exist, not be shortest) over cube anchors (2D-connected)
        whose cube is free, from ``start`` to any anchor in ``goal_anchors``: a corridor too thin for a port is never
        routed through."""
        if not goal_anchors or not self.free(*self._cube(start)):
            return None
        gmin = [min(g[i] for g in goal_anchors) for i in range(self.D)]
        gmax = [max(g[i] for g in goal_anchors) for i in range(self.D)]
        w = self.route_weight

        def h(c):  # L1 distance to the goal anchors' bounding box: O(D), a lower bound of the distance to any of them
            return w * sum(max(gmin[i] - c[i], 0, c[i] - gmax[i]) for i in range(self.D))

        openq = [(h(start), 0, start)]
        came, cost = {start: None}, {start: 0}
        while openq and len(cost) < self.max_explore:
            _, g, c = heapq.heappop(openq)
            if c in goal_anchors:
                out = [c]
                while came[out[-1]] is not None:
                    out.append(came[out[-1]])
                self.stats.explored += len(cost)
                return out[::-1]
            nbs = []
            for d in range(self.D):
                for s in (-1, 1):
                    nb = list(c)
                    nb[d] += s
                    nb = tuple(nb)
                    if nb not in cost:
                        nbs.append(nb)
            if self.free_boxes is not None and nbs:  # one batched call; free() then hits the predicate's cache
                self.free_boxes([self._cube(nb) for nb in nbs if self._in_grid(*self._cube(nb))])
            for nb in nbs:
                if not self.free(*self._cube(nb)):
                    continue
                cost[nb] = g + 1
                came[nb] = c
                heapq.heappush(openq, (g + 1 + h(nb), g + 1, nb))
        self.stats.explored += len(cost)
        return None

    def route_rrt(self, start: tuple[int, ...], goal_anchors: set) -> list | None:
        """Bidirectional RRT-Connect over cube anchors (each step moves one anchor coordinate by ±1, so the route is
        2D-connected as ``route``'s): extend one tree up to ``rrt_step`` cells from its node nearest (L1) to a random
        anchor (the other tree's root with probability 0.1), then greedily connect the other tree to the reached node;
        swap. ``rrt_iters`` extensions at most."""
        if not goal_anchors or not self.free(*self._cube(start)):
            return None
        goal = min(goal_anchors, key=lambda g: sum(abs(g[i] - start[i]) for i in range(self.D)))
        hi = np.asarray(self.ncell) - np.asarray(self.m)
        trees = [({start: None}, [start]), ({goal: None}, [goal])]

        def extend(tree, target, steps):
            parent, nodes = tree
            arr = np.asarray(nodes)
            c = nodes[int(np.abs(arr - np.asarray(target)).sum(1).argmin())]
            for _ in range(steps):
                diff = [target[i] - c[i] for i in range(self.D)]
                order = sorted((d for d in range(self.D) if diff[d]), key=lambda d: -abs(diff[d]))
                cand = [tuple(c[i] + (int(np.sign(diff[d])) if i == d else 0) for i in range(self.D)) for d in order]
                if self.free_boxes is not None and cand:
                    self.free_boxes([self._cube(n) for n in cand if n not in parent and self._in_grid(*self._cube(n))])
                nxt = next((n for n in cand if n in parent or self.free(*self._cube(n))), None)
                if nxt is None:
                    break
                if nxt not in parent:
                    parent[nxt] = c
                    nodes.append(nxt)
                c = nxt
                if c == target:
                    break
            return c

        def chain(parent, c):
            out = [c]
            while parent[out[-1]] is not None:
                out.append(parent[out[-1]])
            return out

        for it in range(self.rrt_iters):
            a, b = trees[it % 2], trees[1 - it % 2]
            if self.rng.random() < 0.1:
                target = b[1][0]
            else:
                target = tuple(int(x) for x in self.rng.integers(0, hi + 1))
            ca = extend(a, target, self.rrt_step)
            cb = extend(b, ca, 10 * max(self.ncell))
            if cb == ca:
                pa, pb = chain(a[0], ca), chain(b[0], ca)
                path = pa[::-1] + pb[1:] if it % 2 == 0 else pb[::-1] + pa[1:]
                self.stats.explored += len(trees[0][0]) + len(trees[1][0])
                return path
        self.stats.explored += len(trees[0][0]) + len(trees[1][0])
        return None

    def start_anchor(self, p) -> tuple[int, ...] | None:
        """A free cube anchor whose cube holds the cell of ``p`` (the one nearest to centring it)."""
        c = self.cell_of(p)
        best = None
        for o in np.ndindex(*self.m):
            a = tuple(c[i] - o[i] for i in range(self.D))
            if self.free(*self._cube(a)):
                score = sum(abs(o[i] - self.m[i] // 2) for i in range(self.D))
                if best is None or score < best[0]:
                    best = (score, a)
        return None if best is None else best[1]

    # ------------------------------------------------------------------------------------------ boxes
    def grow(self, seed_lo: tuple[int, ...], seed_hi: tuple[int, ...] | None = None, prefer=None):
        """A box of free coarse cells grown from the seed box ``[seed_lo, seed_hi)`` (a single cell by default), one
        layer per face per round (faces facing ``prefer`` first), each side at most ``box_max`` cells; None if the seed
        is not free."""
        lo = list(seed_lo)
        hi = list(seed_hi) if seed_hi is not None else [s + 1 for s in seed_lo]
        if not self.free(tuple(lo), tuple(hi)):
            return None
        faces = [(d, s) for d in range(self.D) for s in (-1, 1)]
        if prefer is not None:
            faces.sort(key=lambda f: -float(prefer[f[0]]) * f[1])
        grew = True
        while grew:
            grew = False
            if self.free_boxes is not None:  # prefetch this round's face slabs in one batch (the loop below re-tests
                slabs = []  # only the slabs an earlier face of the round has widened)
                for d, s in faces:
                    if hi[d] - lo[d] < self.box_max:
                        a, z = list(lo), list(hi)
                        a[d], z[d] = (lo[d] - 1, lo[d]) if s < 0 else (hi[d], hi[d] + 1)
                        if self._in_grid(tuple(a), tuple(z)):
                            slabs.append((tuple(a), tuple(z)))
                if slabs:
                    self.free_boxes(slabs)
            for d, s in faces:
                if hi[d] - lo[d] >= self.box_max:
                    continue
                a, z = list(lo), list(hi)
                if s < 0:
                    a[d], z[d] = lo[d] - 1, lo[d]
                else:
                    a[d], z[d] = hi[d], hi[d] + 1
                if self.free(tuple(a), tuple(z)):
                    if s < 0:
                        lo[d] -= 1
                    else:
                        hi[d] += 1
                    grew = True
        return tuple(lo), tuple(hi)

    def _target_cells(self, lo: tuple[int, ...], hi: tuple[int, ...]) -> list[torch.Tensor] | None:
        """Per-axis target region of a box: the axis cells whose closed extent lies in the target (any velocity)."""
        out = []
        for i, k in enumerate(self.kinds):
            eng = self.gen.engines[k]
            eta, n = eng.kind.eta, (hi[i] - lo[i]) * self.sub[i]
            x0 = self.lo[i] + lo[i] * self.cell
            j = torch.arange(n, dtype=torch.float64)
            inside = (x0 + j * eta >= self.target[0][i] - 1e-12) & (x0 + (j + 1) * eta <= self.target[1][i] + 1e-12)
            if not bool(inside.any()):
                return None
            out.append(inside[:, None].expand(n, eng.nv).clone())
        return out

    def add_box(self, lo: tuple[int, ...], hi: tuple[int, ...]) -> int:
        n = [(hi[i] - lo[i]) * self.sub[i] for i in range(self.D)]
        los = [float(self.lo[i] + lo[i] * self.cell) for i in range(self.D)]
        target = self._target_cells(lo, hi)
        node = Node("free", self.cls, list(self.kinds), los, [torch.ones(m, dtype=torch.bool) for m in n], self.chart,
                    target=target)  # fmt: skip
        nid = self.gen.add_node(node)
        if self.gen.nodes[nid].T is not None:
            self.target_node = nid if self.target_node is None else self.target_node
        for other, (olo, ohi) in self.boxes.items():
            if all(min(hi[i], ohi[i]) - max(lo[i], olo[i]) >= self.need[i] for i in range(self.D)):
                self.gen.overlap_edges(nid, other)
        self.boxes[nid] = (lo, hi)
        self.stats.boxes_added += 1
        return nid

    def _holds(self, a: tuple[int, ...], b: tuple[int, ...], only: set | None = None) -> bool:
        """Some box (of ``only``, when given) contains the box ``[a, b)``."""
        for nid, (lo, hi) in self.boxes.items():
            if only is not None and nid not in only:
                continue
            if all(lo[i] <= a[i] and b[i] <= hi[i] for i in range(self.D)):
                return True
        return False

    def winning_boxes(self) -> set:
        from .generator import SAFE_OPT  # noqa: PLC0415

        return {n for (n, o) in self.gen.g if o != SAFE_OPT and n in self.boxes}

    def cover(self, route: list, only: set | None = None) -> int:
        """Boxes along a route of cubes: a new box, grown from the cube and its predecessor, wherever a cube lies in no
        single box (no single box of ``only``, when given — the repair pass covers what lies outside the winning
        boxes)."""
        added = 0
        for j, c in enumerate(route):
            a, b = self._cube(c)
            if self._holds(a, b, only):
                continue
            if j > 0:  # seed with the previous cube too: the new box then overlaps the box holding it by a full port
                pa, pb = self._cube(route[j - 1])
                a = tuple(min(a[i], pa[i]) for i in range(self.D))
                b = tuple(max(b[i], pb[i]) for i in range(self.D))
            ahead = route[min(j + 4, len(route) - 1)]
            prefer = np.asarray(ahead) - np.asarray(c)
            box = self.grow(a, b, prefer if np.any(prefer) else None)
            if box is not None and box not in self.boxes.values():
                self.add_box(*box)
                added += 1
        return added

    def goal_anchors(self) -> set:
        """Cube anchors whose free cube lies in the target region's coarse cells (or holds them, when the target is
        thinner than a cube)."""
        a = self.cell_of(self.target[0] + 1e-9)
        b = self.cell_of(self.target[1] - 1e-9)
        out = set()
        lo = [min(a[i], b[i] + 1 - self.m[i]) for i in range(self.D)]
        hi = [max(a[i], b[i] + 1 - self.m[i]) for i in range(self.D)]
        for o in np.ndindex(*[hi[i] - lo[i] + 1 for i in range(self.D)]):
            c = tuple(lo[i] + o[i] for i in range(self.D))
            if self.free(*self._cube(c)):
                out.add(c)
        return out

    # ------------------------------------------------------------------------------------------ API
    def node_at(self, p) -> int | None:
        """A box holding position ``p`` (its deepest one), or None."""
        best, nid_b = -1.0, None
        for nid, (lo, hi) in self.boxes.items():
            ml, mh = self._metric(lo, hi)
            p_ = np.asarray(p, dtype=np.float64)
            if np.all(ml <= p_) and np.all(p_ < mh):
                depth = float(np.min(np.minimum(p_ - ml, mh - p_)))
                if depth > best:
                    best, nid_b = depth, nid
        return nid_b

    def winning(self, p, v) -> tuple[bool, int | None]:
        """Whether some box holding ``p`` has ``(p, v)`` in its winning set; and that box."""
        st = {"p": torch.as_tensor(np.asarray(p, dtype=np.float64))[None],
              "v": torch.as_tensor(np.asarray(v, dtype=np.float64))[None]}  # fmt: skip
        for nid in sorted(self.boxes, key=lambda n: -self._depth(n, p)):
            if self._depth(nid, p) < 0:
                continue
            if bool(self.gen.win(st, torch.tensor([nid])).all()):
                return True, nid
        return False, None

    def _depth(self, nid: int, p) -> float:
        lo, hi = self.boxes[nid]
        ml, mh = self._metric(lo, hi)
        p_ = np.asarray(p, dtype=np.float64)
        return float(np.min(np.minimum(p_ - ml, mh - p_)))

    def plan(self, p0, v0) -> dict:
        """Make ``(p0, v0)`` winning: route from its cell to the target, cover, solve; boxes already built are kept."""
        t0 = time.perf_counter()
        ok, nid = (False, None) if not self.boxes else self.winning(p0, v0)
        if ok:
            return {"winning": True, "node": nid, "boxes_added": 0, "s": time.perf_counter() - t0}
        sa = self.start_anchor(p0)
        goals = self.goal_anchors()
        r = None if sa is None else self.route(sa, goals)
        if r is None and sa is not None and self.rrt_iters > 0:
            r = self.route_rrt(sa, goals)
        if r is None:
            return {"winning": False, "node": None, "boxes_added": 0, "s": time.perf_counter() - t0, "route": None}
        self.stats.route_cells = len(r)
        added = 0
        v0_ = np.asarray(v0, dtype=np.float64)
        if self.brake_box and np.any(
            v0_ != 0
        ):  # a moving start: a box grown along the velocity first, so it has room to brake
            box = self.grow(*self._cube(r[0]), prefer=v0_)
            if box is not None and box not in self.boxes.values():
                self.add_box(*box)
                added += 1
        added += self.cover(r)
        tc = time.perf_counter()
        self.gen.solve()
        ok, nid = self.winning(p0, v0)
        for _ in range(self.repair_rounds):  # repair: cover the route where it leaves the winning boxes
            if ok:
                break
            more = self.cover(r, only=self.winning_boxes())
            if more == 0:
                break
            added += more
            self.gen.solve()
            ok, nid = self.winning(p0, v0)
        t1 = time.perf_counter()
        return {"winning": ok, "node": nid, "boxes_added": added, "route_cells": len(r), "s": t1 - t0,
                "solve_s": t1 - tc, "boxes": len(self.boxes)}  # fmt: skip

    def move_obstacle(self, i: int, lo, hi, p, v) -> dict:
        """Obstacle ``i`` moves to ``[lo, hi]``: drop the boxes that meet it, then re-plan from ``(p, v)`` if needed.
        Returns timings and counts (the update latency is ``s``)."""
        t0 = time.perf_counter()
        self.obs[i] = (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
        self._refresh_obstacles()
        omin, omax = self._ocells[i]
        drop = [nid for nid, (blo, bhi) in self.boxes.items()
                if all(blo[d] <= omax[d] and bhi[d] - 1 >= omin[d] for d in range(self.D))]  # fmt: skip
        for nid in drop:
            self.gen.remove_node(nid)
            self.boxes.pop(nid)
            if nid == self.target_node:
                self.target_node = None
        self.stats.boxes_dropped += len(drop)
        tp = time.perf_counter()
        if not self.boxes:
            res = self.plan(p, v)
        else:
            self.gen.solve()
            res = self.plan(p, v)
        res.update(dropped=len(drop), prune_s=tp - t0, s=time.perf_counter() - t0)
        return res

    def refresh(self, p, v) -> dict:
        """The ``free_box`` predicate's obstacles changed: drop every box it no longer accepts, then re-plan from
        ``(p, v)`` (as ``move_obstacle``). Returns timings and counts (the update latency is ``s``)."""
        t0 = time.perf_counter()
        drop = [nid for nid, (blo, bhi) in self.boxes.items() if not self.free(blo, bhi)]
        for nid in drop:
            self.gen.remove_node(nid)
            self.boxes.pop(nid)
            if nid == self.target_node:
                self.target_node = None
        self.stats.boxes_dropped += len(drop)
        tp = time.perf_counter()
        if self.boxes:
            self.gen.solve()
        res = self.plan(p, v)
        res.update(dropped=len(drop), prune_s=tp - t0, s=time.perf_counter() - t0)
        return res

    def nodes_tensor(self, nid: int, N: int) -> torch.Tensor:
        return torch.full((N,), nid, dtype=torch.long)


__all__ = ["BoxWorld", "IdentityChart", "T_OPT"]
