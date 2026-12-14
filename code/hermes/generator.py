"""The synthesis generator: a lazy product abstraction, a reach-avoid game over ports, and the maximally permissive
action set as the runtime / RL action space (D13, ``docs/plans/2026-10-23-reach-avoid-generator.md`` §2–§4).

**Nodes.** A node is a product of 1-D axis problems (``synth.axis``): a free-space box (3 translation + 3 rotation
axes, all cells safe) or a path (one coordinate, safe bins from the path's collision check). Its ``chart`` maps the
measured state to the node's axis coordinates and node inputs to the controller's action. Free nodes of one *class*
share coordinates (a global lattice), so their overlaps are exact.

**Ports and edges.** An edge ``ν → ν′`` carries a port: a product of per-axis cell sets, given in both nodes' cells.
Contract (checked on insertion): the source side is controlled-invariant in ``ν`` (a kernel: the robot can wait in
it) and the destination side lies in ``ν′``'s invariant set.

**Options and the game.** An *option* of a node is one of its out-edges (reach that edge's port) or its target
(reach and stay in the target kernel). Per option and axis the ranked reach set ``R`` (``AxisEngine.reach``) is
computed once. An edge *chains* into an option of its destination when its destination port lies in that option's
reach set on every axis. The winning options are the least fixpoint from the targets backwards; each gets a game
rank ``g`` (edges to the target). ``Win_ν = ⋃_{winning o} ∏_i R_{ν,o,i}`` (Lemmas 1 and 2 of the note).

**Runtime.** For each env the *rows* are (node, option) pairs applicable to its mode: every winning option of every
free node of its class (free mode) or of its path node (path mode), plus *switch rows*: the options a winning edge
into another mode chains into, when the state is in that edge's source port. Per row and axis the admissible input
boxes at the continuous state come from the rank maps (``levels_bank``); the row's admissible set is their product,
``A(x)`` is the union over rows. ``project`` returns the point of ``A(x)`` nearest (in the controller's action
space) to the continuity-weighted proposal; the row that attains it is the mode choice (a switch row enters its
destination's mode, with its gripper state). ``progress`` restricts every env to its rows of least game rank and
to inputs that lower the axis ranks (bounded-time completion, Theorem 2); ``candidates`` rolls out random progress
inputs through the nominal model (certified completion sequences for the planner).
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import torch

from .axis import RANK_INF, AxisEngine, AxisKind, RankBank

T_OPT = -1
"""Option id of a node's target (reach and stay in the target kernel)."""
SAFE_OPT = -3
"""The safety-only option of a node: stay in its invariant set. Offered only where no winning row holds the state (a
part moved and the plan's pieces are being rebuilt, D13 note §4.4): the robot stays safe and keeps moving, without a
completion guarantee until the update lands. It never enters the game (no chain, no game rank propagates from it)."""
SAFE_G = 1 << 20
SMALL_BATCH = 8
"""Up to this many fixpoint misses run one after another on the compiled kernels, more side by side on the thread
pool (measured 2026-10-24: 0.1–0.6 ms per problem; a few problems side by side were slower than in sequence)."""
GRIP_COST = 1e3
"""Projection cost of a row whose gripper state differs from the proposed one (the proposal's grip is honoured
whenever it is admissible)."""


class Chart(Protocol):
    """A node's coordinates. ``st``: the measured state (batch of ``N``), opaque to the generator. A chart that maps
    the measured state to the axes without approximation (the identity of a point mass, a feedback-linearised
    output) sets ``exact = True``; ``certify`` fails otherwise (``bad_chart``)."""

    exact: bool

    def coords(self, st: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """``(N, D)`` positions and velocities on the node's axes (metric, the global lattice's frame)."""

    def inputs(self, st: dict, u_raw: torch.Tensor) -> torch.Tensor:
        """``(N, D)`` node inputs whose composition is nearest to the action ``u_raw (N, A)``."""

    def compose(self, st: dict, u: torch.Tensor) -> torch.Tensor:
        """``(N, A)`` the controller's action executing node inputs ``u (N, D)``."""

    def to_raw(self, p: torch.Tensor, v: torch.Tensor, st: dict) -> dict:
        """The state at node coordinates ``(p, v)`` (nominal rollouts; ``st`` supplies what the node does not fix)."""


@dataclass
class Node:
    mode: str
    """``"free"`` for free-space boxes, the path's name for paths."""
    cls: str
    """Free nodes of one class share coordinates (and are applicable to each other's envs)."""
    kinds: list[str]
    lo: list[float]
    """Lower edge of each axis' position grid (metric)."""
    S: list[torch.Tensor]
    """``(n_i,)`` bool safe positions per axis."""
    chart: Chart
    grip: float = 1.0
    """Gripper state in this node (+1 open, −1 closed)."""
    label: dict = field(default_factory=dict)
    target: list[torch.Tensor] | None = None
    """Per-axis ``(n_i, nv_i)`` bool region of the task's target in this node (its kernel is the target)."""
    X0: list[torch.Tensor] | None = None
    """Per-axis ``(n_i, nv_i)`` bool state constraint (speed bounds into contact, spec thresholds); None: none."""
    id: int = -1
    W: list[torch.Tensor] = field(default_factory=list)
    T: list[torch.Tensor] | None = None

    @property
    def D(self) -> int:
        return len(self.kinds)


@dataclass
class Edge:
    src: int
    dst: int
    port_src: list[torch.Tensor]
    """``(n_i, nv_i)`` bool per source axis (a kernel in the source)."""
    port_dst: list[torch.Tensor]
    """``(n_j, nv_j)`` bool per destination axis."""
    kind: str = "overlap"
    id: int = -1


_POOL = None


def _pool():
    """A small thread pool for independent compiled fixpoints (``HERMES_TICK_THREADS`` workers)."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        from . import native  # noqa: PLC0415

        _POOL = ThreadPoolExecutor(max_workers=native.tick_threads(), thread_name_prefix="synth-fix")
    return _POOL


class ContractError(ValueError):
    pass


class Generator:
    def __init__(self, kinds: dict[str, AxisKind], device="cpu"):
        self.device = torch.device(device)
        self.engines = {k: AxisEngine(v, device) for k, v in kinds.items()}
        self.nodes: dict[int, Node] = {}
        self.edges: dict[int, Edge] = {}
        self.out: dict[int, list[int]] = {}
        self.rank: dict[tuple[int, int], list[torch.Tensor]] = {}
        """``(node, option) → per-axis rank maps`` (option: an out-edge id or ``T_OPT``)."""
        self.chain: dict[int, list[int]] = {}
        self.g: dict[tuple[int, int], int] = {}
        """Game rank of each winning option (edges to the target; the target itself 0)."""
        self._next = 0
        self._dirty = True
        self.ranks_exact = True
        """False on a per-tick safety restriction (``restricted_safe``): its rank maps are masked, not recomputed."""
        self._reuse()

    def _reuse(self) -> dict:
        """Caches shared by a game and its snapshots and restrictions (D13 note §4.6), all keyed by tensor identity or
        content, so a restriction rebuilds only what it changed: ``port_rows`` (an edge's port as a rank-0 row),
        ``chains`` (whether a destination option holds an edge's port), ``overlaps`` (the restored overlap ports of
        two nodes, by their safe sets), ``padded`` (rank maps padded for the banks)."""
        if "_reuse_c" not in self.__dict__:
            self._reuse_c = {"port_rows": {}, "chains": {}, "overlaps": {}, "padded": {}}
        return self._reuse_c

    # ------------------------------------------------------------------------------------------ building
    def add_node(self, node: Node) -> int:
        node.id = self._next
        self._next += 1
        node.S = [s.to(self.device).bool() for s in node.S]
        X0 = node.X0 or [None] * node.D
        node.W = [self.engines[k].invariant(s, x0) for k, s, x0 in zip(node.kinds, node.S, X0)]
        if node.target is not None:
            T = [w & self.engines[k].invariant(s, t if x0 is None else t & x0.to(t))
                 for k, s, t, x0, w in zip(node.kinds, node.S, node.target, X0, node.W)]  # fmt: skip
            if all(bool(t.any()) for t in T):
                node.T = T
                self.rank[(node.id, T_OPT)] = [self.engines[k].reach(s, t, x0)
                                               for k, s, t, x0 in zip(node.kinds, node.S, T, X0)]  # fmt: skip
        self.rank[(node.id, SAFE_OPT)] = [
            torch.where(w, torch.zeros_like(w, dtype=torch.int16), torch.full_like(w, RANK_INF, dtype=torch.int16))
            for w in node.W
        ]
        self.nodes[node.id] = node
        self.out[node.id] = []
        self._dirty = True
        return node.id

    def add_edge(self, edge: Edge) -> int:
        """Insert ``edge`` after checking its contract (raises ``ContractError``)."""
        s, d = self.nodes[edge.src], self.nodes[edge.dst]
        ps = [p.to(self.device).bool() for p in edge.port_src]
        pd = [p.to(self.device).bool() for p in edge.port_dst]
        if len(ps) != s.D or len(pd) != d.D:
            raise ContractError("port dimension")
        for k, S_i, W_i, P_i in zip(s.kinds, s.S, s.W, ps):
            if not bool(P_i.any()) or bool((P_i & ~W_i).any()):
                raise ContractError("source port empty or outside the source's invariant set")
            if not torch.equal(self.engines[k].invariant(S_i, P_i), P_i):  # P ⊆ W ⊆ X0: the constraint holds
                raise ContractError("source port is not controlled-invariant (not a kernel)")
        for W_j, P_j in zip(d.W, pd):
            if not bool(P_j.any()) or bool((P_j & ~W_j).any()):
                raise ContractError("destination port empty or outside the destination's invariant set")
        edge.port_src, edge.port_dst = ps, pd
        edge.id = self._next
        self._next += 1
        self.edges[edge.id] = edge
        self.out[edge.src].append(edge.id)
        X0 = s.X0 or [None] * s.D
        self.rank[(edge.src, edge.id)] = [self.engines[k].reach(S_i, P_i, x0)
                                          for k, S_i, P_i, x0 in zip(s.kinds, s.S, ps, X0)]  # fmt: skip
        self._dirty = True
        return edge.id

    def remove_node(self, nid: int) -> None:
        """Drop a node and its edges (a part moved through it); the game is re-solved on the next query."""
        for eid in [e for e, ed in self.edges.items() if nid in (ed.src, ed.dst)]:
            ed = self.edges.pop(eid)
            self.out[ed.src].remove(eid)
            self.rank.pop((ed.src, eid), None)
        self.nodes.pop(nid)
        self.out.pop(nid)
        self.rank.pop((nid, T_OPT), None)
        self.rank.pop((nid, SAFE_OPT), None)
        self._dirty = True

    def set_target(self, nid: int, target: list[torch.Tensor] | None) -> None:
        """Make ``target`` (per axis ``(n_i, nv_i)`` bool, or None) the node's target — a task whose goal changes (a
        shuttle between two points); the target option's rank map is recomputed and the game re-solved on the next
        query."""
        n = self.nodes[nid]
        n.target, n.T = target, None
        self.rank.pop((nid, T_OPT), None)
        if target is not None:
            X0 = n.X0 or [None] * n.D
            T = [w & self.engines[k].invariant(s, t if x0 is None else t & x0.to(t))
                 for k, s, t, x0, w in zip(n.kinds, n.S, target, X0, n.W)]  # fmt: skip
            if all(bool(t.any()) for t in T):
                n.T = T
                self.rank[(nid, T_OPT)] = [self.engines[k].reach(s, t, x0)
                                           for k, s, t, x0 in zip(n.kinds, n.S, T, X0)]  # fmt: skip
        self._dirty = True

    def overlap_edges(self, a: int, b: int) -> list[int]:
        """Edges both ways between two free nodes of one class through their overlap's kernel (empty if the overlap
        holds no invariant set on some axis). Cells are on the shared lattice, so the port is the same set seen from
        either box."""
        A, B = self.nodes[a], self.nodes[b]
        ports = self._overlap_ports(A, B)
        if ports is None:
            return []
        pa, pb = ports
        out = []
        for s, d, ps, pd in ((a, b, pa, pb), (b, a, pb, pa)):
            try:
                out.append(self.add_edge(Edge(s, d, ps, pd, "overlap")))
            except ContractError:
                pass
        return out

    def _overlap_ports(self, A: Node, B: Node):
        """``(port in A, port in B)``: the kernel of two free nodes' overlap (their safe sets intersected), each
        within its node's invariant set; None if the overlap holds no invariant set on some axis."""
        if A.cls != B.cls or A.kinds != B.kinds:
            return None
        pa, pb = [], []
        for k, lo_a, S_a, lo_b, S_b in zip(A.kinds, A.lo, A.S, B.lo, B.S):
            eng = self.engines[k]
            oa = round((lo_b - lo_a) / eng.kind.eta)  # B's first cell in A's cells
            lo, hi = max(0, oa), min(S_a.shape[0], oa + S_b.shape[0])
            if hi <= lo:
                return None
            S_o = S_a[lo:hi] & S_b[lo - oa : hi - oa]
            K = eng.invariant(S_o)
            if not bool(K.any()):
                return None
            Pa = torch.zeros(S_a.shape[0], eng.nv, dtype=torch.bool, device=self.device)
            Pb = torch.zeros(S_b.shape[0], eng.nv, dtype=torch.bool, device=self.device)
            Pa[lo:hi], Pb[lo - oa : hi - oa] = K, K
            pa.append(Pa & A.W[len(pa)])
            pb.append(Pb & B.W[len(pb)])
        if not all(bool(p.any()) for p in pa + pb):
            return None
        return pa, pb

    def _restore_overlaps(self, g: Generator, changed: set, exact: bool = True) -> int:
        """In a restricted game ``g``: every overlap edge of the static game that ``g`` dropped although both its
        nodes remain, at least one of them restricted, is recomputed on the restricted nodes (the kernel of their
        smaller overlap) and put back if non-empty. Its rank map: exact (``exact``), else the static one masked like
        every map of ``restricted_safe`` — by the source's new invariant sets, rank 0 only on the new port (safety
        exact, progress may stall; the exact re-rank replaces it). Returns how many came back."""
        back, jobs = 0, {}
        for eid, e in self.edges.items():
            if e.kind != "overlap" or eid in g.edges or e.src not in g.nodes or e.dst not in g.nodes:
                continue
            if e.src not in changed and e.dst not in changed:
                continue
            a, b = min(e.src, e.dst), max(e.src, e.dst)  # one computation per pair: the overlap is the same set
            A, B = g.nodes[a], g.nodes[b]
            memo = self._reuse()["overlaps"]
            key = (a, b, *(s.cpu().numpy().tobytes() for s in A.S + B.S))
            if key not in memo:  # a node's invariant set is a function of its safe set: the content is the key
                if len(memo) > 4096:
                    memo.clear()
                memo[key] = g._overlap_ports(A, B)
            ports = memo[key]
            if ports is not None and e.src != a:
                ports = (ports[1], ports[0])
            if ports is None:
                continue
            ps, pd = ports
            s = g.nodes[e.src]
            X0 = s.X0 or [None] * s.D
            ne = copy.copy(e)
            ne.port_src, ne.port_dst = ps, pd
            g.edges[eid] = ne
            g.out[e.src].append(eid)
            back += 1
            base = self.rank.get((e.src, eid))
            if not exact and base is not None:
                g.rank[(e.src, eid)] = [
                    torch.where(w & ((r > 0) | P), r, torch.full_like(r, RANK_INF)) if not (w.all() and P.equal(P0))
                    else r for r, w, P, P0 in zip(base, s.W, ps, e.port_src)
                ]  # fmt: skip
                continue
            g.rank[(e.src, eid)] = [None] * s.D
            for i, (k, S_i, P_i, x0) in enumerate(zip(s.kinds, s.S, ps, X0)):
                jobs.setdefault(k, []).append(((e.src, eid), i, (S_i, P_i, x0)))
        for k, js in jobs.items():  # the restored ports' rank maps: one memoised batch per kind
            for (key, i, _), r in zip(js, self.solve_batch(k, [j[2] for j in js], "reach")):
                g.rank[key][i] = r
        return back

    # ------------------------------------------------------------------------------------------ the game
    def options(self, nid: int) -> list[int]:
        n = self.nodes[nid]
        return list(self.out[nid]) + ([T_OPT] if n.T is not None else [])

    def solve(self) -> dict:
        """Chains, winning options and game ranks (incremental in cost: the per-axis reach sets are cached)."""
        self.chain = {}
        memo = self._reuse()["chains"]
        stacks: dict[int, tuple] = {}  # per destination: its options and, per axis, their unreachable cells stacked
        prints: dict[int, tuple] = {}  # per destination: its options and the identities of all their rank maps

        def stack(d: int) -> tuple:
            if d not in stacks:
                opts = self.options(d)
                maps = [self.rank[(d, o)] for o in opts]
                n_ax = len(maps[0]) if maps else 0
                stacks[d] = (opts, [torch.stack([m[i] >= RANK_INF for m in maps]) for i in range(n_ax)])
            return stacks[d]

        def fingerprint(d: int) -> tuple:
            if d not in prints:
                opts = tuple(self.options(d))
                maps = [t for o in opts for t in self.rank[(d, o)]]
                prints[d] = (opts, tuple(map(id, maps)), maps)
            return prints[d]

        for eid, e in self.edges.items():
            f = fingerprint(e.dst)
            c = memo.get(eid)  # the same edge and the same rank tensors (held, so ids stay unique): the same chain
            if c is None or c[0] is not e or c[1] != f[:2]:
                so, U = stack(e.dst)  # every option of the destination at once: one test per axis
                bad = torch.zeros(len(so), dtype=torch.bool)
                for P, Ui in zip(e.port_dst, U):
                    bad |= (Ui & P.to(Ui.device)[None]).flatten(1).any(1).cpu()
                c = (e, f[:2], [o for j, o in enumerate(so) if not bool(bad[j])], f[2])
                memo[eid] = c
            self.chain[eid] = list(c[2])
        g = {(nid, T_OPT): 0 for nid, n in self.nodes.items() if n.T is not None}
        # game rank of option (src, edge) = 1 + the least rank among the chained options of its destination: unit-cost
        # shortest paths to the targets, one backward breadth-first pass (the relaxation's unique least solution)
        back: dict[tuple, list] = {}
        for eid, e in self.edges.items():
            for o in self.chain[eid]:
                back.setdefault((e.dst, o), []).append((e.src, eid))
        queue = deque(g)
        while queue:
            u = queue.popleft()
            for w in back.get(u, ()):
                if w not in g:
                    g[w] = g[u] + 1
                    queue.append(w)
        for nid, n in self.nodes.items():  # after the propagation: the safety-only options take no part in the game
            if (nid, SAFE_OPT) in self.rank and all(bool(w.any()) for w in n.W):
                g[(nid, SAFE_OPT)] = SAFE_G
        self.g = g
        self._build_banks()
        self._dirty = False
        win = [k for k in g if k[1] != SAFE_OPT]
        return {"nodes": len(self.nodes), "edges": len(self.edges), "winning_options": len(win),
                "winning_nodes": len({k[0] for k in win})}  # fmt: skip

    def _build_banks(self) -> None:
        """Every rank map of a winning option (and every port) per axis kind into one ``RankBank`` per kind (rows, not
        copied). A kind whose rows are the previous game's (the same tensors, in the same order) keeps that bank."""
        maps: dict[str, list] = {k: [] for k in self.engines}
        port_rows = self._reuse()["port_rows"]
        self.slot: dict[tuple, tuple[str, int]] = {}
        for (nid, o), R in self.rank.items():
            if (nid, o) not in self.g:
                continue
            n = self.nodes[nid]
            for i, (k, r) in enumerate(zip(n.kinds, R)):
                self.slot[(nid, o, i)] = (k, len(maps[k]))
                maps[k].append((r, n.S[i], n.lo[i]))
        for eid, e in self.edges.items():
            n = self.nodes[e.src]
            for i, (k, P) in enumerate(zip(n.kinds, e.port_src)):
                c = port_rows.get((eid, i))
                if c is None or c[0] is not P:
                    zero = torch.zeros_like(P, dtype=torch.int16)
                    c = (P, torch.where(P, zero, torch.full_like(P, RANK_INF, dtype=torch.int16)))
                    port_rows[(eid, i)] = c
                self.slot[("port", eid, i)] = (k, len(maps[k]))
                maps[k].append((c[1], n.S[i], n.lo[i]))
        prev, prev_bank = getattr(self, "_maps", {}), self.bank if hasattr(self, "bank") else {}
        self.bank, self._maps = {}, maps
        padded = self._reuse()["padded"]
        if len(padded) > 4096:  # bounded: the rows of the last few hundred restrictions
            padded.clear()
        for k, lst in maps.items():
            if not lst:
                continue
            p = prev.get(k)
            if (
                k in prev_bank
                and p is not None
                and len(p) == len(lst)
                and all(a[0] is b[0] and a[1] is b[1] and a[2] == b[2] for a, b in zip(p, lst))
            ):
                self.bank[k] = prev_bank[k]
                continue
            self.bank[k] = RankBank([r for r, _, _ in lst], [s for _, s, _ in lst], [lo_ for _, _, lo_ in lst],
                                    self.engines[k].nv, self.device, padded)  # fmt: skip

    # ------------------------------------------------------------------------------------------ runtime
    def _rows(self, st: dict, node: torch.Tensor) -> list[dict]:
        """Candidate rows per env: ``env``, ``node``, ``option``, ``via`` (switch edge or −1), and the coordinates."""
        rows = []
        N = node.shape[0]
        cur_mode = [self.nodes[int(c)].mode if int(c) in self.nodes else None for c in node.tolist()]
        cur_cls = [self.nodes[int(c)].cls if int(c) in self.nodes else None for c in node.tolist()]
        for nid, n in self.nodes.items():
            opts = [o for o in self.options(nid) if (nid, o) in self.g]
            opts += [SAFE_OPT] if (nid, SAFE_OPT) in self.g else []
            if n.mode == "free":
                envs = [i for i in range(N) if cur_mode[i] == "free" and cur_cls[i] == n.cls]
            else:
                envs = [i for i in range(N) if int(node[i]) == nid]
            if not envs:
                continue
            idx = torch.tensor(envs, device=self.device)
            sub = _take(st, idx)
            p, v = n.chart.coords(sub)
            for o in opts:
                rows.append({"env": idx, "node": nid, "option": o, "via": -1, "p": p, "v": v, "st": sub})
            # switch rows: winning edges into another mode or class, from states inside their source port
            for eid in self.out[nid]:
                e = self.edges[eid]
                d = self.nodes[e.dst]
                if (nid, eid) not in self.g or (d.mode == n.mode == "free" and d.cls == n.cls):
                    continue
                inside = torch.ones(len(envs), dtype=torch.bool, device=self.device)
                for i, k in enumerate(n.kinds):
                    kk, m = self.slot[("port", eid, i)]
                    inside &= self.engines[kk].rank_rows(self.bank[kk], torch.full_like(idx, m), p[:, i], v[:, i]) == 0
                if not bool(inside.any()):
                    continue
                sidx = idx[inside]
                ssub = _take(st, sidx)
                dp, dv = d.chart.coords(ssub)
                for o in self.chain[eid]:
                    if (e.dst, o) in self.g:
                        rows.append({"env": sidx, "node": e.dst, "option": o, "via": eid, "p": dp, "v": dv,
                                     "st": ssub})  # fmt: skip
        return rows

    def _levels(self, rows: list[dict], progress: torch.Tensor) -> None:
        """Per row: ``adm`` list of ``(n_r, L)`` per axis, ``rank`` ``(n_r, D)``, ``g``; batched per axis kind."""
        queries: dict[str, list] = {}
        for r in rows:
            n = self.nodes[r["node"]]
            r["g"] = self.g[(r["node"], r["option"])]
            r["rank"] = torch.zeros(r["env"].shape[0], n.D, dtype=torch.int32, device=self.device)
            r["adm"] = [None] * n.D
            for i, k in enumerate(n.kinds):
                kk, m = self.slot[(r["node"], r["option"], i)]
                queries.setdefault(kk, []).append((r, i, m))
        for kk, qs in queries.items():
            B = self.bank[kk]
            eng = self.engines[kk]
            idx = torch.cat(
                [torch.full((r["env"].shape[0],), m, dtype=torch.long, device=self.device) for r, _, m in qs]
            )
            p = torch.cat([r["p"][:, i] for r, i, _ in qs])
            v = torch.cat([r["v"][:, i] for r, i, _ in qs])
            prog = torch.cat([progress[r["env"]] for r, _, _ in qs])
            rk = eng.rank_rows(B, idx, p, v)
            bound = torch.where(prog & (rk > 0), rk - 1, torch.where(prog, rk, torch.full_like(rk, RANK_INF - 1)))
            adm = eng.levels_rows(B, idx, p, v, bound)
            a = 0
            for r, i, _ in qs:
                b = a + r["env"].shape[0]
                r["adm"][i] = adm[a:b]
                r["rank"][:, i] = rk[a:b]
                a = b

    def _choose(self, rows, N, target_raw, grip_prop, progress, gen=None):
        """Per row the best (or a random, with ``gen``) admissible input; per env the best row."""
        best_cost = torch.full((N,), float("inf"), dtype=torch.float64, device=self.device)
        A = target_raw.shape[1]
        u_out = torch.zeros(N, A, dtype=torch.float64, device=self.device)
        node_out = torch.full((N,), -1, dtype=torch.long, device=self.device)
        opt_out = torch.full((N,), -2, dtype=torch.long, device=self.device)
        via_out = torch.full((N,), -1, dtype=torch.long, device=self.device)
        grip_out = torch.zeros(N, dtype=torch.float64, device=self.device)
        u_node_out: list = [None] * N
        min_g = torch.full((N,), 1 << 30, dtype=torch.long, device=self.device)
        for r in rows:  # least game rank among the rows whose reach set holds the state
            inside = (r["rank"] < RANK_INF).all(-1)
            g = torch.where(inside, torch.full_like(r["env"], r["g"]), torch.full_like(r["env"], 1 << 30))
            min_g.scatter_reduce_(0, r["env"], g, reduce="amin")
        for r in rows:
            n = self.nodes[r["node"]]
            env = r["env"]
            feas = torch.stack([a.any(-1) for a in r["adm"]], -1).all(-1)
            feas &= ~progress[env] | (min_g[env] == r["g"])
            if r["option"] == SAFE_OPT:  # only where no winning row holds the state
                feas &= min_g[env] >= SAFE_G
            if not bool(feas.any()):
                continue
            t = n.chart.inputs(r["st"], target_raw[env]).to(torch.float64)  # (n_r, D)
            u = torch.zeros_like(t)
            for i, k in enumerate(n.kinds):
                eng = self.engines[k]
                lo_b, hi_b = eng.levels - eng.half, eng.levels + eng.half
                adm = r["adm"][i]
                if gen is None:
                    cand = torch.max(torch.min(t[:, i : i + 1], hi_b[None]), lo_b[None])  # (n_r, L)
                    d = torch.where(adm, (cand - t[:, i : i + 1]) ** 2, torch.full_like(cand, float("inf")))
                    j = d.argmin(-1)
                    u[:, i] = cand.gather(1, j[:, None])[:, 0]
                else:  # a uniformly random admissible box, at a uniform point inside it
                    w = adm.to(torch.float64) + 1e-12
                    j = torch.multinomial(w, 1, generator=gen)[:, 0]
                    x = torch.rand(j.shape[0], generator=gen, dtype=torch.float64, device=self.device)
                    u[:, i] = lo_b[j] + x * (hi_b[j] - lo_b[j])
            raw = n.chart.compose(r["st"], u).to(torch.float64)
            cost = ((raw - target_raw[env].to(torch.float64)) ** 2).sum(-1)
            if grip_prop is not None:
                cost = cost + GRIP_COST * (torch.sign(grip_prop[env].to(torch.float64)) != n.grip).to(torch.float64)
            if gen is not None:
                cost = torch.rand(cost.shape, generator=gen, dtype=torch.float64, device=self.device)
            cost = torch.where(feas, cost, torch.full_like(cost, float("inf")))
            better = cost < best_cost[env]
            if not bool(better.any()):
                continue
            e = env[better]
            best_cost[e] = cost[better]
            u_out[e] = raw[better]
            node_out[e] = r["node"]
            opt_out[e] = r["option"]
            via_out[e] = r["via"]
            grip_out[e] = n.grip
            for q, ei in zip(better.nonzero().flatten().tolist(), e.tolist()):
                u_node_out[ei] = u[q]
        return {"u": u_out, "node": node_out, "option": opt_out, "via": via_out, "grip": grip_out,
                "ok": torch.isfinite(best_cost), "cost": best_cost, "u_node": u_node_out}  # fmt: skip

    def project(
        self,
        st: dict,
        node: torch.Tensor,
        u_prop: torch.Tensor,
        u_prev: torch.Tensor | None = None,
        lam: float = 0.0,
        grip_prop: torch.Tensor | None = None,
        progress: torch.Tensor | None = None,
    ) -> dict:
        """The point of ``A(x)`` nearest to ``(u_prop + λ u_prev) / (1 + λ)`` per env (``node``: each env's current
        node; free envs may pass any free node of their class). Returns ``u (N, A)``, ``grip``, the chosen ``node``,
        ``option``, ``via`` (switch edge or −1), ``ok`` (False: no admissible input — a domain exit), ``intervened``
        (the proposal itself is not in ``A(x)``)."""
        if self._dirty:
            self.solve()
        N = node.shape[0]
        progress = torch.zeros(N, dtype=torch.bool, device=self.device) if progress is None else progress.bool()
        target = u_prop if (u_prev is None or lam <= 0) else (u_prop + lam * u_prev) / (1.0 + lam)
        rows = self._rows(st, node)
        self._levels(rows, progress)
        out = self._choose(rows, N, target.to(torch.float64), grip_prop, progress)
        # the proposal itself admissible: the nearest point to it costs nothing (its grip honoured)
        if lam > 0 and u_prev is not None:
            raw = self._choose(rows, N, u_prop.to(torch.float64), grip_prop, progress)
            out["intervened"] = ~(raw["ok"] & (raw["cost"] < 1e-12))
        else:
            out["intervened"] = ~(out["ok"] & (out["cost"] < 1e-12))
        return out

    def win(self, st: dict, node: torch.Tensor) -> torch.Tensor:
        """``(N,)`` the state is in the winning region of its mode (some row with every axis rank finite)."""
        if self._dirty:
            self.solve()
        N = node.shape[0]
        rows = self._rows(st, node)
        self._levels(rows, torch.zeros(N, dtype=torch.bool, device=self.device))
        out = torch.zeros(N, dtype=torch.bool, device=self.device)
        for r in rows:
            if r["option"] != SAFE_OPT:
                out[r["env"]] |= (r["rank"] < RANK_INF).all(-1)
        return out

    def solve_batch(self, kind: str, problems: list, op: str, device=None) -> list:
        """1-D fixpoints of one axis kind, memoised like the single-problem ones (by the exact sets). The misses run on
        the compiled CPU kernels (more than ``SMALL_BATCH`` side by side on the thread pool), else — no compiler or
        ``HERMES_NATIVE=0`` — in one padded PyTorch batch on ``device``. ``op == "inv"``: problems ``(S, X0, init)`` →
        invariant sets (``init``, optional, a known superset of the answer: a warm start, not part of the key);
        ``op == "reach"``: ``(S, K, X0)`` → rank maps. The results are shared with the memo: read-only."""
        if not problems:
            return []
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        eng = self.engines[kind]
        keys = [(op,) + eng._key(p[0], p[1]) if op == "inv" else (op,) + eng._key(p[0], p[1], p[2]) for p in problems]
        miss = [i for i, k in enumerate(keys) if k not in eng._memo]
        if (
            miss and eng._fast() is not None
        ):  # one OpenMP thread each: several run side by side (ctypes releases the GIL)

            def one(i):
                Sp = problems[i][0]
                if op == "inv":
                    x0, init = problems[i][1], problems[i][2]
                    m = x0 if x0 is not None else None
                    if init is not None:
                        m = init if m is None else (m.bool() & init.bool())
                    return eng._invariant(Sp, m, 10_000, nt=1)
                return eng._reach(Sp, problems[i][1], problems[i][2], 100_000, nt=1)

            outs = list(_pool().map(one, miss)) if len(miss) > SMALL_BATCH else [one(i) for i in miss]
            for i, o in zip(miss, outs):
                eng._memo[keys[i]] = o
            miss = []
        if miss:
            N = max(problems[i][0].shape[0] for i in miss)
            nv = eng.nv
            ones = torch.ones(N, nv, dtype=torch.bool, device=dev)

            def pad2(t, n):
                return torch.nn.functional.pad(t.to(dev).bool(), (0, 0, 0, N - n))

            S = torch.stack([torch.nn.functional.pad(problems[i][0].to(dev).bool(), (0, N - problems[i][0].shape[0]))
                             for i in miss])  # fmt: skip
            if op == "inv":
                X0 = []
                for i in miss:
                    Sp, x0, init = problems[i]
                    m = pad2(x0, Sp.shape[0]) if x0 is not None else ones
                    X0.append(m & pad2(init, Sp.shape[0]) if init is not None else m)
                out = eng.invariant_b(S, torch.stack(X0))
            else:
                K = torch.stack([pad2(problems[i][1], problems[i][0].shape[0]) for i in miss])
                X0 = torch.stack([pad2(problems[i][2], problems[i][0].shape[0]) if problems[i][2] is not None else ones
                                  for i in miss])  # fmt: skip
                out = eng.reach_b(S, K, X0)
            for j, i in enumerate(miss):
                eng._memo[keys[i]] = out[j, : problems[i][0].shape[0]].to(eng.device)
        # the memo's own tensors (read-only: nothing writes into a game's maps), so a repeated restriction hands out the
        # same tensors and the identity-keyed caches (``_reuse``) hold
        return [eng._memo[k].to(self.device) for k in keys]

    def restricted(self, S_new: dict[int, list[torch.Tensor]], device=None) -> Generator:
        """The game with node ``nid``'s per-axis safe sets replaced by ``S_new[nid]`` — subsets of its own (an external
        obstacle, D13 note §4.5). Only what changed is recomputed: on every changed axis of a changed node its
        invariant set (warm-started from the static one: exact, the subset's lies inside it), its options' rank maps and
        its ports' kernel tests (exact 1-D fixpoints on the subsets, ``solve_batch``); unchanged axes keep the static
        maps. An edge whose source port is no longer a kernel in its source's set, or whose destination port leaves its
        destination's invariant set, is dropped; a node whose invariant set is empty on some axis is dropped. The
        result is a sub-game of a certified game, re-solved; ``self`` is not modified."""
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        g = self.snapshot()

        def drop_edge(eid: int) -> None:
            e = g.edges.pop(eid)
            g.out[e.src] = [x for x in g.out[e.src] if x != eid]
            g.rank.pop((e.src, eid), None)

        def drop_node(nid: int) -> None:
            for eid in [e for e, ed in g.edges.items() if nid in (ed.src, ed.dst)]:
                drop_edge(eid)
            g.nodes.pop(nid)
            g.out.pop(nid, None)
            g.rank.pop((nid, T_OPT), None)
            g.rank.pop((nid, SAFE_OPT), None)

        def batch(kind: str, jobs: list, op: str) -> list:
            if op == "inv":  # ``(S', X0, init)``: init a known superset of the answer (a warm start, exact)
                return self.solve_batch(kind, [(j[0], j[1], j[2] if len(j) > 2 else None) for j in jobs], "inv", dev)
            return self.solve_batch(kind, list(jobs), "reach", dev)

        # 1. the changed nodes and axes; their invariant sets (one batch per kind)
        new: dict[int, Node] = {}
        axes: dict[int, list[int]] = {}
        for nid, S in S_new.items():
            if nid not in g.nodes:
                continue
            n = copy.copy(g.nodes[nid])
            S_c = [s.to(self.device).bool() & s0 for s, s0 in zip(S, n.S)]
            n.S = [s0 if torch.equal(s, s0) else s for s, s0 in zip(S_c, n.S)]  # unchanged axes keep their tensor
            ch = [i for i, (s, s0) in enumerate(zip(n.S, g.nodes[nid].S)) if s is not s0]
            if ch:
                new[nid], axes[nid] = n, ch
        jobs: dict[str, list] = {}
        for nid, n in new.items():
            X0 = n.X0 or [None] * n.D
            n.W = list(n.W)
            for i in axes[nid]:  # warm start from the static invariant set: S' ⊆ S, so νX over S' lies inside it
                jobs.setdefault(n.kinds[i], []).append((nid, i, (n.S[i], X0[i], self.nodes[nid].W[i])))
        for k, js in jobs.items():
            for (nid, i, _), w in zip(js, batch(k, [j[2] for j in js], "inv")):
                new[nid].W[i] = w
        for nid in [nid for nid, n in new.items() if not all(bool(w.any()) for w in n.W)]:
            drop_node(nid)
            new.pop(nid)
        # 2. ports: still kernels inside the restricted sets (a batched invariance test per changed axis)
        jobs = {}
        for nid, n in new.items():
            g.nodes[nid] = n
            for eid in g.out[nid]:
                for i in axes[nid]:
                    jobs.setdefault(n.kinds[i], []).append((eid, i, (n.S[i], g.edges[eid].port_src[i])))
        bad = set()
        for k, js in jobs.items():
            for (eid, i, (_, P)), K in zip(js, batch(k, [j[2] for j in js], "inv")):
                src = g.nodes[g.edges[eid].src]
                if bool((P & ~src.W[i]).any()) or not torch.equal(K, P.bool()):
                    bad.add(eid)
        for eid in bad:
            drop_edge(eid)
        for eid in [e for e, ed in g.edges.items() if ed.dst in new]:
            d = g.nodes[g.edges[eid].dst]
            if any(bool((P & ~w).any()) for P, w in zip(g.edges[eid].port_dst, d.W)):
                drop_edge(eid)
        # 3. rank maps of the options on the changed axes (targets and the edges that remain), one batch per kind
        jobs = {}
        for nid, n in new.items():
            X0 = n.X0 or [None] * n.D
            g.rank.pop((nid, T_OPT), None)
            n.T = None
            if n.target is not None:
                T = list(self.nodes[nid].T) if self.nodes[nid].T is not None else [None] * n.D
                for i in range(n.D):  # the target kernel: unchanged axes keep theirs
                    if i in axes[nid] or T[i] is None:
                        t = n.target[i] if X0[i] is None else n.target[i] & X0[i].to(n.target[i])
                        T[i] = n.W[i] & self.engines[n.kinds[i]].invariant(n.S[i], t)
                if all(bool(t.any()) for t in T):
                    n.T = T
                    base = self.rank.get((nid, T_OPT), [None] * n.D)
                    g.rank[(nid, T_OPT)] = list(base)
                    for i in range(n.D):
                        if i in axes[nid] or base[i] is None:
                            jobs.setdefault(n.kinds[i], []).append(((nid, T_OPT), i, (n.S[i], T[i], X0[i])))
            base = self.rank.get((nid, SAFE_OPT))
            g.rank[(nid, SAFE_OPT)] = [
                base[i] if base is not None and i not in axes[nid] else
                torch.where(w, torch.zeros_like(w, dtype=torch.int16), torch.full_like(w, RANK_INF, dtype=torch.int16))
                for i, w in enumerate(n.W)
            ]  # fmt: skip
            for eid in g.out[nid]:
                g.rank[(nid, eid)] = list(self.rank[(nid, eid)])
                for i in axes[nid]:
                    jobs.setdefault(n.kinds[i], []).append(((nid, eid), i, (n.S[i], g.edges[eid].port_src[i], X0[i])))
        for k, js in jobs.items():
            for (key, i, _), r in zip(js, batch(k, [j[2] for j in js], "reach")):
                g.rank[key][i] = r
        self._restore_overlaps(g, set(new))
        g._dirty = True
        g.solve()
        return g

    def restricted_safe(self, S_new: dict[int, list[torch.Tensor]], device=None) -> Generator:
        """The per-tick restriction for external obstacles (D13 note §4.5): **safety exact, ranks masked**. On every
        changed axis the invariant set is recomputed warm-started from the static one (``νX`` over the cut set from
        ``W ∩ S'`` — exact, since the new set is a subset of the old; only cells near the cut change); every rank map,
        target and source port of a changed node is masked by its new invariant sets, so every admissible input keeps
        the state in them; an edge whose destination port leaves its destination's new invariant set is dropped. The
        masked maps are not rank maps of the cut sets — progress can stall at the cut — so the result has
        ``ranks_exact = False`` and must not be used to claim completability; ``restricted`` (exact) can replace it
        asynchronously. ``self`` is not modified."""
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        g = self.snapshot()
        g.ranks_exact = False
        jobs: dict[str, list] = {}
        new: dict[int, Node] = {}
        axes: dict[int, list[int]] = {}
        for nid, S in S_new.items():
            if nid not in g.nodes:
                continue
            n = copy.copy(g.nodes[nid])
            S_c = [s.to(self.device).bool() & s0 for s, s0 in zip(S, n.S)]
            n.S = [s0 if torch.equal(s, s0) else s for s, s0 in zip(S_c, n.S)]  # unchanged axes keep their tensor
            ch = [i for i, (s, s0) in enumerate(zip(n.S, g.nodes[nid].S)) if s is not s0]
            if not ch:
                continue
            n.W = list(n.W)
            new[nid], axes[nid] = n, ch
            X0n = n.X0 or [None] * n.D
            for i in ch:
                jobs.setdefault(n.kinds[i], []).append((nid, i, (n.S[i], X0n[i], n.W[i])))
        for k, js in jobs.items():  # warm start: the static invariant set is the initial iterate (memoised by S', X0)
            for (nid, i, _), w in zip(js, self.solve_batch(k, [j[2] for j in js], "inv", dev)):
                new[nid].W[i] = w
        inf = RANK_INF

        def mask(r, w):
            return torch.where(w, r, torch.full_like(r, inf))

        for nid, n in new.items():
            if not all(bool(w.any()) for w in n.W):
                for eid in [e for e, ed in g.edges.items() if nid in (ed.src, ed.dst)]:
                    e = g.edges.pop(eid)
                    g.out[e.src] = [x for x in g.out[e.src] if x != eid]
                    g.rank.pop((e.src, eid), None)
                g.nodes.pop(nid)
                g.out.pop(nid, None)
                for o in (T_OPT, SAFE_OPT):
                    g.rank.pop((nid, o), None)
                continue
            g.nodes[nid] = n
            ax = axes[nid]  # unchanged axes keep their tensors (the caches downstream match by identity)
            if n.T is not None:
                n.T = [t & w if i in ax else t for i, (t, w) in enumerate(zip(n.T, n.W))]
            keys = [kk for kk in g.rank if kk[0] == nid]
            masked = {kk: list(g.rank[kk]) for kk in keys}
            for i in ax:  # all the node's options on one axis at once (each slice a contiguous map)
                M = mask(torch.stack([g.rank[kk][i] for kk in keys]), n.W[i][None]) if keys else None
                for j, kk in enumerate(keys):
                    masked[kk][i] = M[j]
            g.rank.update(masked)
            base = self.rank.get((nid, SAFE_OPT))
            g.rank[(nid, SAFE_OPT)] = [
                base[i] if base is not None and i not in ax else mask(torch.zeros_like(w, dtype=torch.int16), w)
                for i, w in enumerate(n.W)
            ]
            for eid in g.out[nid]:
                e = copy.copy(g.edges[eid])
                e.port_src = [P & w if i in ax else P for i, (P, w) in enumerate(zip(e.port_src, n.W))]
                g.edges[eid] = e
        for eid in list(g.edges):
            e = g.edges[eid]
            src_empty = not all(bool(P.any()) for P in e.port_src)
            dst_out = e.dst in new and any(bool((P & ~w).any()) for P, w in zip(e.port_dst, g.nodes[e.dst].W))
            if src_empty or dst_out:
                g.edges.pop(eid)
                g.out[e.src] = [x for x in g.out[e.src] if x != eid]
                g.rank.pop((e.src, eid), None)
        self._restore_overlaps(g, set(new), exact=False)
        g._dirty = True
        g.solve()
        return g

    def snapshot(self) -> Generator:
        """A copy of the game as it is now (the graph's containers copied, nodes and engines shared): the runtime keeps
        projecting on it while pieces are added to this one (D13 note §4.4); node ids are shared, so a hand-over keeps
        every env's node."""
        if self._dirty:
            self.solve()
        self._reuse()
        g = Generator.__new__(Generator)
        g.__dict__.update(self.__dict__)
        g.nodes, g.edges, g.rank = dict(self.nodes), dict(self.edges), dict(self.rank)
        g.chain, g.g = dict(self.chain), dict(self.g)
        g.out = {k: list(v) for k, v in self.out.items()}
        g.slot, g.bank = dict(self.slot), dict(self.bank)
        return g

    def candidates(self, st: dict, node: torch.Tensor, m: int, H: int, seed: int = 0) -> dict:
        """``m`` rollouts of ``H`` decisions per env through the nominal model (no disturbance): each step a uniformly
        random **progress** input (least game rank, every axis rank decreasing), switching modes at ports. Returns
        ``u (N, m, H, A)``, ``grip (N, m, H)``, ``node (N, m, H)`` and ``ok (N, m, H)`` (False once a rollout left the
        abstraction — cannot happen without disturbance; counted)."""
        if self._dirty:
            self.solve()
        gen = torch.Generator(device=self.device).manual_seed(seed)
        N = node.shape[0]
        rep = torch.arange(N, device=self.device).repeat_interleave(m)
        s = _take(st, rep)
        cur = node[rep].clone()
        prog = torch.ones(N * m, dtype=torch.bool, device=self.device)
        U, G, NODE, OK = [], [], [], []
        n0 = self.nodes[int(cur[0])]
        A = n0.chart.compose(_take(s, cur[:1] * 0), torch.zeros(1, n0.D, dtype=torch.float64, device=self.device))
        zero = torch.zeros(N * m, A.shape[1], dtype=torch.float64, device=self.device)  # no proposal: random inputs
        for _ in range(H):
            rows = self._rows(s, cur)
            self._levels(rows, prog)
            out = self._choose(rows, N * m, zero, None, prog, gen=gen)
            U.append(out["u"])
            G.append(out["grip"])
            NODE.append(out["node"])
            OK.append(out["ok"])
            # nominal step in the chosen node's coordinates, back to the measured-state format
            nxt = {k: v.clone() for k, v in s.items()}
            for nid in out["node"].unique().tolist():
                if nid < 0:
                    continue
                sel = (out["node"] == nid).nonzero().flatten()
                n = self.nodes[nid]
                sub = _take(s, sel)
                p, v = n.chart.coords(sub)
                u = torch.stack([out["u_node"][i] for i in sel.tolist()])
                dt = torch.tensor([self.engines[k].kind.dt for k in n.kinds], dtype=torch.float64, device=self.device)
                p2, v2 = p + v * dt + 0.5 * u * dt * dt, v + u * dt
                raw = n.chart.to_raw(p2, v2, sub)
                for k in nxt:
                    nxt[k][sel] = raw[k].to(nxt[k].dtype)
                cur[sel] = nid
            s = nxt
        return {"u": torch.stack(U, 1).reshape(N, m, H, -1), "grip": torch.stack(G, 1).reshape(N, m, H),
                "node": torch.stack(NODE, 1).reshape(N, m, H), "ok": torch.stack(OK, 1).reshape(N, m, H)}  # fmt: skip

    # ------------------------------------------------------------------------------------------ certificate
    def certify(self, tables: bool = True) -> dict:
        """Every winning option's rank maps pass ``AxisEngine.certify``; every edge's contract holds; every chained
        port lies in the reach set it chains into; with ``tables``, every kind's transition tables contain the exact
        continuous successor and swept sets (``hermes.formal.check_tables``, rational arithmetic); every node's chart is
        exact (``bad_chart``). Tubes are declared worst-case bounds by definition (R-D7), so a passing certificate is a
        formal guarantee. Returns counts; passes iff every ``bad_*`` is 0."""
        from . import formal  # noqa: PLC0415

        if self._dirty:
            self.solve()
        bad_rank, cells = 0, 0
        for (nid, o), R in self.rank.items():
            if (nid, o) not in self.g:
                continue
            n = self.nodes[nid]
            for i, (k, S_i, r) in enumerate(zip(n.kinds, n.S, R)):
                c = self.engines[k].certify(S_i, r)
                bad_rank += c["bad"]
                cells += c["cells"]
                if n.X0 is not None:  # the state constraint holds on the whole reach set
                    bad_rank += int(((r < RANK_INF) & ~n.X0[i].to(r.device).bool()).sum())
        bad_port = 0
        for eid, e in self.edges.items():
            s, d = self.nodes[e.src], self.nodes[e.dst]
            for k, S_i, W_i, P in zip(s.kinds, s.S, s.W, e.port_src):
                bad_port += int(bool((P & ~W_i).any())) + int(not torch.equal(self.engines[k].invariant(S_i, P), P))
            for W_j, P in zip(d.W, e.port_dst):
                bad_port += int(bool((P & ~W_j).any()))
            for o in self.chain.get(eid, []):
                for P, r in zip(e.port_dst, self.rank[(e.dst, o)]):
                    bad_port += int(bool((P & (r >= RANK_INF)).any()))
        out = {"cells": cells, "bad_rank": bad_rank, "bad_port": bad_port}
        used = {k for n in self.nodes.values() for k in n.kinds}
        if tables:
            t = {k: formal.check_tables(self.engines[k].kind) for k in sorted(used)}
            out["bad_tables"] = sum(r["bad_p"] + r["bad_v"] + r["bad_s"] + r["bad_on_grid"] for r in t.values())
        out["bad_chart"] = formal.charts_exact(n.chart for n in self.nodes.values())[1]
        return out


def _take(st: dict, idx: torch.Tensor) -> dict:
    return {k: v[idx] for k, v in st.items()}
