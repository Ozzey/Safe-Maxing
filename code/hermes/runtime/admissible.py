"""The synthesis's admissible set ``A(x)`` on the GPU (D17, design note §2): the frozen generator's tables, read once,
and its runtime test vectorised over every env and every row at once — no CPU round trip, no Python loop over rows.

``Game`` copies what ``Generator.project`` reads — the rank banks per axis kind, the rows (node options and switches
with their game rank, gripper, bank slots), the switches' source ports, the nodes' charts — onto the device.
``Game.admissible`` returns ``A(x)`` for all envs as dense ``(N, R)`` tables: which rows apply, which are feasible,
per row and axis the admissible input boxes (``(N, R, DA, L)``) and the cell's rank. The tests are the generator's own
(``AxisEngine.rank_bank`` / ``levels_bank``, PyTorch: the same operations on the device), so the decisions equal
``Generator._rows`` / ``_levels`` / ``_choose`` (``rl/tests/test_admissible.py``). Two runtime rules of the kitchen's
shield (``kitchen.synthesis.runtime.Shield``) are part of ``A(x)`` here, preemptively: a row that changes the gripper
is feasible only with the hand at rest (``grip_ok``), and during a grip's dwell the caller admits the brake only.

``Game.nearest`` is ``Generator.project``'s choice (the admissible point nearest a proposal; the nearest-row
baseline and the brake during a dwell); ``Game.squash`` maps ``z ∈ [-1, 1]^DA`` onto a row's admissible boxes per axis
(measure-preserving: the boxes tile the input range, so their union is a set of intervals walked by cumulative width).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..axis import RANK_INF, AxisEngine
from ..generator import GRIP_COST, SAFE_G, SAFE_OPT, Generator

BIG = 1 << 30


def _batch(st: dict) -> int:
    """The number of envs of a measured state (any chart's state dict: the first tensor's leading dimension)."""
    for t in st.values():
        if isinstance(t, torch.Tensor):
            return t.shape[0]
    raise ValueError("the state holds no tensor")


@dataclass
class Admissible:
    """``A(x)`` for ``N`` envs over the game's ``R`` rows."""

    applies: torch.Tensor
    """``(N, R)`` bool: the row is one of the env's rows (``Generator._rows``)."""
    feasible: torch.Tensor
    """``(N, R)`` bool: every axis has an admissible box (and the progress / safety-only / grip rules)."""
    adm: torch.Tensor
    """``(N, R, DA, L)`` bool admissible input boxes (axes ≥ the row's ``D``: none)."""
    rank: torch.Tensor
    """``(N, R, DA)`` int32 the cell's rank per axis (``RANK_INF`` off the reach set; 0 beyond ``D``)."""
    p: torch.Tensor
    v: torch.Tensor
    """``(N, R, DA)`` the state in the row's node coordinates."""
    holds: torch.Tensor
    """``(N, R)`` bool: the row's reach set holds the state (every axis ranked)."""
    min_g: torch.Tensor
    """``(N,)`` the least game rank among the rows that hold the state (``BIG``: none)."""


class Game:
    def __init__(self, gen: Generator, device):
        if gen._dirty:
            gen.solve()
        self.gen, self.device = gen, torch.device(device)
        dev = self.device
        # axis kinds: device engines (the reference tests run there), banks stacked once (padding: unsafe, RANK_INF)
        self.kind_names = sorted(gen.bank)
        self.kidx = {k: i for i, k in enumerate(self.kind_names)}
        self.eng = [AxisEngine(gen.engines[k].kind, dev) for k in self.kind_names]
        self.banks = [tuple(t.to(dev) for t in gen.bank[k].stacked()) for k in self.kind_names]
        # the fused Warp test (``rl.levels_warp``) on CUDA unless HERMES_NATIVE=0 (then the PyTorch reference)
        from hermes import native  # noqa: PLC0415

        from . import levels_warp  # noqa: PLC0415

        self.warp = dev.type == "cuda" and native.enabled() and levels_warp.available
        self.banks_k = [(R_.to(torch.int16).contiguous(), S_.to(torch.uint8).contiguous(), lo_.contiguous())
                        for R_, S_, lo_ in self.banks]  # fmt: skip
        self.L = max(e.L for e in self.eng)
        self.box_lo = torch.zeros(len(self.eng), self.L, dtype=torch.float64, device=dev)
        self.box_hi = torch.zeros_like(self.box_lo)
        self.box_ok = torch.zeros(len(self.eng), self.L, dtype=torch.bool, device=dev)
        for j, e in enumerate(self.eng):
            self.box_lo[j, : e.L], self.box_hi[j, : e.L] = e.levels - e.half, e.levels + e.half
            self.box_ok[j, : e.L] = True
        self.a_max = torch.tensor([e.kind.a_max for e in self.eng], dtype=torch.float64, device=dev)
        # nodes
        self.node_ids = list(gen.nodes)
        self.nidx = {nid: i for i, nid in enumerate(self.node_ids)}
        nodes = [gen.nodes[n] for n in self.node_ids]
        self.modes = sorted({n.mode for n in nodes}, key=lambda m: (m != "free", m))
        classes = sorted({n.cls for n in nodes})
        self.node_mode = torch.tensor([self.modes.index(n.mode) for n in nodes], device=dev)
        self.node_cls = torch.tensor([classes.index(n.cls) for n in nodes], device=dev)
        self.node_free = torch.tensor([n.mode == "free" for n in nodes], device=dev)
        self.node_grip = torch.tensor([n.grip for n in nodes], dtype=torch.float64, device=dev)
        self.node_D = torch.tensor([n.D for n in nodes], device=dev)
        self.DA = max([n.D for n in nodes] + [1])
        """Axes per query (the largest node dimension; the kitchen's free boxes have 6)."""
        self.charts = [n.chart for n in nodes]
        # rows, in the generator's iteration order (ties in ``nearest`` resolve as ``_choose``'s)
        rows = []
        for nid, n in gen.nodes.items():
            opts = [o for o in gen.options(nid) if (nid, o) in gen.g] + ([SAFE_OPT] if (nid, SAFE_OPT) in gen.g else [])
            rows += [(nid, nid, o, -1) for o in opts]
            for eid in gen.out[nid]:
                e, d = gen.edges[eid], gen.nodes[gen.edges[eid].dst]
                if (nid, eid) not in gen.g or (d.mode == n.mode == "free" and d.cls == n.cls):
                    continue
                rows += [(nid, e.dst, o, eid) for o in gen.chain[eid] if (e.dst, o) in gen.g]
        self.rows = rows
        R = len(rows)
        self.R = R
        t = lambda xs, dt=torch.long: torch.tensor(xs, dtype=dt, device=dev)  # noqa: E731
        self.row_src = t([self.nidx[s] for s, _, _, _ in rows])
        self.row_node = t([self.nidx[d] for _, d, _, _ in rows])
        self.row_opt = t([o for _, _, o, _ in rows])
        self.row_via = t([v for _, _, _, v in rows])
        self.row_switch = self.row_via >= 0
        self.row_g = t([gen.g[(d, o)] for _, d, o, _ in rows])
        self.row_safe = self.row_opt == SAFE_OPT
        self.row_grip = self.node_grip[self.row_node]
        self.row_mode = self.node_mode[self.row_node]
        self.row_D = self.node_D[self.row_node]
        self.row_kind = torch.full((R, self.DA), -1, dtype=torch.long, device=dev)
        self.row_slot = torch.zeros((R, self.DA), dtype=torch.long, device=dev)
        self.port_kind = torch.full((R, self.DA), -1, dtype=torch.long, device=dev)
        self.port_slot = torch.zeros((R, self.DA), dtype=torch.long, device=dev)
        for r, (src, d, o, via) in enumerate(rows):
            for i in range(gen.nodes[d].D):
                k, m = gen.slot[(d, o, i)]
                self.row_kind[r, i], self.row_slot[r, i] = self.kidx[k], m
            if via >= 0:
                for i in range(gen.nodes[src].D):
                    k, m = gen.slot[("port", via, i)]
                    self.port_kind[r, i], self.port_slot[r, i] = self.kidx[k], m
        # the most rows one env can apply to (static): a free env the rows leaving its class, a path env its node's
        free_src = self.node_free[self.row_src]
        per_cls = [int((free_src & (self.node_cls[self.row_src] == c)).sum()) for c in self.node_cls.unique().tolist()]
        per_path = [int((self.row_src == j).sum()) for j in (~self.node_free).nonzero().flatten().tolist()]
        self.max_applies = max(per_cls + per_path + [1])
        # the axes each kind occurs on (static: the game's structure): dense lookups need no masks, no host syncs
        self.kind_axes = [sorted({i for i in range(self.DA) if bool((self.row_kind[:, i] == j).any())})
                          for j in range(len(self.eng))]  # fmt: skip
        if self.warp and not self._warp_agrees():
            import warnings  # noqa: PLC0415

            warnings.warn("rl.admissible: the Warp kernels disagree with the PyTorch reference — using the reference",
                          stacklevel=2)  # fmt: skip
            self.warp = False

    def _warp_agrees(self) -> bool:
        """The fused kernels against the reference on every row's grid (centre cell, a spread of speeds and bounds): a
        kernel that failed to build or misbehaves is never used (the tests check the equality broadly)."""
        g = torch.Generator(device=self.device).manual_seed(0)
        R, K = self.R, 16
        rows = torch.arange(R, device=self.device)[:, None].expand(R, K)
        kind, slot = self.row_kind[rows], self.row_slot[rows]
        p = torch.zeros(R, K, self.DA, dtype=torch.float64, device=self.device)
        v = torch.zeros_like(p)
        for j, e in enumerate(self.eng):
            m = kind == j
            if not bool(m.any()):
                continue
            n = self.banks[j][0].shape[1]
            lo = self.banks[j][2][slot.clamp(0, self.banks[j][0].shape[0] - 1)]
            u = torch.rand(R, K, self.DA, generator=g, device=self.device, dtype=torch.float64)
            p = torch.where(m, lo + u * n * e.kind.eta, p)
            v = torch.where(m, (2 * u - 1) * 0.3 * e.kind.v_max, v)
        bound = torch.randint(0, 40, (R, K, self.DA), generator=g, device=self.device, dtype=torch.int32)
        fast = (self._lookup_dense(kind, slot, p, v), self._lookup_dense(kind, slot, p, v, bound))
        self.warp = False
        ref = (self._lookup_dense(kind, slot, p, v), self._lookup_dense(kind, slot, p, v, bound))
        self.warp = True
        return all(torch.equal(a, b) for a, b in zip(fast, ref))

    def node_index(self, node: torch.Tensor) -> torch.Tensor:
        """``(N,)`` generator node ids → indices into the game's node tables (−1: unknown), on the device, no host
        synchronisation."""
        if not hasattr(self, "_nlut"):
            lut = torch.full((max(self.node_ids) + 2,), -1, dtype=torch.long, device=self.device)
            lut[torch.tensor(self.node_ids, device=self.device)] = torch.arange(len(self.node_ids), device=self.device)
            self._nlut = lut
            self.node_ids_t = torch.tensor(self.node_ids, device=self.device)
        idx = node.to(self.device).long().clamp(min=-1, max=self._nlut.shape[0] - 2)
        return torch.where(idx >= 0, self._nlut[idx.clamp(min=0)], torch.full_like(idx, -1))

    # ------------------------------------------------------------------------------------------ coordinates
    def coords(self, st: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """``(n_nodes, N, DA)`` positions and rates of every env's state in every node's chart (zero beyond ``D``)."""
        N = _batch(st)
        P = torch.zeros(len(self.charts), N, self.DA, dtype=torch.float64, device=self.device)
        V = torch.zeros_like(P)
        done: dict[int, tuple] = {}
        for j, ch in enumerate(self.charts):  # free nodes of one class share their chart
            key = id(ch)
            if key not in done:
                done[key] = ch.coords(st)
            p, v = done[key]
            P[j, :, : p.shape[1]], V[j, :, : v.shape[1]] = p, v
        return P, V

    # ------------------------------------------------------------------------------------------ A(x)
    def _lookup(self, kind: torch.Tensor, slot: torch.Tensor, p: torch.Tensor, v: torch.Tensor, bound=None):
        """Per query the bank's rank (``bound`` None) or admissible boxes ``(Q, L)``; queries grouped per kind."""
        Q = kind.shape[0]
        out = (torch.full((Q,), RANK_INF, dtype=torch.int32, device=self.device) if bound is None else
               torch.zeros(Q, self.L, dtype=torch.bool, device=self.device))  # fmt: skip
        for j in kind.unique().tolist():
            m = kind == j
            R_, S_, lo_ = self.banks[j]
            e = self.eng[j]
            if bound is None:
                out[m] = e.rank_bank(R_, lo_, slot[m], p[m], v[m])
            elif self.warp:
                from . import levels_warp  # noqa: PLC0415

                Rk, Sk, lok = self.banks_k[j]
                out[m, : e.L] = levels_warp.levels_bank(e, Rk, Sk, lok, slot[m], p[m], v[m], bound[m])
            else:
                out[m, : e.L] = e.levels_bank(R_, S_, lo_, slot[m], p[m], v[m], bound[m])
        return out

    def _lookup_dense(self, kind: torch.Tensor, slot: torch.Tensor, p: torch.Tensor, v: torch.Tensor, bound=None):
        """``_lookup`` on ``(…, 6)`` per-axis queries (``kind`` −1: none) without masks: each kind runs on the axes it
        occurs on, every query of those axes (slots clamped), and its results are kept where the kind matches."""
        dev = self.device
        shape = kind.shape
        if self.warp:  # fused kernels: per kind one launch over its axes, early exit on other kinds, in place
            from . import levels_warp  # noqa: PLC0415

            kf, sf = kind.reshape(-1).long().contiguous(), slot.reshape(-1).long().contiguous()
            pf, vf = p.reshape(-1).double().contiguous(), v.reshape(-1).double().contiguous()
            if bound is None:
                out = torch.full((kf.shape[0],), RANK_INF, dtype=torch.int32, device=dev)
                bf = None
            else:
                out = torch.zeros(kf.shape[0], self.L, dtype=torch.uint8, device=dev)
                bf = bound.reshape(-1).int().contiguous()
            for j, axes in enumerate(self.kind_axes):
                if axes:
                    levels_warp.dense(self.eng[j], self.banks_k[j], j, axes, kf, sf, pf, vf, bf, out, DA=self.DA)
            return out.view(shape) if bound is None else out.view(*shape, self.L).bool()
        out = (torch.full(shape, RANK_INF, dtype=torch.int32, device=dev) if bound is None else
               torch.zeros(*shape, self.L, dtype=torch.bool, device=dev))  # fmt: skip
        for j, axes in enumerate(self.kind_axes):
            if not axes:
                continue
            R_, S_, lo_ = self.banks[j]
            e = self.eng[j]
            ax = torch.tensor(axes, device=dev)
            kj = kind.index_select(-1, ax)
            sj = slot.index_select(-1, ax).clamp(0, R_.shape[0] - 1).reshape(-1)
            pj, vj = p.index_select(-1, ax).reshape(-1), v.index_select(-1, ax).reshape(-1)
            if bound is None:
                r = e.rank_bank(R_, lo_, sj, pj, vj).view(kj.shape)
                out.index_copy_(-1, ax, torch.where(kj == j, r, out.index_select(-1, ax)))
            else:
                bj = bound.index_select(-1, ax).reshape(-1)
                if self.warp:
                    from . import levels_warp  # noqa: PLC0415

                    Rk, Sk, lok = self.banks_k[j]
                    a = levels_warp.levels_bank(e, Rk, Sk, lok, sj, pj, vj, bj)
                else:
                    a = e.levels_bank(R_, S_, lo_, sj, pj, vj, bj)
                a = a.view(*kj.shape, e.L)
                cur = out.index_select(-2, ax)
                cur[..., : e.L] = torch.where((kj == j)[..., None], a, cur[..., : e.L])
                out.index_copy_(-2, ax, cur)
        return out

    def admissible_pair(self, st: dict, node: torch.Tensor, progress: torch.Tensor | None,
                        grip_ok: torch.Tensor | None) -> tuple[Admissible, Admissible]:  # fmt: skip
        """``(A(x), A_prog(x))`` in one pass: ``admissible(st, node, progress, grip_ok)`` and ``admissible(st, node,
        all-progress, grip_ok)`` share the coordinates, the switch-row ports, the ranks; the two box tests run as one
        stacked lookup (equal to two ``admissible`` calls)."""
        N = node.shape[0]
        ones = torch.ones(N, dtype=torch.bool, device=self.device)
        return self.admissible(st, node, progress, grip_ok, _also_prog=ones)

    def admissible(self, st: dict, node: torch.Tensor, progress: torch.Tensor | None = None,
                   grip_ok: torch.Tensor | None = None, _also_prog: torch.Tensor | None = None):  # fmt: skip
        """``A(x)`` at the states ``st`` (the shield's view: measured in free nodes, the snapped persistent reference on
        paths), the envs' current nodes ``node (N,)`` (generator ids), ``progress (N,)`` (rank-decreasing inputs only)
        and ``grip_ok (N,)`` (the hand at rest: gripper-changing rows allowed; None: all)."""
        dev, N, R = self.device, node.shape[0], self.R
        progress = torch.zeros(N, dtype=torch.bool, device=dev) if progress is None else progress.to(dev).bool()
        ni = self.node_index(node)
        known = ni >= 0
        ni_c = ni.clamp(min=0)
        env_free, env_cls = self.node_free[ni_c] & known, self.node_cls[ni_c]
        P, V = self.coords(st)

        def applies(nodes: torch.Tensor) -> torch.Tensor:  # (N, R): the env applies to the rows of ``nodes (R,)``
            free_r = self.node_free[nodes][None]
            same_cls = env_free[:, None] & (env_cls[:, None] == self.node_cls[nodes][None])
            on_path = known[:, None] & (ni[:, None] == nodes[None])
            return torch.where(free_r, same_cls, on_path)

        appl = applies(self.row_src)
        # switch rows: inside the source port on every source axis (the port's rank-0 set)
        if not hasattr(self, "_sw"):  # static: the switch rows and their ports
            self._sw = self.row_switch.nonzero().flatten()
        sw = self._sw
        if sw.numel():  # dense: every (env, switch row, axis), the unused ones masked by kind −1 (no host sync)
            k = self.port_kind[sw][None].expand(N, -1, self.DA)
            use = (k >= 0) & appl[:, sw, None]
            src = self.row_src[sw]  # (S,)
            Ps, Vs = P[src].permute(1, 0, 2), V[src].permute(1, 0, 2)  # (N, S, 6)
            kq = torch.where(use, k, torch.full_like(k, -1))
            rk = self._lookup_dense(kq, self.port_slot[sw][None].expand(N, -1, self.DA), Ps, Vs)
            appl[:, sw] &= ((rk == 0) | ~use).all(-1)
        # coordinates of each row's node, the cell's rank and the admissible boxes per axis
        p = P[self.row_node].permute(1, 0, 2)  # (N, R, self.DA)
        v = V[self.row_node].permute(1, 0, 2)
        kind = torch.where(
            appl[..., None], self.row_kind[None].expand(N, R, self.DA), torch.full((N, R, self.DA), -1, device=dev)
        )
        slot = self.row_slot[None].expand(N, R, self.DA)
        rank = self._lookup_dense(kind, slot, p, v)

        def bounds(progress):
            prog = progress[:, None, None].expand(N, R, self.DA)
            free = torch.full_like(rank, RANK_INF - 1)
            return torch.where(prog & (rank > 0), rank - 1, torch.where(prog, rank, free))

        if _also_prog is None:
            adm = self._lookup_dense(kind, slot, p, v, bounds(progress))
            adms = [(progress, adm)]
        else:  # one stacked box test for A(x) and A_prog(x)
            two = lambda t: torch.stack((t, t))  # noqa: E731
            both = self._lookup_dense(two(kind), two(slot), two(p), two(v),
                                      torch.stack((bounds(progress), bounds(_also_prog))))  # fmt: skip
            adms = [(progress, both[0]), (_also_prog, both[1])]
        rank = torch.where(kind >= 0, rank, torch.zeros_like(rank))
        axis_on = torch.arange(self.DA, device=dev)[None, :] < self.row_D[:, None]  # (R, self.DA)
        holds = appl & ((rank < RANK_INF) | ~axis_on[None]).all(-1)
        # preemptive: a gripper change only at rest (rows failing it take no part, also not in ``min_g``)
        grip_rule = torch.ones(N, R, dtype=torch.bool, device=dev)
        if grip_ok is not None:
            cur = self.node_grip[ni_c]
            grip_rule = (self.row_grip[None] == cur[:, None]) | grip_ok.to(dev).bool()[:, None]
        g_hold = torch.where(holds & grip_rule, self.row_g[None].expand(N, R), torch.full((N, R), BIG, device=dev))
        min_g = g_hold.min(-1).values
        out = []
        for prog_k, adm in adms:
            feas = appl & (adm.any(-1) | ~axis_on[None]).all(-1) & grip_rule
            feas &= ~prog_k[:, None] | (self.row_g[None] == min_g[:, None])
            feas &= ~self.row_safe[None] | (min_g[:, None] >= SAFE_G)
            out.append(Admissible(appl, feas, adm, rank, p, v, holds, min_g))
        return out[0] if _also_prog is None else tuple(out)

    # ------------------------------------------------------------------------------------------ choices
    def path_affine(self, st: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Every path node's hold law at the states ``st`` as an affine map of its 1-D input, ``raw = c0 + c1 · u``
        (``PathChart._affine``): ``c0, c1 (n_nodes, N, 6)``, zero for free nodes. One evaluation per decision; the
        row-wise compose / inputs are gathers from it (no masks, no host syncs)."""
        N = _batch(st)
        C0 = torch.zeros(len(self.charts), N, self.DA, dtype=torch.float64, device=self.device)
        C1 = torch.zeros_like(C0)
        if not hasattr(self, "_path_nodes"):
            self._path_nodes = (~self.node_free).nonzero().flatten().tolist()
        for j in self._path_nodes:
            c0, c1 = self.charts[j]._affine(st)
            C0[j], C1[j] = c0.to(C0), c1.to(C1)
        return C0, C1

    def _compose_rows(self, st: dict, u: torch.Tensor, rows: torch.Tensor | None = None, aff=None) -> torch.Tensor:
        """``(N, K, 6)`` controller inputs of node inputs ``u (N, K, 6)`` in rows ``rows (N, K)`` (default: every
        row) at the states ``st``: free nodes the identity, paths their hold law (``PathChart.compose``); ``aff``: the
        states' ``path_affine`` (computed here if not given)."""
        N, K = u.shape[:2]
        rows = torch.arange(self.R, device=self.device)[None].expand(N, K) if rows is None else rows
        C0, C1 = aff if aff is not None else self.path_affine(st)
        nodes = self.row_node[rows]  # (N, K)
        env = torch.arange(N, device=self.device)[:, None].expand(N, K)
        path = self.node_free[nodes].logical_not()[..., None]
        raw = C0[nodes, env] + C1[nodes, env] * u[..., :1].to(C0)
        return torch.where(path, raw.to(u), u)

    def _inputs_rows(self, st: dict, target: torch.Tensor, aff=None) -> torch.Tensor:
        """``(N, R, DA)`` each row's node input nearest the controller input ``target (N, DA)`` (``Chart.inputs``)."""
        N = target.shape[0]
        C0, C1 = aff if aff is not None else self.path_affine(st)
        tj = ((target.to(C0)[None] - C0) * C1).sum(-1) / (C1 * C1).sum(-1).clamp_min(1e-12)  # (n_nodes, N)
        t_path = torch.zeros(N, self.R, self.DA, dtype=target.dtype, device=self.device)
        t_path[..., 0] = tj[self.row_node].T.to(target)
        path = self.node_free[self.row_node].logical_not()[None, :, None]
        return torch.where(path, t_path, target[:, None].expand(N, self.R, self.DA))

    def nearest_rows(self, A: Admissible, st: dict, target: torch.Tensor,
                     aff=None) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Per env and row the admissible node input nearest the controller input ``target (N, DA)``: ``u_node (N, R,
        DA)`` and the controller inputs ``u (N, R, DA)`` it composes to (rows without a box on an axis: that axis 0)."""
        dev = self.device
        target = target.to(torch.float64)
        aff = aff if aff is not None else self.path_affine(st)
        t = self._inputs_rows(st, target, aff)  # (N, R, self.DA)
        kind = self.row_kind.clamp(min=0)
        lo_b, hi_b = self.box_lo[kind][None], self.box_hi[kind][None]  # (1, R, 6, L)
        cand = torch.max(torch.min(t[..., None], hi_b), lo_b)
        d = torch.where(A.adm, (cand - t[..., None]) ** 2, torch.full_like(cand, float("inf")))
        j = d.argmin(-1)
        u = cand.gather(-1, j[..., None])[..., 0]
        u = torch.where(
            torch.arange(self.DA, device=dev)[None, None] < self.row_D[None, :, None], u, torch.zeros_like(u)
        )
        return u, self._compose_rows(st, u, aff=aff)

    def nearest(self, A: Admissible, st: dict, target: torch.Tensor, grip_prop: torch.Tensor | None = None,
                aff=None) -> dict:  # fmt: skip
        """``Generator.project``'s choice (``_choose``, deterministic): per env the admissible input whose controller
        input is nearest ``target (N, 6)`` (a gripper differing from ``grip_prop`` costs ``GRIP_COST``). Returns
        ``row (N,)`` (−1: none), ``u_node (N, 6)``, ``u (N, 6)`` (controller input), ``ok``, ``cost``, and every
        row's nearest node input ``u_rows (N, R, self.DA)``."""
        N, dev = target.shape[0], self.device
        target = target.to(torch.float64)
        u, raw = self.nearest_rows(A, st, target, aff)
        cost = ((raw - target[:, None]) ** 2).sum(-1)
        if grip_prop is not None:
            cost = cost + GRIP_COST * (torch.sign(grip_prop.to(torch.float64))[:, None] != self.row_grip[None])
        cost = torch.where(A.feasible, cost, torch.full_like(cost, float("inf")))
        best = cost.argmin(-1)
        ok = torch.isfinite(cost.gather(1, best[:, None])[:, 0])
        ar = torch.arange(N, device=dev)
        return {"row": torch.where(ok, best, torch.full_like(best, -1)), "u_node": u[ar, best], "u": raw[ar, best],
                "ok": ok, "cost": cost[ar, best], "u_rows": u}  # fmt: skip

    def row_adm(self, rows: torch.Tensor, p: torch.Tensor, v: torch.Tensor, progress: torch.Tensor):
        """Admissible boxes of rows ``rows (N, K)`` at arbitrary states in their node's coordinates ``p, v (N, K, 6)``
        (a planner's predicted states): ``adm (N, K, 6, L)``, ``rank (N, K, 6)``; ``progress`` per env ``(N,)`` or per
        candidate ``(N, K)``."""
        N, K = rows.shape
        kind, slot = self.row_kind[rows], self.row_slot[rows]  # (N, K, 6)
        rank = self._lookup_dense(kind, slot, p, v)
        prog = progress.to(self.device).bool()
        prog = (prog[:, None].expand(N, K) if prog.dim() == 1 else prog)[..., None].expand(N, K, self.DA)
        bound = torch.where(prog & (rank > 0), rank - 1, torch.where(prog, rank, torch.full_like(rank, RANK_INF - 1)))
        adm = self._lookup_dense(kind, slot, p, v, bound)
        return adm, torch.where(kind >= 0, rank, torch.zeros_like(rank))

    def squash(self, A: Admissible, rows: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """``(N, K, 6)`` node inputs: ``z (N, K, 6) ∈ [-1, 1]`` mapped per axis onto the admissible boxes of row
        ``rows (N, K)`` — measure-preserving over the union of boxes (they tile the input range), so samples spread
        evenly over ``A(x)``. Axes beyond the row's ``D`` and rows without a box on an axis give 0."""
        N, K = rows.shape
        env = torch.arange(N, device=self.device)[:, None].expand(N, K)
        return self.squash_adm(A.adm[env, rows], rows, z)

    def squash_adm(self, adm: torch.Tensor, rows: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """``squash`` with the boxes given: ``adm (N, K, 6, L)``. The boxes of a kind have one width, so the
        measure-preserving map picks the admissible box by count — ``t = (z + 1) / 2 · n`` over the ``n`` admissible
        boxes, the ``⌈t⌉``-th of them, at fraction ``t − ⌈t⌉ + 1`` of its width — by an integer running count (no
        floating-point scan); the input is computed from that box's own edges, so it lies in an admissible box."""
        kind = self.row_kind[rows].clamp(min=0)  # (N, K, 6)
        cnt = adm.to(torch.int32).cumsum(-1)  # (N, K, 6, L): admissible boxes up to each box
        n = cnt[..., -1]
        t = ((z.to(torch.float64).clamp(-1, 1) + 1) / 2) * n
        t = torch.maximum(t, 1e-12 * n)  # z = −1: the first admissible box's lower edge
        r = (torch.ceil(t) - 1).clamp(min=0)
        r = torch.minimum(r, (n - 1).clamp(min=0).to(r))
        frac = t - r  # (0, 1]
        j = (cnt > r.to(torch.int32)[..., None]).to(torch.uint8).argmax(-1)  # the (r + 1)-th admissible box
        lo = self.box_lo[kind].gather(-1, j[..., None])[..., 0]
        hi = self.box_hi[kind].gather(-1, j[..., None])[..., 0]
        u = (lo + frac * (hi - lo)).clamp(lo, hi)
        on = (torch.arange(self.DA, device=self.device)[None, None] < self.row_D[rows][..., None]) & (n > 0)
        return torch.where(on, u, torch.zeros_like(u))

    def snap_adm(self, adm: torch.Tensor, rows: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """``(N, K, 6)`` node inputs: ``u (N, K, 6)`` projected per axis onto the nearest admissible box of ``adm (N, K,
        6, L)`` (``nearest``'s choice per axis; ``u = 0`` gives the least-effort admissible input). Axes beyond the
        row's ``D`` or without a box give 0."""
        kind = self.row_kind[rows].clamp(min=0)
        lo_b, hi_b = self.box_lo[kind], self.box_hi[kind]  # (N, K, 6, L)
        uu = u.to(lo_b)[..., None]
        cand = torch.max(torch.min(uu, hi_b), lo_b)
        d = torch.where(adm, (cand - uu) ** 2, torch.full_like(cand, float("inf")))
        j = d.argmin(-1)
        out = cand.gather(-1, j[..., None])[..., 0]
        on = (torch.arange(self.DA, device=self.device)[None, None] < self.row_D[rows][..., None]) & adm.any(-1)
        return torch.where(on, out, torch.zeros_like(out))

    def potential(self, A: Admissible, C: float = 10.0) -> torch.Tensor:
        """``(N,)`` the rank potential ``−min over feasible rows of (C · game rank + Σ_axes rank)`` (shaping, D17
        §5; finite ranks only; 0 where nothing is feasible)."""
        tot = C * self.row_g[None].to(torch.float64) + A.rank.clamp(max=RANK_INF - 1).sum(-1).to(torch.float64)
        tot = torch.where(A.feasible & A.holds, tot, torch.full_like(tot, float("inf")))
        best = tot.min(-1).values
        return torch.where(torch.isfinite(best), -best, torch.zeros_like(best))
