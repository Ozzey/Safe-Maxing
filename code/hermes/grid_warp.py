"""The general backend on the GPU: Warp kernels for the abstraction and for the fixpoints of ``hermes.grid``
(``docs/plans/2026-10-26-general-purpose-and-benchmark.md`` §6, R2.5). Verdicts equal ``hermes.grid``'s PyTorch
reference bit for bit (``fuse_fp`` off: no fused multiply-adds, so float32 rounds per operation as in torch).

What runs per fixpoint iteration (``reach_warp`` / ``invariant_warp``):

1. ``P`` = exclusive D-dim prefix sum of the current set ``Z`` (torch ``cumsum`` per dimension, zero-padded).
2. The **candidate** cells: in the first iteration every cell; afterwards only cells whose post rectangle can
   intersect a cell that changed in the previous iteration, i.e. the changed set dilated by the extreme post
   displacements per dimension (a separable box dilation, D passes over ``|X|`` cells). Cells already in ``Z``
   (sticky mode) and avoid cells are never candidates.
3. One Warp thread per candidate cell: for each input, the ``2^D`` corner reads of ``P`` in registers against the
   rectangle's cell volume; the first admissible input settles the cell (the entry inputs are all recorded).
4. ``Z`` is updated in torch; the loop stops when nothing changed (one device→host read per iteration, as pFaces's
   ``check`` kernel).

The abstraction kernel (``abstract_warp``) runs one thread per (cell, input): the dynamics are ``wp.func``s the
example supplies (``post(x, u)``, ``growth(r, u)`` on ``vec(D)`` / ``vec(M)`` float32), RK4 with ``nint`` substeps
in the reference's operation order, the rectangle, the domain test and the cell bounds.
"""

import functools
import os

import numpy as np
import torch
import warp as wp

from .grid import RANK_INF, Abstraction, Grid, ReachResult

wp.config.quiet = True
wp.init()
_MODULE = wp.get_module(__name__)
_MODULE.options["fuse_fp"] = os.environ.get("HERMES_WARP_FMA", "0") == "1"
"""Default: per-operation float32 rounding, as the torch reference. ``HERMES_WARP_FMA=1`` lets nvcc fuse multiply-adds
(pFaces's OpenCL build does), which changes post corners by an ulp and, at exact cell-boundary ties, cell indices."""


def _stream():
    return wp.stream_from_torch(torch.cuda.current_stream())


# --------------------------------------------------------------------------------------------------- abstraction
@functools.cache
def _abstract_kernel(D: int, M: int, post, growth, nint: int, post_ode: bool, growth_ode: bool):
    vecD = wp.types.vector(length=D, dtype=wp.float32)
    vecM = wp.types.vector(length=M, dtype=wp.float32)

    @wp.func
    def rk4(x: vecD, u: vecM, h: wp.float32, mode: int):
        """pFaces's ``rk4OdeSolver`` (float32, its operation order)."""
        h2 = h / 2.0
        h6 = h / 6.0
        xx = x
        for _ in range(nint):
            if mode == 0:
                k0 = post(xx, u)
                k1 = post(xx + h2 * k0, u)
                k2 = post(xx + h2 * k1, u)
                k3 = post(xx + h * k2, u)
            else:
                k0 = growth(xx, u)
                k1 = growth(xx + h2 * k0, u)
                k2 = growth(xx + h2 * k1, u)
                k3 = growth(xx + h * k2, u)
            xx = xx + h6 * (((k0 + 2.0 * k1) + 2.0 * k2) + k3)
        return xx

    @wp.kernel
    def kernel(
        U: int,
        lb: wp.array(dtype=wp.float32), ub: wp.array(dtype=wp.float32), eta: wp.array(dtype=wp.float32),
        half: wp.array(dtype=wp.float32), err: wp.array(dtype=wp.float32), steps: wp.array(dtype=wp.int32),
        ulb: wp.array(dtype=wp.float32), ueta: wp.array(dtype=wp.float32), usteps: wp.array(dtype=wp.int32),
        h: wp.float32,
        lo: wp.array(dtype=wp.int32), hi: wp.array(dtype=wp.int32), valid: wp.array(dtype=wp.uint8),
    ):  # fmt: skip
        pair = wp.tid()
        xi = pair // U
        ui = pair - xi * U
        x = vecD()
        u = vecM()
        r = vecD()
        rem = xi
        for d in range(D):
            k = rem % steps[d]
            rem = rem // steps[d]
            x[d] = lb[d] + wp.float32(k) * eta[d]
            r[d] = half[d] + err[d]
        rem = ui
        for m in range(M):
            k = rem % usteps[m]
            rem = rem // usteps[m]
            u[m] = ulb[m] + wp.float32(k) * ueta[m]
        if wp.static(post_ode):
            xx = rk4(x, u, h, 0)
        else:
            xx = post(x, u)
        if wp.static(growth_ode):
            rr = rk4(r, u, h, 1)
        else:
            rr = growth(r, u)
        ok = wp.uint8(1)
        for d in range(D):
            clo = (xx[d] - rr[d]) - err[d]
            chi = (xx[d] + rr[d]) + err[d]
            if clo < lb[d] or clo > ub[d] or chi < lb[d] or chi > ub[d]:
                ok = wp.uint8(0)
            klo = wp.int32(wp.floor(((clo - lb[d]) + half[d]) / eta[d]))
            khi = wp.int32(wp.floor(((chi - lb[d]) + half[d]) / eta[d]))
            lo[pair * D + d] = wp.clamp(klo, 0, steps[d] - 1)
            hi[pair * D + d] = wp.clamp(khi, 0, steps[d] - 1)
        valid[pair] = ok

    return kernel


def abstract_warp(grid: Grid, ugrid: Grid, post, growth, tau: float, err=None, nint: int = 5,
                  post_ode: bool = True, growth_ode: bool = False, device="cuda") -> Abstraction:  # fmt: skip
    """Posts for all cells × inputs on the GPU; ``post`` / ``growth`` are ``wp.func``s on ``vec(D)``, ``vec(M)``."""
    dev = torch.device(device)
    D, M = grid.D, ugrid.D
    X, U = grid.n, ugrid.n
    f32 = lambda v: torch.tensor(np.asarray(v, dtype=np.float32), device=dev)  # noqa: E731
    i32 = lambda v: torch.tensor(np.asarray(v, dtype=np.int32), device=dev)  # noqa: E731
    err_np = np.asarray(err if err is not None else [0.0] * D, dtype=np.float32)
    half = np.asarray(grid.eta, dtype=np.float32) / np.float32(2)
    lo = torch.empty(X * U * D, dtype=torch.int32, device=dev)
    hi = torch.empty(X * U * D, dtype=torch.int32, device=dev)
    valid = torch.empty(X * U, dtype=torch.uint8, device=dev)
    h = float(np.float32(tau) / np.float32(nint))
    kernel = _abstract_kernel(D, M, post, growth, nint, post_ode, growth_ode)
    with wp.ScopedStream(_stream()):
        wp.launch(kernel, dim=X * U,
                  inputs=[U, wp.from_torch(f32(grid.lb)), wp.from_torch(f32(grid.ub)), wp.from_torch(f32(grid.eta)),
                          wp.from_torch(f32(half)), wp.from_torch(f32(err_np)), wp.from_torch(i32(grid.steps)),
                          wp.from_torch(f32(ugrid.lb)), wp.from_torch(f32(ugrid.eta)), wp.from_torch(i32(ugrid.steps)),
                          h, wp.from_torch(lo), wp.from_torch(hi), wp.from_torch(valid)],
                  device=str(dev))  # fmt: skip
    return Abstraction(grid, ugrid, lo.view(X, U, D), hi.view(X, U, D), valid.view(X, U).bool())


# ------------------------------------------------------------------------------------------------------- centres
@functools.cache
def _centres_kernel(D: int):
    @wp.kernel
    def kernel(lb: wp.array(dtype=wp.float32), eta: wp.array(dtype=wp.float32), steps: wp.array(dtype=wp.int32),
               out: wp.array(dtype=wp.float32)):  # fmt: skip
        x = wp.tid()
        rem = x
        for d in range(D):
            k = rem % steps[d]
            rem = rem // steps[d]
            out[x * D + d] = lb[d] + wp.float32(k) * eta[d]

    return kernel


def centres(grid: Grid, device="cuda") -> torch.Tensor:
    """``(X, D) float32`` cell centres ``lb + k η`` computed by the same compiled arithmetic as the abstraction kernel
    (with ``HERMES_WARP_FMA=1`` a fused multiply-add, as pFaces's OpenCL build: a boundary such as ``−0.5 + 5 · 0.1``
    then lands on ``7.5e-9`` instead of ``0.0`` and decides set membership differently). Use it for target / avoid /
    safe sets whenever the FMA mode is on; ``Grid.centres`` is the torch (unfused) value."""
    dev = torch.device(device)
    out = torch.empty(grid.n * grid.D, dtype=torch.float32, device=dev)
    f32 = lambda v: torch.tensor(np.asarray(v, dtype=np.float32), device=dev)  # noqa: E731
    with wp.ScopedStream(_stream()):
        wp.launch(_centres_kernel(grid.D), dim=grid.n,
                  inputs=[wp.from_torch(f32(grid.lb)), wp.from_torch(f32(grid.eta)),
                          wp.from_torch(torch.tensor(grid.steps, dtype=torch.int32, device=dev)), wp.from_torch(out)],
                  device=str(dev))  # fmt: skip
    return out.view(grid.n, grid.D)


# ----------------------------------------------------------------------------------------------------- fixpoints
MODE_REACH, MODE_REACH_PFACES, MODE_INVARIANT = 0, 1, 2
AUTO_SCATTER_MAX_BOX = 2048
AUTO_GATHER_RATIO = 3.0
"""``frontier="auto"``: scatter the displacement box of each changed cell when it has at most this many cells, else
gather (each untested cell checks its rectangle bounding box against the changed set). Measured 2026-10-26."""
FRONTIER_MODES = {False: 0, "none": 0, "scatter": 1, "gather": 2}


@functools.cache
def _fixpoint_kernels(D: int):
    NC = 1 << D
    veci = wp.types.vector(length=D, dtype=wp.int32)

    @wp.kernel
    def prefix(
        axis: int, Z: wp.array(dtype=wp.uint8), P: wp.array(dtype=wp.int32), steps: wp.array(dtype=wp.int32),
        pstride: wp.array(dtype=wp.int64), stride: wp.array(dtype=wp.int64),
    ):  # fmt: skip
        """One thread per line of the zero-padded prefix array along ``axis``: pass 0 reads ``Z`` into ``P``, later
        passes accumulate ``P`` in place along the axis. Lines in a zero plane return (the planes stay zero)."""
        t = wp.tid()
        rem = wp.int64(t)
        base = wp.int64(0)
        cbase = wp.int64(0)
        for d in range(D):
            n1 = wp.int64(steps[d] + 1)
            c = rem % n1
            rem = rem // n1
            if d == axis:
                if c != wp.int64(0):
                    return
            else:
                if c == wp.int64(0):
                    return
                cbase += (c - wp.int64(1)) * stride[d]
            base += c * pstride[d]
        acc = wp.int32(0)
        n = steps[axis]
        for k in range(1, n + 1):
            idx = base + wp.int64(k) * pstride[axis]
            if axis == 0:
                acc += wp.int32(Z[cbase + wp.int64(k - 1) * stride[0]])
            else:
                acc += P[idx]
            P[idx] = acc

    @wp.func
    def count(P: wp.array(dtype=wp.int32), pstride: wp.array(dtype=wp.int64), lo: wp.array(dtype=wp.int32),
              hi: wp.array(dtype=wp.int32), base: int) -> wp.int64:  # fmt: skip
        """Cells of rectangle ``base`` (into ``lo`` / ``hi``, D entries) lying in the set whose prefix sum is ``P``."""
        cnt = wp.int64(0)
        for c in range(NC):
            idx = wp.int64(0)
            par = 0
            for d in range(D):
                if ((c >> d) & 1) == 1:
                    idx += wp.int64(hi[base + d] + 1) * pstride[d]
                else:
                    idx += wp.int64(lo[base + d]) * pstride[d]
                    par += 1
            if par % 2 == 0:
                cnt += wp.int64(P[idx])
            else:
                cnt -= wp.int64(P[idx])
        return cnt

    @wp.func
    def all_in(Zr: wp.array(dtype=wp.uint8), P: wp.array(dtype=wp.int32), pstride: wp.array(dtype=wp.int64),
               stride: wp.array(dtype=wp.int64), lo: wp.array(dtype=wp.int32), hi: wp.array(dtype=wp.int32),
               base: int, v: wp.int64, enum_max: wp.int64) -> int:  # fmt: skip
        """Every cell of rectangle ``base`` (volume ``v``) lies in ``Zr``: enumerated with early exit when
        ``v ≤ enum_max``, else the prefix-sum count (``P`` = prefix sum of ``Zr``). Same verdict either way."""
        if v > enum_max:
            if count(P, pstride, lo, hi, base) == v:
                return 1
            return 0
        ok = wp.int32(1)  # a dynamic variable (Warp: literals are constants in loops)
        n = int(v)
        for i in range(n):
            rem = i
            y = wp.int64(0)
            for d in range(D):
                ln = hi[base + d] - lo[base + d] + 1
                o = rem % ln
                rem = rem // ln
                y += wp.int64(lo[base + d] + o) * stride[d]
            if Zr[y] == wp.uint8(0):
                ok = wp.int32(0)
                break
        return ok

    @wp.kernel
    def step(
        kbuf: wp.array(dtype=wp.int32), U: int, mode: int, frontier: int, enum_max: wp.int64,
        cand: wp.array(dtype=wp.uint8), cand_next: wp.array(dtype=wp.uint8),
        Zr: wp.array(dtype=wp.uint8), Z: wp.array(dtype=wp.uint8), avoid: wp.array(dtype=wp.uint8),
        rank: wp.array(dtype=wp.int32), entry: wp.array(dtype=wp.uint8), valid: wp.array(dtype=wp.uint8),
        lo: wp.array(dtype=wp.int32), hi: wp.array(dtype=wp.int32), vol: wp.array(dtype=wp.int64),
        P: wp.array(dtype=wp.int32), pstride: wp.array(dtype=wp.int64), steps: wp.array(dtype=wp.int32),
        stride: wp.array(dtype=wp.int64), dlo: wp.array(dtype=wp.int32), dhi: wp.array(dtype=wp.int32),
        changed: wp.array(dtype=wp.int32), changed_mask: wp.array(dtype=wp.uint8),
    ):  # fmt: skip
        """One fixpoint iteration for one candidate cell: test its inputs against the set ``Zr`` at the start of the
        iteration, write membership into ``Z`` and the rank, count the change, and (scatter frontier) mark every cell
        whose post rectangle can contain this cell as a candidate for the next iteration."""
        x = wp.tid()
        if cand[x] == wp.uint8(0):
            return
        cand[x] = wp.uint8(0)
        if avoid[x] != wp.uint8(0):
            return
        inZ = Zr[x]
        if mode == 0 and inZ != wp.uint8(0):
            return
        if mode == 2 and inZ == wp.uint8(0):
            return
        k = kbuf[0]
        found = wp.uint8(0)
        for u in range(U):
            pair = x * U + u
            if valid[pair] == wp.uint8(0):
                continue
            if all_in(Zr, P, pstride, stride, lo, hi, pair * D, vol[pair], enum_max) == 1:
                found = wp.uint8(1)
                if inZ == wp.uint8(0):
                    entry[pair] = wp.uint8(1)
                else:
                    break
        if mode == 0:
            newZ = wp.uint8(1) if (inZ != wp.uint8(0) or found != wp.uint8(0)) else wp.uint8(0)
        else:
            newZ = found  # pFaces's reach and the invariant: membership recomputed every iteration
        if newZ == inZ:
            return
        Z[x] = newZ
        if newZ != wp.uint8(0) and rank[x] == RANK_INF:
            rank[x] = k
        wp.atomic_add(changed, 0, 1)
        if frontier == 2:
            changed_mask[x] = wp.uint8(1)
            return
        if frontier == 0:
            return
        # cells y with x ∈ [y + dlo, y + dhi], i.e. y ∈ [x − dhi, x − dlo], clipped to the grid
        kx = veci()
        rem = x
        total = 1
        blo = veci()
        for d in range(D):
            kx[d] = rem % steps[d]
            rem = rem // steps[d]
            a = wp.max(0, kx[d] - dhi[d])
            b = wp.min(steps[d] - 1, kx[d] - dlo[d])
            blo[d] = a
            kx[d] = b - a + 1  # reuse as the box length
            total *= kx[d]
        for i in range(total):
            r2 = i
            y = wp.int64(0)
            for d in range(D):
                o = r2 % kx[d]
                r2 = r2 // kx[d]
                y += wp.int64(blo[d] + o) * stride[d]
            cand_next[y] = wp.uint8(1)

    @wp.kernel
    def gather_candidates(
        Z: wp.array(dtype=wp.uint8), avoid: wp.array(dtype=wp.uint8), mode: int, enum_max: wp.int64,
        bbox: wp.array(dtype=wp.int32), bvol: wp.array(dtype=wp.int64), changed_mask: wp.array(dtype=wp.uint8),
        PC: wp.array(dtype=wp.int32), pstride: wp.array(dtype=wp.int64), stride: wp.array(dtype=wp.int64),
        cand: wp.array(dtype=wp.uint8),
    ):  # fmt: skip
        """Thread per cell: candidate for the next iteration iff a cell that changed in this iteration lies in the
        bounding box of the cell's post rectangles (``bbox``: lo and hi per dimension, volume ``bvol``): the changed
        mask enumerated over small boxes, its prefix sum ``PC`` for large ones."""
        x = wp.tid()
        cand[x] = wp.uint8(0)
        if avoid[x] != wp.uint8(0):
            return
        if mode == 0 and Z[x] != wp.uint8(0):
            return
        if mode == 2 and Z[x] == wp.uint8(0):
            return
        base = x * 2 * D
        if bbox[base] < 0:
            return  # no valid rectangle
        v = bvol[x]
        hit = wp.int32(0)
        if v > enum_max:
            cnt = wp.int64(0)
            for c in range(NC):
                idx = wp.int64(0)
                par = 0
                for d in range(D):
                    if ((c >> d) & 1) == 1:
                        idx += wp.int64(bbox[base + D + d] + 1) * pstride[d]
                    else:
                        idx += wp.int64(bbox[base + d]) * pstride[d]
                        par += 1
                if par % 2 == 0:
                    cnt += wp.int64(PC[idx])
                else:
                    cnt -= wp.int64(PC[idx])
            if cnt > wp.int64(0):
                hit = wp.int32(1)
        else:
            n = int(v)
            for i in range(n):
                rem = i
                y = wp.int64(0)
                for d in range(D):
                    ln = bbox[base + D + d] - bbox[base + d] + 1
                    o = rem % ln
                    rem = rem // ln
                    y += wp.int64(bbox[base + d] + o) * stride[d]
                if changed_mask[y] != wp.uint8(0):
                    hit = wp.int32(1)
                    break
        if hit == 1:
            cand[x] = wp.uint8(1)

    @wp.kernel
    def finish_iteration(kbuf: wp.array(dtype=wp.int32), changed: wp.array(dtype=wp.int32),
                         last: wp.array(dtype=wp.int32), cond: wp.array(dtype=wp.int32), max_iter: int):  # fmt: skip
        """One thread: record the last iteration that changed the set, advance the counter, decide whether to go on."""
        k = kbuf[0]
        go = wp.int32(0)
        if changed[0] > 0:
            last[0] = k
            if k < max_iter:
                go = wp.int32(1)
        kbuf[0] = k + 1
        changed[0] = 0
        cond[0] = go

    @wp.kernel
    def test_pairs(
        U: int, enum_max: wp.int64, Zr: wp.array(dtype=wp.uint8), valid: wp.array(dtype=wp.uint8),
        lo: wp.array(dtype=wp.int32), hi: wp.array(dtype=wp.int32), vol: wp.array(dtype=wp.int64),
        P: wp.array(dtype=wp.int32), pstride: wp.array(dtype=wp.int64), stride: wp.array(dtype=wp.int64),
        out: wp.array(dtype=wp.uint8),
    ):  # fmt: skip
        """Thread per pair: every post cell in the set (the maximally permissive controller)."""
        pair = wp.tid()
        ok = wp.uint8(0)
        if valid[pair] != wp.uint8(0):
            if all_in(Zr, P, pstride, stride, lo, hi, pair * D, vol[pair], enum_max) == 1:
                ok = wp.uint8(1)
        out[pair] = ok

    return prefix, step, test_pairs, gather_candidates, finish_iteration


def _graphs_enabled() -> bool:
    return os.environ.get("HERMES_WARP_GRAPH", "1") != "0"


def _capped_mean(x: torch.Tensor, keep: torch.Tensor, cap: int, empty: float, chunk: int = 1 << 24) -> float:
    """Mean of ``min(x, cap)`` over ``keep`` (both flat, same length), in chunks: no full-size temporaries."""
    total, n = 0, 0
    for i in range(0, x.numel(), chunk):
        k = keep[i : i + chunk]
        total += int(torch.where(k, x[i : i + chunk].clamp(max=cap), 0).sum())
        n += int(k.sum())
    return total / n if n else empty


class _Fixpoint:
    """Device state of one fixpoint run over an abstraction.

    ``enum_max``: rectangles of at most this many cells are tested by enumerating their cells with early exit, larger
    ones by the ``2^D``-corner prefix-sum count (default ``2^D``: the count costs ``2^D`` reads whatever the size).
    The prefix sums are only built when some rectangle (or, for the gather frontier, some bounding box) exceeds it.
    """

    def __init__(self, ab: Abstraction, enum_max: int | None = None):
        self.ab = ab
        dev = ab.device
        D = ab.grid.D
        steps = ab.grid.steps
        pst, s = [], 1
        for n in steps:
            pst.append(s)
            s *= n + 1
        self.padded = s
        self.enum_max = int(enum_max if enum_max is not None else os.environ.get("HERMES_ENUM_MAX", 1 << D))
        self.steps = torch.tensor(steps, dtype=torch.int32, device=dev)
        self.pstride = torch.tensor(pst, dtype=torch.int64, device=dev)
        self.stride = torch.tensor(ab.grid.strides, dtype=torch.int64, device=dev)
        # volume and displacement extremes per input (no full int64 copy of the post table)
        X, U = ab.X, ab.U
        self.vol = torch.empty(X, U, dtype=torch.int64, device=dev)
        kx = ab.grid.indices(torch.arange(X, device=dev)).to(torch.int32)  # (X, D)
        dlo = torch.zeros(D, dtype=torch.int32, device=dev)
        dhi = torch.zeros(D, dtype=torch.int32, device=dev)
        for u in range(U):
            lo_u, hi_u, v = ab.lo[:, u], ab.hi[:, u], ab.valid[:, u, None]
            self.vol[:, u] = (hi_u - lo_u + 1).to(torch.int64).prod(-1)
            dlo = torch.minimum(dlo, torch.where(v, lo_u - kx, dlo).amin(0))
            dhi = torch.maximum(dhi, torch.where(v, hi_u - kx, dhi).amax(0))
        del kx
        self.need_P = bool(((self.vol > self.enum_max) & ab.valid).any())
        self.vol = self.vol.reshape(-1).contiguous()
        self.dlo, self.dhi = dlo.contiguous(), dhi.contiguous()
        self.lo = ab.lo.reshape(-1).contiguous()
        self.hi = ab.hi.reshape(-1).contiguous()
        self.valid = ab.valid.reshape(-1).to(torch.uint8).contiguous()
        self.P = torch.zeros(self.padded if self.need_P else 1, dtype=torch.int32, device=dev)
        self.prefix_k, self.step_k, self.pairs_k, self.gather_k, self.finish_k = _fixpoint_kernels(D)
        self.bbox = None
        self.device = str(dev)

    def prefix(self, Z: torch.Tensor, P: torch.Tensor) -> None:
        for axis in range(self.ab.grid.D):
            wp.launch(self.prefix_k, dim=self.padded,
                      inputs=[axis, Z, P, self.w_steps, self.w_pstride, self.w_stride], device=self.device)  # fmt: skip

    def _bbox(self) -> None:
        """Bounding box of each cell's valid post rectangles (lo per dim, then hi; ``-1`` without a valid one), its
        volume, and the changed-set buffers of the gather frontier."""
        if self.bbox is not None:
            return
        ab = self.ab
        big = torch.iinfo(torch.int32).max
        lo = torch.full((ab.X, ab.grid.D), big, dtype=torch.int32, device=ab.device)
        hi = torch.full((ab.X, ab.grid.D), -1, dtype=torch.int32, device=ab.device)
        for u in range(ab.U):  # per input: no full copy of the post table
            v = ab.valid[:, u, None]
            lo = torch.minimum(lo, torch.where(v, ab.lo[:, u], lo))
            hi = torch.maximum(hi, torch.where(v, ab.hi[:, u], hi))
        none = lo[:, 0] == big
        lo[none] = -1
        self.bvol = torch.where(none, 0, (hi - lo + 1).to(torch.int64).prod(-1)).contiguous()
        self.need_PC = bool((self.bvol > self.enum_max).any())
        self.bbox = torch.cat([lo, hi], 1).reshape(-1).contiguous()
        self.PC = torch.zeros(self.padded if self.need_PC else 1, dtype=torch.int32, device=ab.device)
        self.changed_mask = torch.zeros(ab.X, dtype=torch.uint8, device=ab.device)

    def auto_frontier(self) -> str:
        """Frontier by a cost model checked on pFaces's examples (2026-10-26): scatter while the displacement box is
        small; else gather when testing a cell (inputs × mean rectangle cells, each capped at ``enum_max``: larger
        boxes cost the 2^D corner reads) costs clearly more than the gather test of its bounding box (same cap);
        else none (few iterations, tiny rectangles: the bookkeeping costs more than it saves — truck2)."""
        box = int((self.dhi - self.dlo + 1).prod())
        if box <= AUTO_SCATTER_MAX_BOX:
            return "scatter"
        self._bbox()
        cap = self.enum_max  # a box above the enumeration threshold costs 2^D corner reads, not its volume
        test = self.ab.U * _capped_mean(self.vol, self.valid.reshape(-1).bool(), cap, empty=0.0)
        bb = _capped_mean(self.bvol, self.bvol > 0, cap, empty=1.0)
        if test > AUTO_GATHER_RATIO * bb:
            return "gather"
        self.bbox = self.bvol = self.PC = None  # gather not chosen: release its buffers (≈ X·(2D+3)·4 B)
        self.need_PC = False
        return "none"

    def run(self, Z0: torch.Tensor, avoid: torch.Tensor, mode: int, max_iter: int, frontier):
        """``frontier``: ``False`` / ``"none"`` tests every cell each iteration; ``"scatter"`` marks the displacement
        box of every changed cell; ``"gather"`` tests each untested cell's rectangle bounding box against the changed
        set; ``"auto"`` / ``True`` picks scatter or gather by the displacement box size."""
        ab, dev = self.ab, self.ab.device
        if frontier in (True, "auto"):
            frontier = self.auto_frontier()
        fmode = FRONTIER_MODES[frontier]
        self.frontier_used = frontier
        if fmode == 2:
            self._bbox()
        Z = Z0.to(torch.uint8).contiguous()
        Zr = Z.clone()
        avoid8 = avoid.to(torch.uint8).contiguous()
        rank = torch.full((ab.X,), RANK_INF, dtype=torch.int32, device=dev)
        rank[Z0] = 0
        entry = torch.zeros(ab.X, ab.U, dtype=torch.uint8, device=dev)
        entry[Z0] = 1
        entry = entry.reshape(-1)
        cands = [torch.ones(ab.X, dtype=torch.uint8, device=dev), torch.zeros(ab.X, dtype=torch.uint8, device=dev)]
        counters = torch.zeros(4, dtype=torch.int32, device=dev)  # k, changed, last, cond
        counters[0], counters[3] = 1, 1
        w = wp.from_torch
        self.w_steps, self.w_pstride, self.w_stride = w(self.steps), w(self.pstride), w(self.stride)
        wk, wch, wlast, wcond = (w(counters[i : i + 1]) for i in range(4))
        wZ, wZr, wavoid, wrank, wentry = w(Z), w(Zr), w(avoid8), w(rank), w(entry)
        wcand = [w(c) for c in cands]
        wP = w(self.P)
        wmask = w(self.changed_mask) if fmode == 2 else w(torch.zeros(1, dtype=torch.uint8, device=dev))
        common = [w(self.valid), w(self.lo), w(self.hi), w(self.vol), wP, self.w_pstride, self.w_steps,
                  self.w_stride, w(self.dlo), w(self.dhi), wch, wmask]  # fmt: skip
        enum_max = self.enum_max

        def iteration(par: int) -> None:
            cur, nxt = wcand[par], wcand[1 - par]
            wp.copy(wZr, wZ)
            if self.need_P:
                self.prefix(wZr, wP)
            if fmode == 2:
                wmask.zero_()
            wp.launch(self.step_k, dim=ab.X,
                      inputs=[wk, ab.U, mode, fmode, enum_max, cur, nxt, wZr, wZ, wavoid, wrank, wentry, *common],
                      device=self.device)  # fmt: skip
            if fmode == 2:
                if self.need_PC:
                    self.prefix(wmask, w(self.PC))
                wp.launch(self.gather_k, dim=ab.X,
                          inputs=[wZ, wavoid, mode, enum_max, w(self.bbox), w(self.bvol), wmask, w(self.PC),
                                  self.w_pstride, self.w_stride, cur],
                          device=self.device)  # fmt: skip
            elif fmode == 0:
                nxt.fill_(1)
            wp.launch(self.finish_k, dim=1, inputs=[wk, wch, wlast, wcond, max_iter], device=self.device)

        def body() -> None:  # two iterations: the candidate buffers alternate, so the body is graph-capturable
            iteration(0 if fmode != 2 else 0)
            iteration(1 if fmode != 2 else 0)

        side = torch.cuda.Stream(device=dev)  # the legacy default stream cannot be captured
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side), wp.ScopedStream(wp.stream_from_torch(side)):
            if _graphs_enabled():
                with wp.ScopedCapture(device=self.device) as cap:
                    wp.capture_while(wcond, body)
                wp.capture_launch(cap.graph)
            else:
                wp.capture_while(wcond, body)
            P_final = self.P
            wp.copy(wZr, wZ)
            if not self.need_P:
                P_final = torch.zeros(1, dtype=torch.int32, device=dev)
            else:
                self.prefix(wZr, wP)
            adm = torch.zeros(ab.X * ab.U, dtype=torch.uint8, device=dev)
            wp.launch(self.pairs_k, dim=ab.X * ab.U,
                      inputs=[ab.U, enum_max, wZr, w(self.valid), w(self.lo), w(self.hi), w(self.vol), w(P_final),
                              self.w_pstride, self.w_stride, w(adm)],
                      device=self.device)  # fmt: skip
        torch.cuda.current_stream(dev).wait_stream(side)
        k = int(counters[2].item()) + 1  # the first iteration without a change (as the reference's loop counter)
        Zb = Z.bool()
        if mode != MODE_REACH:
            rank[~Zb] = RANK_INF
        return Zb, rank, adm.view(ab.X, ab.U).bool(), entry.view(ab.X, ab.U).bool(), k


def reach_warp(ab: Abstraction, target: torch.Tensor, avoid: torch.Tensor, max_iter: int = 100_000,
               sticky: bool = True, frontier="auto", enum_max: int | None = None) -> ReachResult:  # fmt: skip
    """``hermes.grid.reach`` on the GPU (same results). ``frontier``: ``"auto"`` (default), ``"gather"``, ``"scatter"``,
    ``False`` (every cell every iteration)."""
    Z, rank, inside, entry, k = _Fixpoint(ab, enum_max).run(target & ~avoid, avoid,
                                                            MODE_REACH if sticky else MODE_REACH_PFACES,
                                                            max_iter, frontier)  # fmt: skip
    return ReachResult(rank, inside & ~avoid[:, None], inside, entry, k)


def invariant_warp(ab: Abstraction, safe: torch.Tensor, avoid: torch.Tensor, max_iter: int = 100_000,
                   frontier="auto", enum_max: int | None = None):  # fmt: skip
    """``hermes.grid.invariant`` on the GPU: ``(Z, admissible, iterations)``."""
    Z, _, inside, _, k = _Fixpoint(ab, enum_max).run(safe & ~avoid, avoid, MODE_INVARIANT, max_iter, frontier)
    return Z, inside & Z[:, None], k
