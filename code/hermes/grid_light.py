"""The general backend without stored posts (``docs/plans/2026-10-26-benchmark-tiers.md`` §2.3): every post rectangle is
recomputed from the dynamics whenever it is tested, and the sets are bit arrays — about one bit per cell — so grids
that a stored abstraction (pFaces: ``8·D + 1`` bytes per (cell, input) pair) cannot hold fit on one GPU: pFaces's
truck3 (1.7·10⁹ cells), truck4 (1.84·10⁹) and lander (5.45·10⁹).

Same semantics as ``hermes.grid`` / ``hermes.grid_warp`` (cell centres ``lb + kη`` from the same compiled arithmetic,
the same float32 rectangle, the same domain rule, centre membership for target / avoid sets, standard or pFaces reach
iteration), so on grids that fit both modes the winning set is bit-identical (``hermes/tests/test_grid_light.py``).
Rectangles are tested by enumerating their cells with early exit (no prefix sums: a prefix array would cost 4 bytes
per cell). One GPU thread per cell (grid-stride, so grids beyond 2³¹ cells work); membership bits are set with an
atomic OR.

Outputs: the winning set (bits), the iteration count and — when ``ranks=True`` and memory allows (2 bytes per cell) —
the int16 rank of every cell. The maximally permissive controller is not stored; ``A(x)`` is recomputed at the
queried state (one rectangle test per input), as the runtime does anyway.
"""

import functools
import os

import numpy as np
import torch
import warp as wp

from .grid import Grid

wp.config.quiet = True
wp.init()
_MODULE = wp.get_module(__name__)
_MODULE.options["fuse_fp"] = os.environ.get("HERMES_WARP_FMA", "0") == "1"
RANK16_INF = 32767
MODE_REACH, MODE_REACH_PFACES = 0, 1


@functools.cache
def _kernels(D: int, M: int, post, growth, nint: int, post_ode: bool, growth_ode: bool):
    vecD = wp.types.vector(length=D, dtype=wp.float32)
    vecM = wp.types.vector(length=M, dtype=wp.float32)

    @wp.func
    def rk4(x: vecD, u: vecM, h: wp.float32, mode: int):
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

    @wp.func
    def centre(cell: wp.int64, lb: wp.array(dtype=wp.float32), eta: wp.array(dtype=wp.float32),
               steps: wp.array(dtype=wp.int64)) -> vecD:  # fmt: skip
        x = vecD()
        rem = cell
        for d in range(D):
            k = rem % steps[d]
            rem = rem // steps[d]
            x[d] = lb[d] + wp.float32(k) * eta[d]
        return x

    @wp.func
    def in_rects(x: vecD, rects: wp.array(dtype=wp.float32), n: int) -> int:
        """Closed-box membership of the centre in any of ``n`` rectangles (lo then hi per dimension)."""
        hit = wp.int32(0)
        for j in range(n):
            inside = wp.int32(1)
            for d in range(D):
                if x[d] < rects[j * 2 * D + d] or x[d] > rects[j * 2 * D + D + d]:
                    inside = wp.int32(0)
            if inside == 1:
                hit = wp.int32(1)
        return hit

    @wp.func
    def bit(Z: wp.array(dtype=wp.uint32), cell: wp.int64) -> int:
        w = Z[cell // wp.int64(32)]
        return wp.int32((w >> wp.uint32(cell % wp.int64(32))) & wp.uint32(1))

    @wp.kernel
    def init(n: wp.int64, lb: wp.array(dtype=wp.float32), eta: wp.array(dtype=wp.float32),
             steps: wp.array(dtype=wp.int64), target: wp.array(dtype=wp.float32), nt: int,
             avoid: wp.array(dtype=wp.float32), na: int, Z: wp.array(dtype=wp.uint32),
             rank: wp.array(dtype=wp.int16), use_rank: int):  # fmt: skip
        wi = wp.tid()
        word = wp.uint32(0)
        for b in range(32):
            cell = wp.int64(wi) * wp.int64(32) + wp.int64(b)
            if cell < n:
                x = centre(cell, lb, eta, steps)
                t = in_rects(x, target, nt) == 1 and in_rects(x, avoid, na) == 0
                if t:
                    word = word | (wp.uint32(1) << wp.uint32(b))
                if use_rank == 1:
                    if t:
                        rank[cell] = wp.int16(0)
                    else:
                        rank[cell] = wp.int16(RANK16_INF)
        Z[wi] = word

    @wp.kernel
    def step(
        n: wp.int64, U: int, mode: int, kbuf: wp.array(dtype=wp.int32),
        lb: wp.array(dtype=wp.float32), ub: wp.array(dtype=wp.float32), eta: wp.array(dtype=wp.float32),
        half: wp.array(dtype=wp.float32), err: wp.array(dtype=wp.float32), steps: wp.array(dtype=wp.int64),
        stride: wp.array(dtype=wp.int64), ulb: wp.array(dtype=wp.float32), ueta: wp.array(dtype=wp.float32),
        usteps: wp.array(dtype=wp.int32), h: wp.float32,
        avoid: wp.array(dtype=wp.float32), na: int,
        Zr: wp.array(dtype=wp.uint32), Z: wp.array(dtype=wp.uint32), changed: wp.array(dtype=wp.int32),
        rank: wp.array(dtype=wp.int16), use_rank: int, nthreads: wp.int64,
    ):  # fmt: skip
        """Thread per cell (grid-stride): does some input keep every post cell in ``Zr``? Membership bits of ``Z``
        are set with an atomic OR (``Z`` starts as ``Zr`` in the standard iteration and empty in pFaces's)."""
        cell = wp.int64(wp.tid())
        k = kbuf[0]
        while cell < n:
            inZ = bit(Zr, cell)
            skip = wp.int32(0)
            if mode == 0 and inZ == 1:
                skip = wp.int32(1)
            x = centre(cell, lb, eta, steps)
            if skip == 0 and in_rects(x, avoid, na) == 1:
                skip = wp.int32(1)
            found = wp.int32(0)
            if skip == 0:
                r = vecD()
                for d in range(D):
                    r[d] = half[d] + err[d]
                for ui in range(U):
                    u = vecM()
                    rem = ui
                    for m in range(M):
                        kk = rem % usteps[m]
                        rem = rem // usteps[m]
                        u[m] = ulb[m] + wp.float32(kk) * ueta[m]
                    if wp.static(post_ode):
                        xx = rk4(x, u, h, 0)
                    else:
                        xx = post(x, u)
                    if wp.static(growth_ode):
                        rr = rk4(r, u, h, 1)
                    else:
                        rr = growth(r, u)
                    ok = wp.int32(1)
                    klo = wp.vector(length=D, dtype=wp.int64)
                    kln = wp.vector(length=D, dtype=wp.int64)
                    vol = wp.int64(1)
                    for d in range(D):
                        clo = (xx[d] - rr[d]) - err[d]
                        chi = (xx[d] + rr[d]) + err[d]
                        if clo < lb[d] or clo > ub[d] or chi < lb[d] or chi > ub[d]:
                            ok = wp.int32(0)
                        a = wp.int64(wp.floor(((clo - lb[d]) + half[d]) / eta[d]))
                        z = wp.int64(wp.floor(((chi - lb[d]) + half[d]) / eta[d]))
                        a = wp.clamp(a, wp.int64(0), steps[d] - wp.int64(1))
                        z = wp.clamp(z, wp.int64(0), steps[d] - wp.int64(1))
                        klo[d] = a
                        kln[d] = z - a + wp.int64(1)
                        vol = vol * kln[d]
                    if ok == 1:
                        allin = wp.int32(1)
                        i = wp.int64(0)
                        while i < vol:
                            rem2 = i
                            y = wp.int64(0)
                            for d in range(D):
                                o = rem2 % kln[d]
                                rem2 = rem2 // kln[d]
                                y = y + (klo[d] + o) * stride[d]
                            if bit(Zr, y) == 0:
                                allin = wp.int32(0)
                                break
                            i = i + wp.int64(1)
                        if allin == 1:
                            found = wp.int32(1)
                            break
            if found == 1:
                if mode != 0 or inZ == 0:
                    wp.atomic_or(Z, wp.int32(cell // wp.int64(32)), wp.uint32(1) << wp.uint32(cell % wp.int64(32)))
                if inZ == 0:
                    wp.atomic_add(changed, 0, 1)
                    if use_rank == 1:
                        if rank[cell] == wp.int16(RANK16_INF):
                            rank[cell] = wp.int16(k)
            elif mode != 0 and inZ == 1:
                wp.atomic_add(changed, 0, 1)  # left the set (pFaces's iteration)
            cell = cell + nthreads

    @wp.kernel
    def finish(kbuf: wp.array(dtype=wp.int32), changed: wp.array(dtype=wp.int32), last: wp.array(dtype=wp.int32),
               cond: wp.array(dtype=wp.int32), max_iter: int):  # fmt: skip
        k = kbuf[0]
        go = wp.int32(0)
        if changed[0] > 0:
            last[0] = k
            if k < max_iter:
                go = wp.int32(1)
        kbuf[0] = k + 1
        changed[0] = 0
        cond[0] = go

    return init, step, finish


def reach_light(grid: Grid, ugrid: Grid, post, growth, tau: float, targets: list, avoids: list, err=None,
                nint: int = 5, post_ode: bool = True, growth_ode: bool = False, sticky: bool = True,
                ranks: bool = True, max_iter: int = 100_000, device="cuda") -> dict:  # fmt: skip
    """Reach-avoid on the full grid without stored posts. Returns ``{"winning": (n,) bool on the host or a bit tensor,
    "bits": (words,) uint32 device tensor, "rank": (n,) int16 or None, "iterations", "cells", "memory_B"}``."""
    dev = torch.device(device)
    D, M = grid.D, ugrid.D
    n, U = grid.n, ugrid.n
    words = (n + 31) // 32
    f32 = lambda v: torch.tensor(np.asarray(v, dtype=np.float32).reshape(-1), device=dev)  # noqa: E731
    i64 = lambda v: torch.tensor(np.asarray(v, dtype=np.int64), device=dev)  # noqa: E731
    err_np = np.asarray(err if err is not None else [0.0] * D, dtype=np.float32)
    half = np.asarray(grid.eta, dtype=np.float32) / np.float32(2)
    rects = lambda rs: f32([[*lo, *hi] for lo, hi in rs]) if rs else torch.zeros(1, device=dev)  # noqa: E731
    tgt, avd = rects(targets), rects(avoids)
    Z = torch.zeros(words, dtype=torch.int32, device=dev)
    Zr = torch.zeros(words, dtype=torch.int32, device=dev)
    use_rank = 1 if ranks else 0
    rank = torch.empty(n if ranks else 1, dtype=torch.int16, device=dev)
    counters = torch.zeros(4, dtype=torch.int32, device=dev)  # k, changed, last, cond
    counters[0], counters[3] = 1, 1
    w = wp.from_torch
    wZ = wp.array(ptr=Z.data_ptr(), dtype=wp.uint32, shape=(words,), device=str(dev))
    wZr = wp.array(ptr=Zr.data_ptr(), dtype=wp.uint32, shape=(words,), device=str(dev))
    wk, wch, wlast, wcond = (w(counters[i : i + 1]) for i in range(4))
    init, step, finish = _kernels(D, M, post, growth, nint, post_ode, growth_ode)
    h = float(np.float32(tau) / np.float32(nint))
    args = [w(f32(grid.lb)), w(f32(grid.ub)), w(f32(grid.eta)), w(f32(half)), w(f32(err_np)),
            w(i64(grid.steps)), w(i64(grid.strides)), w(f32(ugrid.lb)), w(f32(ugrid.eta)),
            w(torch.tensor(ugrid.steps, dtype=torch.int32, device=dev)), h]  # fmt: skip
    wavd, wtgt, wrank = w(avd), w(tgt), w(rank)
    mode = MODE_REACH if sticky else MODE_REACH_PFACES
    side = torch.cuda.Stream(device=dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side), wp.ScopedStream(wp.stream_from_torch(side)):
        wp.launch(init, dim=words, inputs=[n, args[0], args[2], args[5], wtgt, len(targets), wavd, len(avoids), wZ,
                                           wrank, use_rank], device=str(dev))  # fmt: skip

        nthreads = min(n, 1 << 28)

        def body():
            wp.copy(wZr, wZ)
            if mode != MODE_REACH:
                wZ.zero_()
            wp.launch(step, dim=nthreads, inputs=[n, U, mode, wk, *args, wavd, len(avoids), wZr, wZ, wch, wrank,
                                                  use_rank, nthreads], device=str(dev))  # fmt: skip
            wp.launch(finish, dim=1, inputs=[wk, wch, wlast, wcond, max_iter], device=str(dev))

        if os.environ.get("HERMES_WARP_GRAPH", "1") != "0":
            with wp.ScopedCapture(device=str(dev)) as cap:
                wp.capture_while(wcond, body)
            wp.capture_launch(cap.graph)
        else:
            wp.capture_while(wcond, body)
    torch.cuda.current_stream(dev).wait_stream(side)
    torch.cuda.synchronize(dev)
    if not sticky and ranks:  # cells that left the set in pFaces's iteration
        win = unpack(Z, n)
        rank[~win] = RANK16_INF
    return {"bits": Z, "rank": rank if ranks else None, "iterations": int(counters[2].item()) + 1, "cells": n,
            "memory_B": 2 * words * 4 + (2 * n if ranks else 0)}  # fmt: skip


def unpack(bits: torch.Tensor, n: int) -> torch.Tensor:
    """``(n,) bool`` from a bit tensor (bit ``b`` of word ``w`` = cell ``32w + b``) — for grids that fit as bytes."""
    shifts = torch.arange(32, device=bits.device, dtype=torch.int32)
    out = ((bits[:, None] >> shifts) & 1).bool().reshape(-1)
    return out[:n]


def popcount(bits: torch.Tensor, chunk: int = 1 << 22) -> int:
    """Number of set bits (cells in the set): SWAR popcount of each 32-bit word, in chunks (no unpacking)."""
    total = 0
    for i in range(0, bits.numel(), chunk):
        w = bits[i : i + chunk].to(torch.int64) & 0xFFFFFFFF
        w = w - ((w >> 1) & 0x55555555)
        w = (w & 0x33333333) + ((w >> 2) & 0x33333333)
        w = (w + (w >> 4)) & 0x0F0F0F0F
        total += int((((w * 0x01010101) & 0xFFFFFFFF) >> 24).sum())
    return total
