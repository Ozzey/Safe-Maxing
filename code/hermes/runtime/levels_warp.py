"""The admissible-box test (``AxisEngine.levels_bank`` / ``rank_bank``) as fused NVIDIA Warp kernels (D17 §6): one
thread per (query, input box) over a padded rank bank on the GPU — no Python loop over the successor window, no host
sync. The same operations in float64 as the PyTorch reference (``synth.axis``; the floor / ceil margins ``eps`` keep
the verdicts robust to contraction into fused multiply-adds); decisions equal it on random and boundary states
(``rl/tests/test_admissible.py``). Without Warp (or on the CPU) ``rl.admissible`` uses the reference.
"""

from __future__ import annotations

import torch

try:
    import warp as wp

    wp.config.quiet = True
    wp.init()
    available = True
except Exception:  # noqa: BLE001 - optional accelerator
    available = False

if available:

    @wp.func
    def _sweep(v: wp.float64, a: wp.float64, dt: wp.float64, lower: int) -> wp.float64:
        end = v * dt + wp.float64(0.5) * a * dt * dt
        ts = wp.float64(0.0)
        if a != wp.float64(0.0):
            ts = -v / a
        inside = ts > wp.float64(0.0) and ts < dt
        mid = wp.float64(0.0)
        if inside:
            mid = v * ts + wp.float64(0.5) * a * ts * ts
        if lower == 1:
            return wp.min(wp.min(wp.float64(0.0), end), mid)
        return wp.max(wp.max(wp.float64(0.0), end), mid)

    @wp.kernel
    def _levels(
        R: wp.array3d(dtype=wp.int16),
        S: wp.array2d(dtype=wp.uint8),
        lo: wp.array(dtype=wp.float64),
        idx: wp.array(dtype=wp.int64),
        P: wp.array(dtype=wp.float64),
        V: wp.array(dtype=wp.float64),
        bound: wp.array(dtype=wp.int32),
        a_lo: wp.array(dtype=wp.float64),
        a_hi: wp.array(dtype=wp.float64),
        dt: wp.float64,
        eta: wp.float64,
        eta_v: wp.float64,
        w_p: wp.float64,
        w_v: wp.float64,
        v0: wp.float64,
        eps: wp.float64,
        out: wp.array2d(dtype=wp.uint8),
    ):
        q, l = wp.tid()
        m = idx[q]
        n = R.shape[1]
        nv = R.shape[2]
        p = P[q] - lo[m]
        v = V[q]
        half = wp.float64(0.5)
        kp_lo = wp.int32(wp.floor((p + v * dt + half * a_lo[l] * dt * dt - w_p) / eta - eps))
        kp_hi = wp.int32(wp.ceil((p + v * dt + half * a_hi[l] * dt * dt + w_p) / eta + eps)) - 1
        kv_lo = wp.int32(wp.floor((v + a_lo[l] * dt - w_v - v0) / eta_v - eps))
        kv_hi = wp.int32(wp.ceil((v + a_hi[l] * dt + w_v - v0) / eta_v + eps)) - 1
        ks_lo = wp.int32(wp.floor((p + _sweep(v, a_lo[l], dt, 1) - w_p) / eta - eps))
        ks_hi = wp.int32(wp.ceil((p + _sweep(v, a_hi[l], dt, 0) + w_p) / eta + eps)) - 1
        ok = kp_lo >= 0 and kp_hi < n and kv_lo >= 0 and kv_hi < nv and ks_lo >= 0 and ks_hi < n
        if not ok:
            out[q, l] = wp.uint8(0)
            return
        worst = wp.int32(-1)
        for ip in range(kp_lo, kp_hi + 1):
            for iv in range(kv_lo, kv_hi + 1):
                worst = wp.max(worst, wp.int32(R[m, ip, iv]))
        bad = int(0)  # noqa: UP018 - Warp: a dynamic (mutable) loop variable
        for i in range(ks_lo, ks_hi + 1):
            if S[m, i] == wp.uint8(0):
                bad = 1
        if worst <= bound[q] and bad == 0:
            out[q, l] = wp.uint8(1)
        else:
            out[q, l] = wp.uint8(0)

    @wp.kernel
    def _rank_dense(
        R: wp.array3d(dtype=wp.int16),
        lo: wp.array(dtype=wp.float64),
        kind: wp.array(dtype=wp.int64),
        slot: wp.array(dtype=wp.int64),
        P: wp.array(dtype=wp.float64),
        V: wp.array(dtype=wp.float64),
        axes: wp.array(dtype=wp.int32),
        kid: wp.int64,
        eta: wp.float64,
        eta_v: wp.float64,
        v0: wp.float64,
        out: wp.array(dtype=wp.int32),
        DA: wp.int64,
    ):
        q, a = wp.tid()
        i = wp.int64(q) * DA + wp.int64(axes[a])
        if kind[i] != kid:
            return
        m = slot[i]
        n = R.shape[1]
        nv = R.shape[2]
        ip = wp.int32(wp.floor((P[i] - lo[m]) / eta))
        iv = wp.int32(wp.floor((V[i] - v0) / eta_v))
        if ip >= 0 and ip < n and iv >= 0 and iv < nv:
            out[i] = wp.int32(R[m, ip, iv])
        else:
            out[i] = wp.int32(32767)

    @wp.kernel
    def _levels_dense(
        R: wp.array3d(dtype=wp.int16),
        S: wp.array2d(dtype=wp.uint8),
        lo: wp.array(dtype=wp.float64),
        kind: wp.array(dtype=wp.int64),
        slot: wp.array(dtype=wp.int64),
        P: wp.array(dtype=wp.float64),
        V: wp.array(dtype=wp.float64),
        bound: wp.array(dtype=wp.int32),
        axes: wp.array(dtype=wp.int32),
        kid: wp.int64,
        a_lo: wp.array(dtype=wp.float64),
        a_hi: wp.array(dtype=wp.float64),
        dt: wp.float64,
        eta: wp.float64,
        eta_v: wp.float64,
        w_p: wp.float64,
        w_v: wp.float64,
        v0: wp.float64,
        eps: wp.float64,
        out: wp.array2d(dtype=wp.uint8),
        DA: wp.int64,
    ):
        q, a, l = wp.tid()
        i = wp.int64(q) * DA + wp.int64(axes[a])
        if kind[i] != kid:
            return
        m = slot[i]
        n = R.shape[1]
        nv = R.shape[2]
        p = P[i] - lo[m]
        v = V[i]
        half = wp.float64(0.5)
        kp_lo = wp.int32(wp.floor((p + v * dt + half * a_lo[l] * dt * dt - w_p) / eta - eps))
        kp_hi = wp.int32(wp.ceil((p + v * dt + half * a_hi[l] * dt * dt + w_p) / eta + eps)) - 1
        kv_lo = wp.int32(wp.floor((v + a_lo[l] * dt - w_v - v0) / eta_v - eps))
        kv_hi = wp.int32(wp.ceil((v + a_hi[l] * dt + w_v - v0) / eta_v + eps)) - 1
        ks_lo = wp.int32(wp.floor((p + _sweep(v, a_lo[l], dt, 1) - w_p) / eta - eps))
        ks_hi = wp.int32(wp.ceil((p + _sweep(v, a_hi[l], dt, 0) + w_p) / eta + eps)) - 1
        ok = kp_lo >= 0 and kp_hi < n and kv_lo >= 0 and kv_hi < nv and ks_lo >= 0 and ks_hi < n
        if not ok:
            return
        worst = wp.int32(-1)
        for ip in range(kp_lo, kp_hi + 1):
            for iv in range(kv_lo, kv_hi + 1):
                worst = wp.max(worst, wp.int32(R[m, ip, iv]))
        bad = int(0)  # noqa: UP018 - Warp: a dynamic (mutable) loop variable
        for k in range(ks_lo, ks_hi + 1):
            if S[m, k] == wp.uint8(0):
                bad = 1
        if worst <= bound[i] and bad == 0:
            out[i, l] = wp.uint8(1)


_CONST: dict = {}
"""Per (engine, axes, device) the launch constants on the device (built once: no host-to-device copy per call)."""


def _consts(eng, axes: list, device) -> tuple:
    key = (id(eng), tuple(axes), str(device))
    if key not in _CONST:
        ax = torch.tensor(axes, dtype=torch.int32, device=device)
        a_lo = (eng.levels - eng.half).to(device=device, dtype=torch.float64).contiguous()
        a_hi = (eng.levels + eng.half).to(device=device, dtype=torch.float64).contiguous()
        _CONST[key] = (eng, wp.from_torch(ax), wp.from_torch(a_lo), wp.from_torch(a_hi), ax, a_lo, a_hi)
    return _CONST[key][1:4]


@torch.compiler.disable  # a Warp launch: a clean break for torch.compile (no tracing into Warp)
def dense(eng, bank: tuple, kid: int, axes: list, kind, slot, p, v, bound, out, eps: float = 1e-9,
          DA: int = 6) -> None:  # fmt: skip
    """In place over ``(…, DA)`` per-axis queries (flattened ``kind``, ``slot``, ``p``, ``v``, ``bound``; ``DA`` axes
    per query): for the queries of kind ``kid`` on ``axes``, the cell's rank into ``out`` (``bound`` None,
    ``out (Q·DA,)`` int32) or the admissible boxes into ``out (Q·DA, L)`` uint8 (zero-initialised by the caller). Other
    queries are left untouched."""
    R, S, lo = bank
    Q = kind.shape[0] // DA
    if Q == 0:
        return
    k = eng.kind
    dev = str(R.device)
    ax, a_lo, a_hi = _consts(eng, axes, R.device)
    f = wp.from_torch
    if bound is None:
        wp.launch(_rank_dense, dim=(Q, len(axes)), device=dev,
                  inputs=[f(R), f(lo), f(kind), f(slot), f(p), f(v), ax, kid, k.eta, k.eta_v, k.v0,
                          f(out), DA])  # fmt: skip
        return
    wp.launch(_levels_dense, dim=(Q, len(axes), eng.L), device=dev,
              inputs=[f(R), f(S), f(lo), f(kind), f(slot), f(p), f(v), f(bound), ax, kid, a_lo, a_hi, k.dt,
                      k.eta, k.eta_v, k.w_p, k.w_v, k.v0, eps, f(out), DA])  # fmt: skip


@torch.compiler.disable  # a Warp launch: a clean break for torch.compile (no tracing into Warp)
def levels_bank(eng, R: torch.Tensor, S: torch.Tensor, lo: torch.Tensor, idx, p, v, bound, eps: float = 1e-9):
    """``AxisEngine.levels_bank`` on CUDA tensors: ``(Q, L)`` bool."""
    Q, L = idx.shape[0], eng.L
    out = torch.zeros(Q, L, dtype=torch.uint8, device=R.device)
    if Q == 0:
        return out.bool()
    k = eng.kind
    c = lambda t, dt: t.contiguous().to(dt)  # noqa: E731
    a_lo, a_hi = (eng.levels - eng.half).to(R.device), (eng.levels + eng.half).to(R.device)
    wp.launch(_levels, dim=(Q, L), device=str(R.device),
              inputs=[wp.from_torch(c(R, torch.int16)), wp.from_torch(c(S, torch.uint8)),
                      wp.from_torch(c(lo, torch.float64)), wp.from_torch(c(idx, torch.int64)),
                      wp.from_torch(c(p, torch.float64)), wp.from_torch(c(v, torch.float64)),
                      wp.from_torch(c(bound, torch.int32)), wp.from_torch(c(a_lo, torch.float64)),
                      wp.from_torch(c(a_hi, torch.float64)), k.dt, k.eta, k.eta_v, k.w_p, k.w_v, k.v0, eps,
                      wp.from_torch(out)])  # fmt: skip
    return out.bool()
