"""Formal checks of the per-axis abstraction in exact rational arithmetic (``docs/reference/soundness.md``).

Every float the engine uses (grid widths, the velocity origin, input box centres and half-width, the tube,
``Δ``) is read as the exact rational it denotes, and the continuous sets of the model

    p⁺ = p + vΔ + ½uΔ² + w_p,  v⁺ = v + uΔ + w_v,  |w_p(t)| ≤ W_p (t ∈ [0, Δ]),  |w_v| ≤ W_v,  u ∈ [a_l − h, a_l + h]

are computed exactly with ``fractions.Fraction`` — no rounding argument is needed:

- ``check_tables(kind)``: for every velocity cell and input box, the integer windows of ``AxisTables`` (successor
  positions relative to the start cell, successor velocity cells, positions swept during the decision) contain the
  cells the exact continuous sets meet, and an input marked "stays on the velocity grid" does.
- ``check_levels(engine, S, rank, lo, p, v, bound, adm)``: at given continuous states, every input box the runtime test
  reports admissible has its exact successor set inside cells of rank ≤ ``bound`` and its exact swept positions in
  safe cells — the runtime ``A(x)`` is sound at the measured state, not only at cell level.

Cells are half-open in the quantizer's convention: position cell ``k`` of a grid starting at ``lo`` is
``[lo + kη, lo + (k+1)η)``, velocity cell ``j`` is ``[v₀ + jη_v, v₀ + (j+1)η_v)``.
"""

from __future__ import annotations

import math
from fractions import Fraction as Q

import torch

from .abstraction import AxisTables
from .axis import RANK_INF, AxisEngine, AxisKind


def _floor(x: Q) -> int:
    return math.floor(x)


def _ceil(x: Q) -> int:
    return math.ceil(x)


def _sweep(v: Q, a: Q, dt: Q, lower: bool) -> Q:
    """Exact ``min`` / ``max`` over ``t ∈ [0, Δ]`` of ``v t + a t² / 2``."""
    cands = [Q(0), v * dt + a * dt * dt / 2]
    if a != 0:
        t = -v / a
        if 0 < t < dt:
            cands.append(v * t + a * t * t / 2)
    return min(cands) if lower else max(cands)


def check_tables(kind: AxisKind) -> dict:
    """Exact containment of the continuous successor / swept sets in the tables, per (velocity cell, input box).
    Returns counts; passes iff every ``bad_*`` is 0."""
    t = AxisTables.build(kind.axis(), kind.dt)
    a_c, h = kind.lattice
    eta, eta_v, dt = Q(kind.eta), Q(kind.eta_v), Q(kind.dt)
    v0, Wp, Wv = Q(kind.v0), Q(kind.w_p), Q(kind.w_v)
    h = Q(h)
    nv = kind.nv
    pl, ph, vl, vh, ok, sl, sh = (x.tolist() for x in (t.p_lo, t.p_hi, t.v_lo, t.v_hi, t.v_ok, t.s_lo, t.s_hi))
    bad_p = bad_v = bad_s = bad_ok = checked = 0
    for iv in range(nv):
        v_lo, v_hi = v0 + iv * eta_v, v0 + (iv + 1) * eta_v
        for ia, ac in enumerate(a_c):
            a_lo, a_hi = Q(ac) - h, Q(ac) + h
            # successor velocity cells: v' ∈ [v_lo + a_lo Δ − W_v, v_hi + a_hi Δ + W_v] (v_hi is an open end, but the
            # supremum is approached: use the closed hull, conservative)
            jmin = _floor((v_lo + a_lo * dt - Wv - v0) / eta_v)
            jmax = _floor((v_hi + a_hi * dt + Wv - v0) / eta_v)
            on_grid = jmin >= 0 and jmax <= nv - 1
            if ok[iv][ia]:
                checked += 1
                bad_ok += 0 if on_grid else 1
                bad_v += 0 if (vl[iv][ia] <= jmin and vh[iv][ia] >= jmax) else 1
                # successor position offsets: floor(f + δ), f ∈ [0, 1), δ ∈ [δmin, δmax]
                dmin = (v_lo * dt + a_lo * dt * dt / 2 - Wp) / eta
                dmax = (v_hi * dt + a_hi * dt * dt / 2 + Wp) / eta
                bad_p += 0 if (pl[iv][ia] <= _floor(dmin) and ph[iv][ia] >= _ceil(dmax)) else 1
                # swept positions: offsets of min / max over the decision (monotone in v and a for t ≥ 0)
                smin = (_sweep(v_lo, a_lo, dt, True) - Wp) / eta
                smax = (_sweep(v_hi, a_hi, dt, False) + Wp) / eta
                bad_s += 0 if (sl[iv][ia] <= _floor(smin) and sh[iv][ia] >= _ceil(smax)) else 1
    return {"pairs": checked, "bad_p": bad_p, "bad_v": bad_v, "bad_s": bad_s, "bad_on_grid": bad_ok}


def check_levels(engine: AxisEngine, S: torch.Tensor, rank: torch.Tensor, lo: float, p: torch.Tensor,
                 v: torch.Tensor, bound: torch.Tensor, adm: torch.Tensor) -> dict:  # fmt: skip
    """Exact soundness of the runtime test at continuous states ``p, v (N,)`` for the boxes ``adm (N, L)`` it admitted:
    successors of every input in the box under every disturbance lie on the grid in cells of rank ≤ ``bound``, and
    every position swept during the decision lies in a safe cell. Returns counts; passes iff ``bad == 0``."""
    k = engine.kind
    eta, eta_v, dt = Q(k.eta), Q(k.eta_v), Q(k.dt)
    v0, Wp, Wv, lo_q = Q(k.v0), Q(k.w_p), Q(k.w_v), Q(lo)
    a_c, h = k.lattice
    h = Q(h)
    Sl = S.cpu().bool().tolist()
    R = rank.cpu().to(torch.int64)
    n, nv = R.shape
    bad = boxes = 0
    for i in range(p.shape[0]):
        pq, vq, b = Q(float(p[i])), Q(float(v[i])), int(bound[i])
        for ia in adm[i].nonzero().flatten().tolist():
            boxes += 1
            a_lo, a_hi = Q(a_c[ia]) - h, Q(a_c[ia]) + h
            ip0 = _floor((pq - lo_q + vq * dt + a_lo * dt * dt / 2 - Wp) / eta)
            ip1 = _floor((pq - lo_q + vq * dt + a_hi * dt * dt / 2 + Wp) / eta)
            jv0 = _floor((vq + a_lo * dt - Wv - v0) / eta_v)
            jv1 = _floor((vq + a_hi * dt + Wv - v0) / eta_v)
            s0 = _floor((pq - lo_q + _sweep(vq, a_lo, dt, True) - Wp) / eta)
            s1 = _floor((pq - lo_q + _sweep(vq, a_hi, dt, False) + Wp) / eta)
            good = 0 <= ip0 and ip1 < n and 0 <= jv0 and jv1 < nv and 0 <= s0 and s1 < n
            if good:
                good = int(R[ip0 : ip1 + 1, jv0 : jv1 + 1].max()) <= b and all(Sl[s0 : s1 + 1])
            bad += 0 if good else 1
    return {"states": int(p.shape[0]), "boxes": boxes, "bad": bad}


def charts_exact(charts) -> tuple[bool, int]:
    """Formal guarantees need charts that map the measured state to the axes without approximation (``exact``):
    ``(all exact, number of inexact charts)``."""
    bad = sum(0 if getattr(c, "exact", False) else 1 for c in charts)
    return bad == 0, bad


__all__ = ["check_tables", "check_levels", "charts_exact", "RANK_INF"]
