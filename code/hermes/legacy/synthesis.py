"""The safety fixpoint of one double-integrator factor on the GPU (design doc §5.1, §6).

State cells ``x = (p-cells, v-cells)`` of a ``Quantizer`` with ``D`` axes, a boolean **safe-position** mask ``S``
over the position cells (the avoid set's complement inside the built region; outside the grid is unexplored =
unsafe), and the per-axis input boxes. An input combination ``a = (a_1..a_D)`` is admissible at ``x`` iff

1. every successor cell (the product over axes of ``AxisTables`` ranges) lies in the current winning set ``W``, and
2. every position cell swept during the decision lies in ``S``.

``W`` is the greatest fixpoint ``W = S×V ∩ {x : ∃a admissible}``. Because the successor and swept ranges of axis
``i`` depend only on that axis's velocity cell and input, both tests are separable windowed ANDs: they are computed
axis by axis (``_pass_w``, ``_pass_s``), nested over the inputs, for all cells at once — no transition is stored and
the cost of one sweep is linear in the number of cells. The result is exact for the abstraction (no rounding beyond
``AxisTables``'); ``verify`` re-checks it with an independent prefix-sum implementation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from ..abstraction import AxisTables, Quantizer


def _shift(x: torch.Tensor, dim: int, d: int) -> torch.Tensor:
    """``y[i] = x[i + d]`` along ``dim``, ``False`` outside."""
    n = x.shape[dim]
    y = torch.zeros_like(x)
    if abs(d) >= n:
        return y
    if d >= 0:
        y.narrow(dim, 0, n - d).copy_(x.narrow(dim, d, n - d))
    else:
        y.narrow(dim, -d, n + d).copy_(x.narrow(dim, 0, n + d))
    return y


def _window_and(x: torch.Tensor, dim: int, lo: int, hi: int) -> torch.Tensor:
    """``y[i] = AND_{d ∈ [lo, hi]} x[i + d]`` (``False`` where the window leaves the grid)."""
    y = _shift(x, dim, lo)
    for d in range(lo + 1, hi + 1):
        y &= _shift(x, dim, d)
    return y


@dataclass
class Result:
    W: torch.Tensor
    """``(n_1..n_D, nv_1..nv_D)`` bool: the winning set."""
    iterations: int
    seconds: float
    history: list[int] = field(default_factory=list)
    """``|W|`` after every sweep."""


class Synthesis:
    """Safety fixpoint of one factor. ``S``: ``(n_1..n_D)`` bool safe-position mask."""

    def __init__(self, quantizer: Quantizer, dt: float, S: torch.Tensor, W0: torch.Tensor | None = None):
        """``W0``: optional ``(shape)`` bool state constraint (e.g. a speed bound inside a contact zone); the fixpoint
        starts from ``S × V ∩ W0``."""
        self.q = quantizer
        self.D = quantizer.D
        self.dt = dt
        self.S = S.bool()
        self.W0 = None if W0 is None else W0.bool()
        self.device = S.device
        self.tabs = [AxisTables.build(ax, dt) for ax in quantizer.axes]
        self._tab_list = [{k: getattr(t, k).tolist() for k in vars(t)} for t in self.tabs]

    # ------------------------------------------------------------------------------------------ passes
    def _pass_w(self, T: torch.Tensor, i: int, ia: int) -> torch.Tensor:
        """Axis ``i`` of test 1 for input ``ia``: ``out[.., ip, .., iv, ..] = AND`` of ``T`` over the successor
        positions and velocities of axis ``i``."""
        t = self._tab_list[i]
        dp, dv = i, self.D + i
        out = torch.zeros_like(T)
        for iv in range(self.q.axes[i].nv):
            if not t["v_ok"][iv][ia]:
                continue
            vl, vh = t["v_lo"][iv][ia], t["v_hi"][iv][ia]
            tv = T.narrow(dv, vl, vh - vl + 1).all(dim=dv)
            out.select(dv, iv).copy_(_window_and(tv, dp, t["p_lo"][iv][ia], t["p_hi"][iv][ia]))
        return out

    def _pass_s(self, X: torch.Tensor, i: int, ia: int) -> torch.Tensor:
        """Axis ``i`` of test 2 for input ``ia``: appends the velocity dim of axis ``i`` (as the last dim)."""
        t = self._tab_list[i]
        outs = [_window_and(X, i, t["s_lo"][iv][ia], t["s_hi"][iv][ia]) for iv in range(self.q.axes[i].nv)]
        return torch.stack(outs, dim=-1)

    def _admissible_any(self, W: torch.Tensor, S_ok: list[torch.Tensor] | None = None) -> torch.Tensor:
        """``(shape)`` bool: some input combination is admissible (tests 1 and 2) w.r.t. ``W``."""
        acc = torch.zeros_like(W)
        D = self.D

        def rec(i: int, T: torch.Tensor, X: torch.Tensor, combo: tuple[int, ...]) -> None:
            if i == D:
                acc.__ior__(T & X)
                return
            for ia in range(len(self.q.axes[i].a)):
                rec(i + 1, self._pass_w(T, i, ia), self._pass_s(X, i, ia), combo + (ia,))

        rec(0, W, self.S, ())
        return acc

    # ------------------------------------------------------------------------------------------ fixpoint
    def run(self, max_iterations: int = 500, log: bool = False) -> Result:
        t0 = time.time()
        view = self.S.reshape(self.S.shape + (1,) * self.D)
        W = view.expand(self.q.shape).clone()
        if self.W0 is not None:
            W &= self.W0
        history = [int(W.sum())]
        it = 0
        for it in range(1, max_iterations + 1):
            W_new = W & self._admissible_any(W)
            n_new = int(W_new.sum())
            history.append(n_new)
            if log:
                print(f"[synth] sweep {it}: |W| = {n_new} ({time.time() - t0:.1f} s)", flush=True)
            if n_new == history[-2]:
                W = W_new
                break
            W = W_new
        return Result(W=W, iterations=it, seconds=time.time() - t0, history=history)


# ---------------------------------------------------------------------------------------------- prefix sums
def prefix_sum(x: torch.Tensor) -> torch.Tensor:
    """Zero-padded inclusive prefix sum over every dim (int32): ``P[i+1..] = Σ x[:i+1, ..]``."""
    p = torch.nn.functional.pad(x.to(torch.int32), [1, 0] * x.dim())
    for d in range(x.dim()):
        p = p.cumsum(d, dtype=torch.int32)
    return p


def box_count(P: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """``Σ x`` over the boxes ``[lo, hi]`` (inclusive cell indices, ``(..., k)`` each, ``k = P.dim()``) by
    inclusion–exclusion on the prefix sum ``P``; boxes must lie on the grid."""
    k = P.dim()
    flat = P.reshape(-1)
    strides = torch.tensor(P.stride(), device=P.device)
    total = torch.zeros(lo.shape[:-1], dtype=torch.int64, device=P.device)
    for corner in range(1 << k):
        bits = torch.tensor([(corner >> j) & 1 for j in range(k)], device=P.device)
        idx = torch.where(bits.bool(), hi + 1, lo)
        sign = -1 if (k - int(bits.sum())) % 2 else 1
        total += sign * flat[(idx * strides).sum(-1)].long()
    return total


def verify(result: Result, syn: Synthesis, samples: int = 200_000, seed: int = 0) -> dict:
    """The invariance test (design doc §6): for (a sample of) the cells of ``W``, (a) ``W ⊆ S × V``; (b) some input
    combination's successor box lies in ``W`` and its swept box in ``S`` — recomputed from ``AxisTables`` with
    prefix sums, independently of the windowed passes. Returns counts; the test passes iff both failure counts are 0."""
    W, S, q, D = result.W, syn.S, syn.q, syn.D
    dev = W.device
    cells = W.nonzero()
    n_total = cells.shape[0]
    if n_total == 0:
        return {"cells": 0, "checked": 0, "outside_S": 0, "blocking": 0}
    g = torch.Generator(device="cpu").manual_seed(seed)
    if n_total > samples:
        cells = cells[torch.randperm(n_total, generator=g)[:samples].to(dev)]
    outside = int((~S[tuple(cells[:, :D].T)]).sum())
    if syn.W0 is not None:
        outside += int((~syn.W0[tuple(cells.T)]).sum())
    PW, PS = prefix_sum(~W), prefix_sum(~S)
    shape = torch.tensor(q.shape, device=dev)
    ok_any = torch.zeros(cells.shape[0], dtype=torch.bool, device=dev)
    tabs = [{k: getattr(t, k).to(dev) for k in vars(t)} for t in syn.tabs]
    levels = [len(ax.a) for ax in q.axes]
    combos = torch.cartesian_prod(*[torch.arange(L, device=dev) for L in levels]).reshape(-1, D)
    for c in combos:
        lo_w, hi_w, lo_s, hi_s = [], [], [], []
        valid = torch.ones(cells.shape[0], dtype=torch.bool, device=dev)
        for i in range(D):
            ip, iv, ia = cells[:, i], cells[:, D + i], c[i]
            t = tabs[i]
            lo_w.append(ip + t["p_lo"][iv, ia])
            hi_w.append(ip + t["p_hi"][iv, ia])
            lo_s.append(ip + t["s_lo"][iv, ia])
            hi_s.append(ip + t["s_hi"][iv, ia])
            valid &= t["v_ok"][iv, ia]
        for i in range(D):
            lo_w.append(tabs[i]["v_lo"][cells[:, D + i], c[i]])
            hi_w.append(tabs[i]["v_hi"][cells[:, D + i], c[i]])
        lo_w, hi_w = torch.stack(lo_w, -1), torch.stack(hi_w, -1)
        lo_s, hi_s = torch.stack(lo_s, -1), torch.stack(hi_s, -1)
        valid &= (lo_w >= 0).all(-1) & (hi_w < shape).all(-1) & (lo_s >= 0).all(-1) & (hi_s < shape[:D]).all(-1)
        lo_w, hi_w = torch.minimum(lo_w.clamp(min=0), shape - 1), torch.minimum(hi_w.clamp(min=0), shape - 1)
        lo_s, hi_s = torch.minimum(lo_s.clamp(min=0), shape[:D] - 1), torch.minimum(hi_s.clamp(min=0), shape[:D] - 1)
        ok = valid & (box_count(PW, lo_w, hi_w) == 0) & (box_count(PS, lo_s, hi_s) == 0)
        ok_any |= ok
    return {"cells": n_total, "checked": int(cells.shape[0]), "outside_S": outside, "blocking": int((~ok_any).sum())}
