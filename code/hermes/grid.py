"""The general backend: a growth-bound abstraction on a full grid for any sampled system, and its fixpoints
(``docs/plans/2026-10-26-general-purpose-and-benchmark.md`` §2.2, §6; milestone R2.5).

Semantics are those of pFaces's ``gb_fp`` kernel (and SCOTS), reproduced so that winning domains compare cell for
cell (``docs/experiments/2026-10-26-pfaces-baseline.md`` §"What the kernel does"):

- A grid has ``steps_i = floor((ub_i − lb_i)/η_i) + 1`` cells per dimension, cell ``k`` centred at ``lb + k η``
  (float32 arithmetic), dimension 0 fastest in the flat index. A concrete value maps to ``floor((c − lb + η/2)/η)``.
- For every cell centre ``x`` and input ``u``: ``xx = post(x, u)`` (RK4, ``nint`` substeps of ``τ/nint``, or a closed
  form), ``r = η/2 + err``, ``rr = growth(r, u)`` (RK4 or closed form), rectangle ``[xx − rr − err, xx + rr + err]``.
  A rectangle with a corner outside ``[lb, ub]`` disqualifies the pair. All of it in float32, in the kernel's
  operation order (fused multiply-adds on the OpenCL side are the residual difference, measured, never assumed away).
- Reach (``target``, ``avoid``): ``Z₀ = T ∖ A``, ``Z_{k+1} = Z_k ∪ {x ∉ A : ∃u, cells(rect(x, u)) ⊆ Z_k}``; the
  **rank** of a cell is the iteration it enters. Safety (``safe``): ``Z_{k+1} = {x ∈ Z_k : ∃u, cells ⊆ Z_k}``.

What is HERMES's and not pFaces's: the test "every cell of the rectangle lies in ``Z``" is a window count over the
exclusive D-dimensional prefix sum of ``Z`` (``2^D`` gathers per pair, independent of the rectangle's size), posts
are stored as integer cell bounds, the rank map is kept (so ``A_prog``, the rank-decreasing inputs, exists), and
``certify`` rechecks a pair by enumerating its cells without the prefix sums. This module is the PyTorch reference;
the fused GPU kernel (R2.5) must equal it bit for bit.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

RANK_INF = 2**31 - 1
"""Rank of a cell outside the reach set (int32 max)."""

Dyn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""``(x (N, D) float32, u (N, M) float32) → (N, D) float32``: a post map or an ODE right-hand side."""


@dataclass(frozen=True)
class Grid:
    """A uniform grid: ``lb``, ``ub``, ``eta`` per dimension (pFaces ``states`` / ``inputs`` scopes)."""

    lb: tuple[float, ...]
    ub: tuple[float, ...]
    eta: tuple[float, ...]

    @property
    def D(self) -> int:
        return len(self.lb)

    @property
    def steps(self) -> tuple[int, ...]:
        """Cells per dimension, computed in float32 as the kernel manager does."""
        lb, ub, eta = (np.asarray(v, dtype=np.float32) for v in (self.lb, self.ub, self.eta))
        return tuple(int(math.floor(float(q))) + 1 for q in (ub - lb) / eta)

    @property
    def n(self) -> int:
        return int(np.prod(self.steps))

    @property
    def strides(self) -> tuple[int, ...]:
        """``first_cell_in_dim``: dimension 0 fastest."""
        s, out = 1, []
        for k in self.steps:
            out.append(s)
            s *= k
        return tuple(out)

    def indices(self, flat: torch.Tensor) -> torch.Tensor:
        """``(N,) int64`` flat indices → ``(N, D) int64`` per-dimension cell indices (dimension 0 fastest)."""
        out = torch.empty(flat.shape[0], self.D, dtype=torch.int64, device=flat.device)
        rem = flat
        for d, n in enumerate(self.steps):  # successive division: one (N,) temporary, not D
            out[:, d] = rem % n
            rem = rem // n
        return out

    def centres(self, device="cpu") -> torch.Tensor:
        """``(n, D) float32`` cell centres ``lb + k η`` in flat order."""
        k = self.indices(torch.arange(self.n, device=device)).to(torch.float32)
        lb = torch.tensor(self.lb, dtype=torch.float32, device=device)
        eta = torch.tensor(self.eta, dtype=torch.float32, device=device)
        return lb + k * eta

    def to_index(self, c: torch.Tensor) -> torch.Tensor:
        """``(..., D) float32`` concrete values → ``(..., D) int64`` cell indices, ``floor((c − lb + η/2)/η)``."""
        lb = torch.tensor(self.lb, dtype=torch.float32, device=c.device)
        eta = torch.tensor(self.eta, dtype=torch.float32, device=c.device)
        half = torch.tensor(np.asarray(self.eta, dtype=np.float32) / np.float32(2), device=c.device)
        return torch.floor(((c - lb) + half) / eta).to(torch.int64)

    def member(self, x: torch.Tensor, rects: list) -> torch.Tensor:
        """``(N,) bool``: the centre lies in some rectangle ``(lo, hi)`` (closed, float32 compare; pFaces
        ``is_x_in_any_set``)."""
        out = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
        for lo, hi in rects:
            lo_t = torch.tensor(lo, dtype=torch.float32, device=x.device)
            hi_t = torch.tensor(hi, dtype=torch.float32, device=x.device)
            out |= ((x >= lo_t) & (x <= hi_t)).all(1)
        return out


@dataclass(frozen=True)
class System:
    """The sampled system: post map and growth bound, each a closed form or an ODE right-hand side."""

    post: Dyn
    growth: Dyn
    tau: float
    post_ode: bool = True
    growth_ode: bool = False
    nint: int = 5
    """RK4 substeps (pFaces ``RK4_NINT``)."""


def rk4(f: Dyn, x: torch.Tensor, u: torch.Tensor, tau: float, nint: int) -> torch.Tensor:
    """pFaces's ``rk4OdeSolver`` in float32 with its operation order (``bin/kernels/rk4ode.cl``)."""
    h = torch.tensor(np.float32(tau) / np.float32(nint), dtype=torch.float32, device=x.device)
    h2 = h / 2
    h6 = h / 6
    xx = x
    for _ in range(nint):
        k0 = f(xx, u)
        k1 = f(xx + h2 * k0, u)
        k2 = f(xx + h2 * k1, u)
        k3 = f(xx + h * k2, u)
        xx = xx + h6 * (((k0 + 2 * k1) + 2 * k2) + k3)
    return xx


@dataclass
class Abstraction:
    """Posts of every (cell, input) pair as integer cell bounds."""

    grid: Grid
    ugrid: Grid
    lo: torch.Tensor
    """``(X, U, D) int32`` lower cell index of the post rectangle (clamped into the grid)."""
    hi: torch.Tensor
    """``(X, U, D) int32`` upper cell index (inclusive, clamped)."""
    valid: torch.Tensor
    """``(X, U) bool``: the concrete rectangle lies inside ``[lb, ub]`` (pairs that leave the domain never qualify)."""

    @property
    def device(self) -> torch.device:
        return self.lo.device

    @property
    def X(self) -> int:
        return self.lo.shape[0]

    @property
    def U(self) -> int:
        return self.lo.shape[1]


def abstract(grid: Grid, ugrid: Grid, sys: System, err: tuple[float, ...] | None = None, device="cpu",
             keep_rects: bool = False, cells: torch.Tensor | None = None):  # fmt: skip
    """Posts for all cells (or the flat indices ``cells``) × all inputs, one input at a time (``U`` is small; the cells
    are the batch). Returns an ``Abstraction`` (rows = the cells), with the float rectangles when ``keep_rects``."""
    dev = torch.device(device)
    D = grid.D
    err_np = np.asarray(err if err is not None else [0.0] * D, dtype=np.float32)
    if cells is None:
        x = grid.centres(dev)  # (X, D)
    else:
        k = grid.indices(cells.to(dev)).to(torch.float32)
        x = torch.tensor(grid.lb, dtype=torch.float32, device=dev) + k * torch.tensor(grid.eta, dtype=torch.float32,
                                                                                         device=dev)  # fmt: skip
    us = ugrid.centres(dev)  # (U, M)
    X, U = x.shape[0], us.shape[0]
    lb = torch.tensor(grid.lb, dtype=torch.float32, device=dev)
    ub = torch.tensor(grid.ub, dtype=torch.float32, device=dev)
    eta = np.asarray(grid.eta, dtype=np.float32)
    err_t = torch.tensor(err_np, device=dev)
    r0 = torch.tensor(eta / np.float32(2) + err_np, device=dev).expand(X, D)  # η/2 + err, float32
    steps = torch.tensor(grid.steps, device=dev)
    lo = torch.empty(X, U, D, dtype=torch.int32, device=dev)
    hi = torch.empty(X, U, D, dtype=torch.int32, device=dev)
    valid = torch.empty(X, U, dtype=torch.bool, device=dev)
    rects = (torch.empty(X, U, D, device=dev), torch.empty(X, U, D, device=dev)) if keep_rects else None
    with torch.no_grad():
        for j in range(U):
            u = us[j].expand(X, -1)
            xx = rk4(sys.post, x, u, sys.tau, sys.nint) if sys.post_ode else sys.post(x, u)
            rr = rk4(sys.growth, r0, u, sys.tau, sys.nint) if sys.growth_ode else sys.growth(r0, u)
            clo = (xx - rr) - err_t
            chi = (xx + rr) + err_t
            ok = ((clo >= lb) & (clo <= ub) & (chi >= lb) & (chi <= ub)).all(1)
            klo = grid.to_index(clo).clamp(min=torch.zeros_like(steps), max=steps - 1)
            khi = grid.to_index(chi).clamp(min=torch.zeros_like(steps), max=steps - 1)
            lo[:, j], hi[:, j], valid[:, j] = klo.to(torch.int32), khi.to(torch.int32), ok
            if rects is not None:
                rects[0][:, j], rects[1][:, j] = clo, chi
    ab = Abstraction(grid, ugrid, lo, hi, valid)
    return (ab, *rects) if keep_rects else ab


class _Window:
    """Window counts of a cell set over the post rectangles: ``count(x, u) = |cells(rect(x, u)) ∩ Z|`` via the
    exclusive D-dim prefix sum of ``Z`` and ``2^D`` corner gathers per pair. The corner indices are static across
    iterations and are precomputed when they fit ``index_budget`` bytes, else recomputed per corner."""

    def __init__(self, ab: Abstraction, index_budget: int = 4 << 30):
        self.ab = ab
        steps = ab.grid.steps
        self.shape = tuple(reversed(steps))  # C order: dimension 0 last (fastest)
        pst, s = [], 1
        for k in steps:
            pst.append(s)
            s *= k + 1
        self.pstride = pst  # strides of the padded prefix array, dimension 0 fastest
        D = ab.grid.D
        self.corners = [[(c >> d) & 1 for d in range(D)] for c in range(1 << D)]  # 1 = hi side (exclusive end)
        self.signs = torch.tensor([1 if sum(c) % 2 == D % 2 else -1 for c in self.corners], device=ab.device)
        self.vol = (ab.hi.to(torch.int64) - ab.lo.to(torch.int64) + 1).prod(-1)  # (X, U)
        self.idx = None
        if ab.X * ab.U * len(self.corners) * 8 <= index_budget:
            self.idx = torch.stack([self._corner(c) for c in self.corners], -1)  # (X, U, 2^D) int64

    def _corner(self, c: list[int]) -> torch.Tensor:
        lo, hi = self.ab.lo.to(torch.int64), self.ab.hi.to(torch.int64) + 1
        idx = torch.zeros(self.ab.X, self.ab.U, dtype=torch.int64, device=self.ab.device)
        for d, side in enumerate(c):
            idx += (hi[..., d] if side else lo[..., d]) * self.pstride[d]
        return idx

    def prefix(self, Z: torch.Tensor) -> torch.Tensor:
        P = Z.to(torch.int32).reshape(self.shape)
        for ax in range(P.dim()):
            P = P.cumsum(ax, dtype=torch.int32)
        return torch.nn.functional.pad(P, [1, 0] * P.dim()).reshape(-1)

    def count(self, Z: torch.Tensor) -> torch.Tensor:
        """``(X, U) int64`` cells of each rectangle that lie in ``Z``."""
        P = self.prefix(Z)
        if self.idx is not None:
            return (P[self.idx].to(torch.int64) * self.signs).sum(-1)
        cnt = torch.zeros(self.ab.X, self.ab.U, dtype=torch.int64, device=Z.device)
        for c, sg in zip(self.corners, self.signs.tolist()):
            term = P[self._corner(c)].to(torch.int64)
            cnt += term if sg > 0 else -term
        return cnt

    def inside(self, Z: torch.Tensor) -> torch.Tensor:
        """``(X, U) bool``: valid and every cell of the rectangle in ``Z``."""
        return self.ab.valid & (self.count(Z) == self.vol)


@dataclass
class ReachResult:
    rank: torch.Tensor
    """``(X,) int32`` iteration of entry; ``RANK_INF`` outside the winning domain."""
    admissible: torch.Tensor
    """``(X, U) bool``: every post cell in the winning domain (the maximally permissive controller, pFaces's 0x80)."""
    inside: torch.Tensor
    """``(X, U) bool``: the window test at the fixpoint before masking avoid cells (what ``certify`` rechecks)."""
    entry: torch.Tensor
    """``(X, U) bool``: inputs whose posts lay in ``Z_{rank(x)−1}`` (pFaces's saved controller bit; all inputs on
    target cells, as pFaces initialises them)."""
    iterations: int

    @property
    def winning(self) -> torch.Tensor:
        return self.rank < RANK_INF


def reach(ab: Abstraction, target: torch.Tensor, avoid: torch.Tensor, max_iter: int = 100_000,
          sticky: bool = True) -> ReachResult:  # fmt: skip
    """``μZ. (T ∖ A) ∪ {x ∉ A : ∃u, cells(rect(x, u)) ⊆ Z}`` with ranks (``sticky``: the standard least fixpoint).

    ``sticky=False`` reproduces pFaces's ``gb_fp`` iteration, ``Z_{k+1} = {x ∉ A : ∃u, cells ⊆ Z_k}`` from
    ``Z₀ = T ∖ A`` without the union: a target cell with no input that keeps its posts inside ``Z_k`` leaves the
    set, and cells that needed it follow, so the result is a subset of the standard domain (vehicle: 1 039 of 52 541
    cells, 2026-10-26). Ranks are first-entry iterations in both modes.
    """
    W = _Window(ab)
    Z = target & ~avoid
    rank = torch.full((ab.X,), RANK_INF, dtype=torch.int32, device=ab.device)
    rank[Z] = 0
    entry = torch.zeros(ab.X, ab.U, dtype=torch.bool, device=ab.device)
    entry[Z] = True
    k = 0
    with torch.no_grad():
        for k in range(1, max_iter + 1):
            ok = W.inside(Z)
            pre = ok.any(1) & ~avoid
            new = pre & ~Z
            Zn = (Z | pre) if sticky else pre
            if bool(torch.equal(Zn, Z)):
                break
            rank[new & (rank == RANK_INF)] = k
            entry[new] |= ok[new]
            Z = Zn
        inside = W.inside(Z)
    if not sticky:
        rank[~Z] = RANK_INF
    return ReachResult(rank, inside & ~avoid[:, None], inside, entry, k)


def invariant(ab: Abstraction, safe: torch.Tensor, avoid: torch.Tensor, max_iter: int = 100_000):
    """``νZ ⊆ S ∖ A. {x : ∃u, cells(rect(x, u)) ⊆ Z}``.

    Returns ``(Z (X,) bool, admissible (X, U) bool, iterations)``."""
    W = _Window(ab)
    Z = safe & ~avoid
    k = 0
    with torch.no_grad():
        for k in range(1, max_iter + 1):
            ok = W.inside(Z)
            Zn = Z & ok.any(1)
            if bool(torch.equal(Zn, Z)):
                break
            Z = Zn
        adm = W.inside(Z) & Z[:, None]
    return Z, adm, k


def certify(ab: Abstraction, Z: torch.Tensor, claimed: torch.Tensor, pairs: torch.Tensor) -> dict:
    """Recheck ``claimed[x, u] == (valid and every cell of rect(x, u) in Z)`` for the given ``(P, 2) int64`` pairs by
    enumerating the rectangle's cells (no prefix sums). Returns counts; passes iff ``bad == 0``."""
    grid = ab.grid
    st = torch.tensor(grid.strides, device=ab.device)
    bad = 0
    Zc = Z
    for x, u in pairs.tolist():
        if not bool(ab.valid[x, u]):
            inside = False
        else:
            lo, hi = ab.lo[x, u].tolist(), ab.hi[x, u].tolist()
            axes = [torch.arange(lo[d], hi[d] + 1, device=ab.device) for d in range(grid.D)]
            mesh = torch.cartesian_prod(*axes) if grid.D > 1 else axes[0][:, None]
            inside = bool(Zc[(mesh * st).sum(1)].all())
        bad += int(inside != bool(claimed[x, u]))
    return {"pairs": int(pairs.shape[0]), "bad": bad}


def certify_sampled(grid: Grid, ugrid: Grid, sys: System, winning, is_target, is_avoid, err=None, samples: int = 2000,
                    sticky: bool = True, seed: int = 0, device="cpu",
                    cells: torch.Tensor | None = None) -> dict:  # fmt: skip
    """Independent sampled check of a winning set too large to hold posts for (``hermes.grid_light``):
    ``winning(cells)``, ``is_target(cells)``, ``is_avoid(cells)`` answer for flat cell indices (``(S,) bool``). For each
    sampled cell the rectangles of every input are recomputed with this module's float32 reference and their cells
    enumerated:

    - soundness: a winning cell is not avoided, and (unless a target cell) has an input whose rectangle lies in the
      domain with every cell winning;
    - maximality (standard iteration only): a non-winning, non-avoided cell has no such input.

    Returns counts; passes iff ``bad_sound == bad_max == 0``."""
    g = torch.Generator().manual_seed(seed)
    if cells is None:  # uniform cells; pass ``cells`` to check chosen ones (e.g. samples of a small winning set)
        cells = torch.randint(0, grid.n, (samples,), generator=g, dtype=torch.int64)
    samples = int(cells.shape[0])
    ab = abstract(grid, ugrid, sys, err, device=device, cells=cells)
    win, tgt, avd = winning(cells), is_target(cells), is_avoid(cells)
    st = torch.tensor(grid.strides, device=ab.lo.device)
    bad_sound = bad_max = 0
    for i in range(samples):
        some = False
        for u in range(ab.U):
            if not bool(ab.valid[i, u]):
                continue
            lo, hi = ab.lo[i, u].tolist(), ab.hi[i, u].tolist()
            axes = [torch.arange(lo[d], hi[d] + 1, device=ab.lo.device) for d in range(grid.D)]
            mesh = torch.cartesian_prod(*axes) if grid.D > 1 else axes[0][:, None]
            if bool(winning((mesh * st).sum(1).cpu()).all()):
                some = True
                break
        if bool(win[i]):
            bad_sound += int(bool(avd[i]) or (not bool(tgt[i]) and not some))
        elif sticky and not bool(avd[i]):
            bad_max += int(some)
    return {"samples": samples, "winning_sampled": int(win.sum()), "bad_sound": bad_sound, "bad_max": bad_max}
