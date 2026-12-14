"""The abstraction of one double-integrator factor (design doc §2.4, §3, §4.1, §7.1.1).

A factor has ``D`` axes (3 for the hand's translation, 1 for one rotation axis or a part coordinate). Axis ``i`` has a
position grid ``[lo + k η, lo + (k+1) η]``, ``k < n``, a velocity grid of ``nv`` cells of width ``η_v`` centred on zero,
and an input lattice ``a_j`` whose points stand for the boxes ``[a_j − h, a_j + h]`` (so an admissible box certifies
every continuous input in it). The model per axis over one decision of ``dt`` seconds is

    p' = p + v dt + a dt²/2 + w_p,   v' = v + a dt + w_v,   |w_p| ≤ W_p, |w_v| ≤ W_v,

with the tube ``(W_p, W_v)`` a declared worst-case bound (R-D7); the position tube is the sup over the decision, so it
also bounds the swept positions between decisions. Every interval below is closed and rounded outward, so an index
range always covers the continuous set.

``Quantizer`` is the single map between continuous states and cells; ``AxisTables`` are the per-axis integer offsets
the fixpoint (``synthesis``) and the runtime (``shield``) share.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

_EPS = 1e-9


@dataclass(frozen=True)
class Axis:
    """One axis of a factor (SI units of the axis: m or rad)."""

    lo: float
    """Lower edge of the position grid."""
    n: int
    """Position cells."""
    eta: float
    """Position cell width."""
    nv: int
    """Velocity cells (odd, centred on 0)."""
    eta_v: float
    """Velocity cell width."""
    a: tuple[float, ...]
    """Input lattice (box centres)."""
    a_half: float
    """Half-width of an input box."""
    w_p: float
    """Position tube (sup over a decision)."""
    w_v: float
    """Velocity tube (end of a decision)."""

    @property
    def hi(self) -> float:
        return self.lo + self.n * self.eta

    @property
    def v0(self) -> float:
        """Lower edge of the velocity grid."""
        return -0.5 * self.nv * self.eta_v

    @property
    def v_max(self) -> float:
        return 0.5 * self.nv * self.eta_v

    def to_dict(self) -> dict:
        return asdict(self)


def _floor(x: torch.Tensor) -> torch.Tensor:
    return torch.floor(x - _EPS).long()


def _ceil(x: torch.Tensor) -> torch.Tensor:
    return torch.ceil(x + _EPS).long()


def sweep_extent(v: torch.Tensor, a: torch.Tensor, dt: float, lower: bool) -> torch.Tensor:
    """``min`` (``lower``) or ``max`` over ``t ∈ [0, dt]`` of ``v t + a t²/2`` (elementwise)."""
    end = v * dt + 0.5 * a * dt * dt
    t_star = torch.where(a != 0, -v / torch.where(a != 0, a, torch.ones_like(a)), torch.zeros_like(v))
    inside = (t_star > 0) & (t_star < dt)
    mid = torch.where(inside, v * t_star + 0.5 * a * t_star * t_star, torch.zeros_like(v))
    zero = torch.zeros_like(v)
    if lower:
        return torch.minimum(torch.minimum(zero, end), torch.where(inside, mid, zero))
    return torch.maximum(torch.maximum(zero, end), torch.where(inside, mid, zero))


@dataclass
class AxisTables:
    """Integer offsets of one axis, indexed ``[iv, ia]`` (velocity cell, input box).

    ``p_lo``, ``p_hi``: successor position cells relative to the start cell; ``v_lo``, ``v_hi``: successor velocity
    cells (absolute); ``v_ok``: the successor velocities stay on the grid; ``s_lo``, ``s_hi``: the positions swept
    during the decision, relative to the start cell.
    """

    p_lo: torch.Tensor
    p_hi: torch.Tensor
    v_lo: torch.Tensor
    v_hi: torch.Tensor
    v_ok: torch.Tensor
    s_lo: torch.Tensor
    s_hi: torch.Tensor

    @staticmethod
    def build(ax: Axis, dt: float) -> AxisTables:
        d = torch.float64
        iv = torch.arange(ax.nv, dtype=d)[:, None]
        a = torch.tensor(ax.a, dtype=d)[None, :]
        v_lo = ax.v0 + iv * ax.eta_v
        v_hi = v_lo + ax.eta_v
        a_lo, a_hi = a - ax.a_half, a + ax.a_half
        # successor positions: [p_lo + v_lo dt + a_lo dt²/2 − W_p, p_hi + v_hi dt + a_hi dt²/2 + W_p]
        p_lo = _floor((v_lo * dt + 0.5 * a_lo * dt * dt - ax.w_p) / ax.eta)
        p_hi = _ceil((v_hi * dt + 0.5 * a_hi * dt * dt + ax.w_p) / ax.eta)  # = ceil(ip + 1 + δ) − 1 − ip
        vl = _floor((v_lo + a_lo * dt - ax.w_v - ax.v0) / ax.eta_v)
        vh = _ceil((v_hi + a_hi * dt + ax.w_v - ax.v0) / ax.eta_v) - 1
        ok = (vl >= 0) & (vh <= ax.nv - 1)
        vb_lo, ab_lo = torch.broadcast_tensors(v_lo, a_lo)
        vb_hi, ab_hi = torch.broadcast_tensors(v_hi, a_hi)
        s_lo = _floor((sweep_extent(vb_lo, ab_lo, dt, lower=True) - ax.w_p) / ax.eta)
        s_hi = _ceil((sweep_extent(vb_hi, ab_hi, dt, lower=False) + ax.w_p) / ax.eta)
        return AxisTables(p_lo, p_hi, vl.clamp(0, ax.nv - 1), vh.clamp(0, ax.nv - 1), ok, s_lo, s_hi)


class Quantizer:
    """Continuous state ``(N, 2D)`` = ``(p_1..p_D, v_1..v_D)`` ↔ cell indices; shared by synthesis, shield, metrics."""

    def __init__(self, axes: list[Axis]):
        self.axes = list(axes)
        self.D = len(axes)
        self.shape = tuple(ax.n for ax in axes) + tuple(ax.nv for ax in axes)

    def lb(self, device=None) -> torch.Tensor:
        return torch.tensor([ax.lo for ax in self.axes] + [ax.v0 for ax in self.axes], device=device)

    def eta(self, device=None) -> torch.Tensor:
        return torch.tensor([ax.eta for ax in self.axes] + [ax.eta_v for ax in self.axes], device=device)

    def to_index(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cell indices ``(N, 2D)`` (clamped) and ``inside (N,)`` (the state is on the grid)."""
        lb, eta = self.lb(x.device).to(x.dtype), self.eta(x.device).to(x.dtype)
        k = torch.floor((x - lb) / eta).long()
        hi = torch.tensor(self.shape, device=x.device)
        inside = ((k >= 0) & (k < hi)).all(-1)
        return k.clamp(min=torch.zeros_like(hi), max=hi - 1), inside

    def to_continuous(self, k: torch.Tensor) -> torch.Tensor:
        """Cell centres ``(N, 2D)``."""
        lb, eta = self.lb(k.device), self.eta(k.device)
        return lb + (k.to(lb.dtype) + 0.5) * eta

    def to_dict(self) -> dict:
        return {"axes": [ax.to_dict() for ax in self.axes]}

    @staticmethod
    def from_dict(d: dict) -> Quantizer:
        return Quantizer([Axis(**{**a, "a": tuple(a["a"])}) for a in d["axes"]])


def lattice(a_max: float, levels: int) -> tuple[tuple[float, ...], float]:
    """``levels`` equally spaced box centres covering ``[−a_max, a_max]`` with touching boxes; the box half-width."""
    half = a_max / levels
    return tuple(-a_max + half * (2 * k + 1) for k in range(levels)), half


def velocity_cells(v_max: float, eta_v: float) -> int:
    """Odd number of velocity cells of width ``eta_v`` whose grid covers at least ``±v_max``."""
    k = math.ceil(v_max / eta_v - 0.5 - 1e-9)
    return 2 * k + 1
