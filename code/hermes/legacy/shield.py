"""Runtime of the synthesis (design doc §7): admissible input boxes at the measured state, projection, fallback.

``FactorTable`` holds one factor's winning set ``W`` and safe positions ``S`` with their prefix sums. Admissibility is
evaluated at the **measured continuous state** (not its cell): an input box is admissible iff the successor box of the
point state under every input in the box (plus the tube) lies in ``W`` and the positions swept during the decision lie
in ``S``. This is sound — the next state is in ``W`` and every state of ``W`` has an admissible box (the fixpoint) —
and it is a superset of the cell's admissible set, so the set changes continuously with the state instead of jumping
at cell boundaries (design doc §7.1.3).

``project`` returns, per env, the point of the admissible union nearest to ``(u_prop + λ u_prev) / (1 + λ)``, i.e. the
minimiser of ``‖u − u_prop‖² + λ ‖u − u_prev‖²`` over the admissible boxes (§7.1.2). An env with no admissible box
(only possible outside ``W``: a domain exit) gets the fallback.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from ..abstraction import Quantizer, sweep_extent
from .synthesis import box_count, prefix_sum

_EPS = 1e-9


class FactorTable:
    """One factor at runtime. ``W (shape)``, ``S (n_1..n_D)`` bool; ``meta``: what it was built from."""

    def __init__(self, quantizer: Quantizer, dt: float, W: torch.Tensor, S: torch.Tensor, meta: dict | None = None):
        self.q = quantizer
        self.D = quantizer.D
        self.dt = dt
        self.W = W.bool()
        self.S = S.bool()
        self.meta = meta or {}
        self.device = W.device
        self.PW = prefix_sum(~self.W)
        self.PS = prefix_sum(~self.S)
        levels = [torch.tensor(ax.a, dtype=torch.float64, device=self.device) for ax in quantizer.axes]
        self.combos = torch.cartesian_prod(*[torch.arange(len(lv), device=self.device) for lv in levels])
        self.combos = self.combos.reshape(-1, self.D)
        half = torch.tensor([ax.a_half for ax in quantizer.axes], dtype=torch.float64, device=self.device)
        centre = torch.stack([levels[i][self.combos[:, i]] for i in range(self.D)], -1)
        self.box_lo, self.box_hi = centre - half, centre + half  # (C, D)
        self._levels = levels
        self._half = half

    @property
    def num_inputs(self) -> int:
        return self.combos.shape[0]

    # ------------------------------------------------------------------------------------------ queries
    def in_domain(self, x: torch.Tensor) -> torch.Tensor:
        """``(N,)`` the state's cell is in ``W``."""
        k, inside = self.q.to_index(x.to(torch.float64))
        return inside & self.W[tuple(k.T)]

    def admissible(self, x: torch.Tensor) -> torch.Tensor:
        """``(N, C)`` bool: input box ``c`` is admissible at the continuous states ``x (N, 2D)``."""
        x = x.to(torch.float64)
        N, D, dt = x.shape[0], self.D, self.dt
        lo_w = torch.zeros(N, self.num_inputs, 2 * D, dtype=torch.long, device=self.device)
        hi_w = torch.zeros_like(lo_w)
        lo_s = torch.zeros(N, self.num_inputs, D, dtype=torch.long, device=self.device)
        hi_s = torch.zeros_like(lo_s)
        valid = torch.ones(N, self.num_inputs, dtype=torch.bool, device=self.device)
        for i, ax in enumerate(self.q.axes):
            p, v = x[:, i : i + 1], x[:, D + i : D + i + 1]  # (N, 1)
            a_lo = (self._levels[i] - self._half[i])[None]  # (1, L)
            a_hi = (self._levels[i] + self._half[i])[None]
            p_lo = p + v * dt + 0.5 * a_lo * dt * dt - ax.w_p
            p_hi = p + v * dt + 0.5 * a_hi * dt * dt + ax.w_p
            v_lo = v + a_lo * dt - ax.w_v
            v_hi = v + a_hi * dt + ax.w_v
            vb, ab = torch.broadcast_tensors(v, a_lo)
            s_lo = p + sweep_extent(vb, ab, dt, lower=True) - ax.w_p
            vb, ab = torch.broadcast_tensors(v, a_hi)
            s_hi = p + sweep_extent(vb, ab, dt, lower=False) + ax.w_p
            kp_lo = torch.floor((p_lo - ax.lo) / ax.eta - _EPS).long()
            kp_hi = torch.ceil((p_hi - ax.lo) / ax.eta + _EPS).long() - 1
            kv_lo = torch.floor((v_lo - ax.v0) / ax.eta_v - _EPS).long()
            kv_hi = torch.ceil((v_hi - ax.v0) / ax.eta_v + _EPS).long() - 1
            ks_lo = torch.floor((s_lo - ax.lo) / ax.eta - _EPS).long()
            ks_hi = torch.ceil((s_hi - ax.lo) / ax.eta + _EPS).long() - 1
            ok = (kp_lo >= 0) & (kp_hi < ax.n) & (kv_lo >= 0) & (kv_hi < ax.nv) & (ks_lo >= 0) & (ks_hi < ax.n)
            c = self.combos[:, i]
            valid &= ok[:, c]
            lo_w[..., i], hi_w[..., i] = kp_lo[:, c].clamp(0, ax.n - 1), kp_hi[:, c].clamp(0, ax.n - 1)
            lo_w[..., D + i], hi_w[..., D + i] = kv_lo[:, c].clamp(0, ax.nv - 1), kv_hi[:, c].clamp(0, ax.nv - 1)
            lo_s[..., i], hi_s[..., i] = ks_lo[:, c].clamp(0, ax.n - 1), ks_hi[:, c].clamp(0, ax.n - 1)
        free_w = box_count(self.PW, lo_w, hi_w) == 0
        free_s = box_count(self.PS, lo_s, hi_s) == 0
        return valid & free_w & free_s

    # ------------------------------------------------------------------------------------------ io
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.savez_compressed(
            os.path.join(path, "table.npz"),
            W=np.packbits(self.W.cpu().numpy().reshape(-1)),
            S=np.packbits(self.S.cpu().numpy().reshape(-1)),
        )
        meta = {**self.meta, "quantizer": self.q.to_dict(), "dt": self.dt}
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)

    @staticmethod
    def load(path: str, device: str | torch.device = "cpu") -> FactorTable:
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        q = Quantizer.from_dict(meta["quantizer"])
        data = np.load(os.path.join(path, "table.npz"))
        nW, nS = int(np.prod(q.shape)), int(np.prod(q.shape[: q.D]))
        W = torch.from_numpy(np.unpackbits(data["W"])[:nW].astype(bool)).reshape(q.shape)
        S = torch.from_numpy(np.unpackbits(data["S"])[:nS].astype(bool)).reshape(q.shape[: q.D])
        return FactorTable(q, meta["dt"], W.to(device), S.to(device), meta)


def project(
    adm: torch.Tensor,
    box_lo: torch.Tensor,
    box_hi: torch.Tensor,
    u_prop: torch.Tensor,
    u_prev: torch.Tensor | None = None,
    lam: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest point of the admissible boxes to the continuity-weighted target (module docstring).

    ``adm (N, C)``, ``box_lo/hi (C, D)``, ``u_prop (N, D)``, ``u_prev (N, D)``. Returns ``u (N, D)`` and
    ``any (N,)`` (some box was admissible; where not, ``u`` is ``u_prop`` and the caller applies the fallback)."""
    u_prop = u_prop.to(box_lo.dtype)
    target = u_prop if (u_prev is None or lam <= 0) else (u_prop + lam * u_prev.to(box_lo.dtype)) / (1.0 + lam)
    cand = torch.max(torch.min(target[:, None, :], box_hi[None]), box_lo[None])  # (N, C, D)
    # among admissible boxes: the one nearest to the target; ties go to the one nearest to the proposal
    d = ((cand - target[:, None]) ** 2).sum(-1) + 1e-9 * ((cand - u_prop[:, None]) ** 2).sum(-1)
    d = torch.where(adm, d, torch.full_like(d, torch.inf))
    best = d.argmin(-1)
    u = cand[torch.arange(cand.shape[0], device=cand.device), best]
    ok = adm.any(-1)
    return torch.where(ok[:, None], u, u_prop), ok


def contains(adm: torch.Tensor, box_lo: torch.Tensor, box_hi: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """``(N,)`` the input ``u (N, D)`` lies in an admissible box (``adm (N, C)``)."""
    u = u.to(box_lo.dtype)[:, None]
    return (adm & ((u >= box_lo - 1e-9) & (u <= box_hi + 1e-9)).all(-1)).any(-1)


def brake(v: torch.Tensor, levels: torch.Tensor, half: float, dt: float) -> torch.Tensor:
    """Per-axis braking input: the lattice point that brings ``v (N, D)`` closest to rest in one decision."""
    want = (-v / dt).clamp(levels.min() - half, levels.max() + half)
    return want
