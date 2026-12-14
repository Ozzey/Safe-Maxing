"""One axis of the product abstraction: invariance, ranked reach and the runtime test (D13 design note §2.2, §3.1).

Every set the generator computes is a product of per-axis sets, so everything reduces to one double integrator on
``n`` position cells × ``nv`` velocity cells with a boolean safe-position mask ``S (n,)``:

    p⁺ = p + v Δ + ½ u Δ² + w_p,   v⁺ = v + u Δ + w_v,   |w_p| ≤ W_p, |w_v| ≤ W_v,   u ∈ U_l = [u_l − h, u_l + h].

Input box ``l`` is admissible at a cell (or a continuous state) for a target set ``X`` iff every successor cell under
every input of ``U_l`` and every disturbance lies in ``X`` and every position swept during the decision lies in ``S``
(``abstraction.AxisTables`` gives the cell ranges, rounded outward).

- ``invariant(S, X0)``: ``νX ⊆ (S × V) ∩ X0. {c : ∃l admissible into X}`` — the controlled-invariant set.
- ``reach(S, K)``: ``μX. K ∪ {c ∈ S × V : ∃l admissible into X}`` with its **rank** ``ρ`` (the iteration a cell
  enters; 0 on ``K``). ``K`` must be controlled-invariant (a port kernel), so the rank decreases to 0 and then stays.
- ``levels(S, ρ, p, v, bound)``: at **continuous** states, the input boxes whose successor box has rank ≤ ``bound``
  (``bound = ρ_max`` gives ``A``, ``ρ(x) − 1`` the progress set ``A_prog``) and whose swept positions are safe.
- ``certify(S, ρ)``: the invariance / rank-decrease test, recomputed cell by cell without the vectorised passes.

A rank map stores ``RANK_INF`` outside the reach set. All tensors are ``(n, nv)`` for one axis problem; the runtime test
is batched over states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .abstraction import Axis, AxisTables, lattice, velocity_cells

RANK_INF = 32767
"""Rank of a cell outside the reach set (int16 max)."""
_EPS = 1e-9


@dataclass(frozen=True)
class AxisKind:
    """The grid, input lattice and tube of one kind of axis (translation, rotation, a path coordinate); shared by every
    problem of that kind. Units: m or rad (and per second). The tube ``(w_p, w_v)`` is a **declared worst-case bound**
    on the disturbance (``w_p``: sup over the decision of the position deviation, ``w_v``: the velocity deviation at its
    end); HERMES gives formal guarantees only (R-D7), so a statistical estimate is not a valid tube."""

    eta: float
    eta_v: float
    v_max: float
    a_max: float
    levels: int
    w_p: float
    w_v: float
    dt: float

    @staticmethod
    def from_acceleration_bound(eta: float, eta_v: float, v_max: float, a_max: float, levels: int, dt: float,
                                d_max: float, w_meas_p: float = 0.0, w_meas_v: float = 0.0) -> AxisKind:  # fmt: skip
        """The kind of a double integrator whose acceleration is the input plus a disturbance ``|d(t)| ≤ d_max``
        (and measurement errors ``w_meas``): ``|w_v| ≤ d_max Δ``, ``sup_{t ≤ Δ} |w_p(t)| ≤ d_max Δ² / 2`` — exact
        worst-case bounds."""
        w_p, w_v = 0.5 * d_max * dt * dt + w_meas_p, d_max * dt + w_meas_v
        return AxisKind(eta=eta, eta_v=eta_v, v_max=v_max, a_max=a_max, levels=levels, w_p=w_p, w_v=w_v, dt=dt)

    @property
    def nv(self) -> int:
        return velocity_cells(self.v_max, self.eta_v)

    @property
    def lattice(self) -> tuple[tuple[float, ...], float]:
        return lattice(self.a_max, self.levels)

    @property
    def v0(self) -> float:
        return -0.5 * self.nv * self.eta_v

    def axis(self, lo: float = 0.0, n: int = 1) -> Axis:
        a, h = self.lattice
        return Axis(lo=lo, n=n, eta=self.eta, nv=self.nv, eta_v=self.eta_v, a=a, a_half=h, w_p=self.w_p, w_v=self.w_v)


class RankBank:
    """The rank maps of one axis kind as rows — ``(n_m, nv)`` int16 maps, ``(n_m,)`` bool safe sets, the grid's lower
    edge per row — without padding, so a game shares its unchanged rows with the game it was restricted from and the
    compiled runtime test reads them in place (D13 note §4.6). ``stacked()`` pads them for the PyTorch path (padding
    cells unsafe, rank ``RANK_INF``: a window that touches them fails, so per-row lengths decide identically)."""

    def __init__(self, rows: list, S: list, lo: list, nv: int, device, padded: dict | None = None):
        self.rows = [r.contiguous() for r in rows]
        self.S = [s.bool().contiguous() for s in S]
        self.lo = torch.tensor(lo, dtype=torch.float64, device=device)
        self.nv, self.device, self._padded = nv, torch.device(device), padded
        self._stack, self._ptrs = None, None

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict:  # row addresses are this process's: never saved (the cache pickles games)
        return {**self.__dict__, "_stack": None, "_ptrs": None, "_padded": None}

    def stacked(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(R (M, n, nv), S (M, n), lo (M,))`` padded to the longest row."""
        if self._stack is None:
            nmax = max(r.shape[0] for r in self.rows)
            rr, ss = [], []
            for r, sm in zip(self.rows, self.S):
                c = self._padded.get((id(r), id(sm), nmax)) if self._padded is not None else None
                if c is None or c[0] is not r or c[1] is not sm:
                    pr = torch.full((nmax, self.nv), RANK_INF, dtype=torch.int16, device=self.device)
                    ps = torch.zeros(nmax, dtype=torch.bool, device=self.device)
                    pr[: r.shape[0]], ps[: sm.shape[0]] = r, sm
                    c = (r, sm, pr, ps)
                    if self._padded is not None:  # held by the cache, so the ids stay unique
                        self._padded[(id(r), id(sm), nmax)] = c
                rr.append(c[2])
                ss.append(c[3])
            self._stack = (torch.stack(rr), torch.stack(ss), self.lo)
        return self._stack

    def ptrs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row addresses (rank maps, safe sets) and lengths for the compiled kernels (CPU rows)."""
        if self._ptrs is None:
            self._ptrs = (np.array([r.data_ptr() for r in self.rows], dtype=np.uint64),
                          np.array([s.data_ptr() for s in self.S], dtype=np.uint64),
                          np.array([r.shape[0] for r in self.rows], dtype=np.int64))  # fmt: skip
        return self._ptrs


class AxisEngine:
    """The fixpoints and runtime test of one ``AxisKind`` (tables built once, reused for every problem size)."""

    def __init__(self, kind: AxisKind, device="cpu"):
        self.kind = kind
        self.device = torch.device(device)
        t = AxisTables.build(kind.axis(), kind.dt)
        dev = self.device
        self.p_lo, self.p_hi = t.p_lo.to(dev), t.p_hi.to(dev)  # (nv, L) relative position cells
        self.v_lo, self.v_hi = t.v_lo.to(dev), t.v_hi.to(dev)  # (nv, L) absolute velocity cells
        self.v_ok = t.v_ok.to(dev)
        self.s_lo, self.s_hi = t.s_lo.to(dev), t.s_hi.to(dev)  # (nv, L) relative swept cells
        a, h = kind.lattice
        self.levels = torch.tensor(a, dtype=torch.float64, device=dev)  # (L,)
        self.half = h
        self.L = len(a)
        self.nv = kind.nv
        self._memo: dict = {}
        """Fixpoints by problem (``S``, ``X0`` / ``K`` bytes): boxes of a lattice repeat the same 1-D problems."""

    # ------------------------------------------------------------------------------------------ cell-level passes
    def _admissible(self, S: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """``(n, nv, L)`` bool: input ``l`` at cell ``(ip, iv)`` keeps every successor in ``X`` and every swept cell
        in ``S``."""
        n, dev = S.shape[0], self.device
        ip = torch.arange(n, device=dev)[:, None, None]
        plo, phi = ip + self.p_lo[None], ip + self.p_hi[None]  # (n, nv, L)
        slo, shi = ip + self.s_lo[None], ip + self.s_hi[None]
        vlo, vhi = self.v_lo[None].expand_as(plo), self.v_hi[None].expand_as(plo)
        ok = self.v_ok[None] & (plo >= 0) & (phi < n) & (slo >= 0) & (shi < n)
        PX = _prefix2(~X)
        PS = _prefix1(~S)
        bad_x = _count2(PX, plo.clamp(0, n - 1), phi.clamp(0, n - 1), vlo, vhi)
        bad_s = _count1(PS, slo.clamp(0, n - 1), shi.clamp(0, n - 1))
        return ok & (bad_x == 0) & (bad_s == 0)

    def _key(self, *ts) -> tuple:
        return tuple(None if t is None else (tuple(t.shape), t.to(torch.bool).cpu().numpy().tobytes()) for t in ts)

    def invariant(self, S: torch.Tensor, X0: torch.Tensor | None = None, max_iter: int = 10_000) -> torch.Tensor:
        """``(n, nv)`` bool: the controlled-invariant subset of ``(S × V) ∩ X0``."""
        key = ("inv",) + self._key(S, X0)
        if key not in self._memo:
            self._memo[key] = self._invariant_cropped(S, X0, max_iter)
        return self._memo[key].clone()

    def _invariant_cropped(self, S: torch.Tensor, X0: torch.Tensor | None, max_iter: int) -> torch.Tensor:
        """Exact crop: with ``X0`` the result lies in ``X0``'s rows, and a cell's test reads ``S`` and ``X`` only
        within the largest successor / swept offset of it, so the rows ``[a − m, b + m)`` decide everything."""
        if X0 is None:
            return self._invariant(S, X0, max_iter)
        rows = X0.to(self.device).bool().any(-1).nonzero().flatten()
        out = torch.zeros(S.shape[0], self.nv, dtype=torch.bool, device=self.device)
        if rows.numel() == 0:
            return out
        m = int(max(self.p_lo.abs().max(), self.p_hi.abs().max(), self.s_lo.abs().max(), self.s_hi.abs().max())) + 1
        a, b = max(0, int(rows.min()) - m), min(S.shape[0], int(rows.max()) + 1 + m)
        out[a:b] = self._invariant(S[a:b], X0[a:b], max_iter)
        return out

    def _fast(self) -> tuple | None:
        """This kind's transition tables for the compiled kernels (``synth.fastfix``), or None — on the GPU, with
        ``HERMES_NATIVE=0`` or without a C++ compiler — and the PyTorch passes run."""
        from . import native  # noqa: PLC0415

        if self.device.type != "cpu" or not native.enabled():
            return None
        if not hasattr(self, "_tables"):
            try:
                from . import fastfix  # noqa: PLC0415

                fastfix.cpp()
                self._tables = fastfix.tables(self)
            except Exception:  # noqa: BLE001 - no compiler: the PyTorch passes
                self._tables = None
        return self._tables

    def _invariant(
        self, S: torch.Tensor, X0: torch.Tensor | None, max_iter: int, nt: int | None = None
    ) -> torch.Tensor:
        t = self._fast()
        if t is not None:  # the same passes compiled (results identical, hermes/tests)
            from . import fastfix  # noqa: PLC0415

            Sn = S.cpu().bool().numpy()
            X0n = (X0.cpu().bool().numpy() if X0 is not None else
                   torch.ones(S.shape[0], self.nv, dtype=torch.bool).numpy())  # fmt: skip
            return torch.from_numpy(fastfix.invariant_cpp(Sn, X0n, t, nt))
        S = S.to(self.device).bool()
        X = S[:, None].expand(S.shape[0], self.nv).clone()
        if X0 is not None:
            X &= X0.to(self.device).bool()
        for _ in range(max_iter):
            X_new = X & self._admissible(S, X).any(-1)
            if bool((X_new == X).all()):
                return X_new
            X = X_new
        raise RuntimeError("invariance fixpoint did not converge")

    def reach(
        self, S: torch.Tensor, K: torch.Tensor, X0: torch.Tensor | None = None, max_iter: int = 100_000
    ) -> torch.Tensor:
        """``(n, nv)`` int16 rank map of ``μX. K ∪ {c ∈ (S × V) ∩ X0 : ∃l admissible into X}`` (``RANK_INF``
        outside). ``K`` must be controlled-invariant (checked by ``certify``); ``X0``: a state constraint (e.g. a speed
        bound into a contact)."""
        key = ("reach",) + self._key(S, K, X0)
        if key not in self._memo:
            self._memo[key] = self._reach(S, K, X0, max_iter)
        return self._memo[key].clone()

    def _reach(self, S: torch.Tensor, K: torch.Tensor, X0: torch.Tensor | None, max_iter: int,
               nt: int | None = None) -> torch.Tensor:  # fmt: skip
        t = self._fast()
        if t is not None:
            from . import fastfix  # noqa: PLC0415

            Sn, Kn = S.cpu().bool().numpy(), K.cpu().bool().numpy()
            X0n = (X0.cpu().bool().numpy() if X0 is not None else
                   torch.ones(S.shape[0], self.nv, dtype=torch.bool).numpy())  # fmt: skip
            return torch.from_numpy(fastfix.reach_cpp(Sn, Kn, X0n, t, nt))
        S = S.to(self.device).bool()
        X = K.to(self.device).bool() & S[:, None]
        rank = torch.full(X.shape, RANK_INF, dtype=torch.int16, device=self.device)
        rank[X] = 0
        free = S[:, None].expand_as(X)
        if X0 is not None:
            free = free & X0.to(self.device).bool()
        for k in range(1, max_iter):
            new = free & ~X & self._admissible(S, X).any(-1)
            if not bool(new.any()):
                return rank
            rank[new] = k
            X |= new
        raise RuntimeError("reach fixpoint did not converge")

    # ------------------------------------------------------------------------------------------ batched (GPU)
    def _admissible_b(self, S: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """``_admissible`` for ``B`` problems at once: ``S (B, n)``, ``X (B, n, nv)`` → ``(B, n, nv, L)``. Problems
        of different lengths share a batch padded with unsafe cells (exact: a padded cell is neither safe to sweep nor
        in ``X``)."""
        B, n = S.shape
        dev = S.device
        ip = torch.arange(n, device=dev)[:, None, None]
        p_lo, p_hi, s_lo, s_hi = (t.to(dev) for t in (self.p_lo, self.p_hi, self.s_lo, self.s_hi))
        v_lo, v_hi, v_ok = self.v_lo.to(dev), self.v_hi.to(dev), self.v_ok.to(dev)
        plo, phi = ip + p_lo[None], ip + p_hi[None]  # (n, nv, L)
        slo, shi = ip + s_lo[None], ip + s_hi[None]
        vlo, vhi = v_lo[None].expand_as(plo), v_hi[None].expand_as(plo)
        ok = v_ok[None] & (plo >= 0) & (phi < n) & (slo >= 0) & (shi < n)
        pl, ph, sl, sh = plo.clamp(0, n - 1), phi.clamp(0, n - 1), slo.clamp(0, n - 1), shi.clamp(0, n - 1)
        PX = torch.nn.functional.pad((~X).to(torch.int32), (1, 0, 1, 0)).cumsum(1, dtype=torch.int32)
        PX = PX.cumsum(2, dtype=torch.int32)  # (B, n+1, nv+1)
        PS = torch.nn.functional.pad((~S).to(torch.int32), (1, 0)).cumsum(1, dtype=torch.int32)  # (B, n+1)
        bad_x = PX[:, ph + 1, vhi + 1] - PX[:, pl, vhi + 1] - PX[:, ph + 1, vlo] + PX[:, pl, vlo]
        bad_s = PS[:, sh + 1] - PS[:, sl]
        return ok[None] & (bad_x == 0) & (bad_s == 0)

    def invariant_b(self, S: torch.Tensor, X0: torch.Tensor | None = None, max_iter: int = 10_000) -> torch.Tensor:
        """``invariant`` for ``B`` problems at once (``S (B, n)``, ``X0 (B, n, nv)``), on ``S``'s device."""
        S = S.bool()
        X = S[:, :, None].expand(*S.shape, self.nv).clone()
        if X0 is not None:
            X &= X0.to(S.device).bool()
        for _ in range(max_iter):
            X_new = X & self._admissible_b(S, X).any(-1)
            if bool((X_new == X).all()):
                return X_new
            X = X_new
        raise RuntimeError("invariance fixpoint did not converge")

    def reach_b(self, S: torch.Tensor, K: torch.Tensor, X0: torch.Tensor | None = None,
                max_iter: int = 100_000) -> torch.Tensor:  # fmt: skip
        """``reach`` for ``B`` problems at once: ``(B, n, nv)`` int16 rank maps."""
        S = S.bool()
        X = K.to(S.device).bool() & S[:, :, None]
        rank = torch.full(X.shape, RANK_INF, dtype=torch.int16, device=S.device)
        rank[X] = 0
        free = S[:, :, None].expand_as(X)
        if X0 is not None:
            free = free & X0.to(S.device).bool()
        for k in range(1, max_iter):  # sync-free updates (``where``): one host check per iteration
            new = free & ~X & self._admissible_b(S, X).any(-1)
            if not bool(new.any()):
                return rank
            rank = torch.where(new, torch.full_like(rank, k), rank)
            X = X | new
        raise RuntimeError("reach fixpoint did not converge")

    # ------------------------------------------------------------------------------------------ runtime test
    def levels_at(
        self, S: torch.Tensor, rank: torch.Tensor, lo: float, p: torch.Tensor, v: torch.Tensor, bound: torch.Tensor
    ) -> torch.Tensor:
        """``(N, L)`` bool: at continuous states ``(p, v)`` (``(N,)``, metric; the problem's grid starts at ``lo``),
        input box ``l``'s successor box lies in cells of rank ≤ ``bound (N,)`` and its swept positions in ``S``."""
        k, dt = self.kind, self.kind.dt
        n = S.shape[0]
        p = (p.to(torch.float64) - lo)[:, None]
        v = v.to(torch.float64)[:, None]
        a_lo, a_hi = (self.levels - self.half)[None], (self.levels + self.half)[None]
        from .abstraction import sweep_extent  # noqa: PLC0415

        kp_lo = torch.floor((p + v * dt + 0.5 * a_lo * dt * dt - k.w_p) / k.eta - _EPS).long()
        kp_hi = torch.ceil((p + v * dt + 0.5 * a_hi * dt * dt + k.w_p) / k.eta + _EPS).long() - 1
        kv_lo = torch.floor((v + a_lo * dt - k.w_v - k.v0) / k.eta_v - _EPS).long()
        kv_hi = torch.ceil((v + a_hi * dt + k.w_v - k.v0) / k.eta_v + _EPS).long() - 1
        vb, ab = torch.broadcast_tensors(v, a_lo)
        ks_lo = torch.floor((p + sweep_extent(vb, ab, dt, lower=True) - k.w_p) / k.eta - _EPS).long()
        vb, ab = torch.broadcast_tensors(v, a_hi)
        ks_hi = torch.ceil((p + sweep_extent(vb, ab, dt, lower=False) + k.w_p) / k.eta + _EPS).long() - 1
        ok = (kp_lo >= 0) & (kp_hi < n) & (kv_lo >= 0) & (kv_hi < self.nv) & (ks_lo >= 0) & (ks_hi < n)
        kp_lo, kp_hi = kp_lo.clamp(0, n - 1), kp_hi.clamp(0, n - 1)
        kv_lo, kv_hi = kv_lo.clamp(0, self.nv - 1), kv_hi.clamp(0, self.nv - 1)
        ks_lo, ks_hi = ks_lo.clamp(0, n - 1), ks_hi.clamp(0, n - 1)
        worst = _window_max(rank.to(torch.int32), kp_lo, kp_hi, kv_lo, kv_hi)  # (N, L)
        bad_s = _count1(_prefix1(~S.to(self.device).bool()), ks_lo, ks_hi)
        return ok & (worst <= bound.to(worst.dtype)[:, None]) & (bad_s == 0)

    def levels_bank(
        self,
        rank: torch.Tensor,
        S: torch.Tensor,
        lo: torch.Tensor,
        idx: torch.Tensor,
        p: torch.Tensor,
        v: torch.Tensor,
        bound: torch.Tensor,
    ) -> torch.Tensor:
        """``levels_at`` for many problems at once: ``rank (M, n, nv)``, ``S (M, n)`` (padded: padding cells unsafe,
        rank ``RANK_INF``), ``lo (M,)``; query ``q`` uses problem ``idx[q]``. Returns ``(Q, L)`` bool. The PyTorch
        reference of the compiled ``levels_rows``."""
        from .abstraction import sweep_extent  # noqa: PLC0415

        k, dt = self.kind, self.kind.dt
        M, n, nv = rank.shape
        p = (p.to(torch.float64) - lo[idx])[:, None]
        v = v.to(torch.float64)[:, None]
        a_lo, a_hi = (self.levels - self.half)[None], (self.levels + self.half)[None]
        kp_lo = torch.floor((p + v * dt + 0.5 * a_lo * dt * dt - k.w_p) / k.eta - _EPS).long()
        kp_hi = torch.ceil((p + v * dt + 0.5 * a_hi * dt * dt + k.w_p) / k.eta + _EPS).long() - 1
        kv_lo = torch.floor((v + a_lo * dt - k.w_v - k.v0) / k.eta_v - _EPS).long()
        kv_hi = torch.ceil((v + a_hi * dt + k.w_v - k.v0) / k.eta_v + _EPS).long() - 1
        vb, ab = torch.broadcast_tensors(v, a_lo)
        ks_lo = torch.floor((p + sweep_extent(vb, ab, dt, lower=True) - k.w_p) / k.eta - _EPS).long()
        vb, ab = torch.broadcast_tensors(v, a_hi)
        ks_hi = torch.ceil((p + sweep_extent(vb, ab, dt, lower=False) + k.w_p) / k.eta + _EPS).long() - 1
        ok = (kp_lo >= 0) & (kp_hi < n) & (kv_lo >= 0) & (kv_hi < nv) & (ks_lo >= 0) & (ks_hi < n)
        kp_lo, kp_hi = kp_lo.clamp(0, n - 1), kp_hi.clamp(0, n - 1)
        kv_lo, kv_hi = kv_lo.clamp(0, nv - 1), kv_hi.clamp(0, nv - 1)
        ks_lo, ks_hi = ks_lo.clamp(0, n - 1), ks_hi.clamp(0, n - 1)
        flat = rank.to(torch.int32).reshape(M, n * nv)
        rows = idx[:, None].expand_as(kp_lo)
        wp = int((kp_hi - kp_lo).max()) + 1 if kp_lo.numel() else 1
        wv = int((kv_hi - kv_lo).max()) + 1 if kv_lo.numel() else 1
        worst = torch.full(kp_lo.shape, -1, dtype=torch.int32, device=rank.device)
        for dp in range(wp):
            ip = kp_lo + dp
            mp = ip <= kp_hi
            for dv in range(wv):
                iv = kv_lo + dv
                m = mp & (iv <= kv_hi)
                val = flat[rows, ip.clamp(max=n - 1) * nv + iv.clamp(max=nv - 1)]
                worst = torch.where(m, torch.maximum(worst, val), worst)
        PS = torch.nn.functional.pad((~S.bool()).to(torch.int32), (1, 0)).cumsum(1, dtype=torch.int32)  # (M, n+1)
        bad_s = PS[rows, ks_hi + 1] - PS[rows, ks_lo]
        return ok & (worst <= bound.to(worst.dtype)[:, None]) & (bad_s == 0)

    def _rows_native(self, B: RankBank) -> bool:
        return B.device.type == "cpu" and self._fast() is not None

    def rank_rows(self, B: RankBank, idx: torch.Tensor, p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``rank_bank`` on a ``RankBank`` (compiled on the CPU, in place on the rows)."""
        if self._rows_native(B):
            from . import fastfix  # noqa: PLC0415

            return fastfix.rows_cpp(self, B, idx, p, v, None, _EPS)
        R, _, lo = B.stacked()
        return self.rank_bank(R, lo, idx, p, v)

    def levels_rows(self, B: RankBank, idx, p, v, bound) -> torch.Tensor:
        """``levels_bank`` on a ``RankBank`` (compiled on the CPU, in place on the rows)."""
        if self._rows_native(B):
            from . import fastfix  # noqa: PLC0415

            return fastfix.rows_cpp(self, B, idx, p, v, bound, _EPS)
        return self.levels_bank(*B.stacked(), idx, p, v, bound)

    def rank_bank(self, rank: torch.Tensor, lo: torch.Tensor, idx: torch.Tensor, p: torch.Tensor, v: torch.Tensor):
        """``(Q,)`` rank of the cell holding each query state in problem ``idx[q]`` (``RANK_INF`` off the grid)."""
        k = self.kind
        M, n, nv = rank.shape
        ip = torch.floor((p.to(torch.float64) - lo[idx]) / k.eta).long()
        iv = torch.floor((v.to(torch.float64) - k.v0) / k.eta_v).long()
        inside = (ip >= 0) & (ip < n) & (iv >= 0) & (iv < nv)
        r = rank[idx, ip.clamp(0, n - 1), iv.clamp(0, nv - 1)].to(torch.int32)
        return torch.where(inside, r, torch.full_like(r, RANK_INF))

    def box(self, l: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounds of input boxes ``l``."""
        return self.levels[l] - self.half, self.levels[l] + self.half

    # ------------------------------------------------------------------------------------------ certificate
    def certify(self, S: torch.Tensor, rank: torch.Tensor) -> dict:
        """Independent cell-by-cell check (numpy loops, no prefix sums): every finite-rank cell lies in ``S × V`` and
        has an input whose successors all have rank ``< k`` (``k > 0``) or ``= 0`` (``k = 0``) and whose swept cells
        are safe. Returns counts; passes iff ``bad == 0``."""
        S_np = S.cpu().numpy().astype(bool)
        R = rank.cpu().numpy().astype(np.int64)
        n, nv = R.shape
        pl, ph = self.p_lo.cpu().numpy(), self.p_hi.cpu().numpy()
        vl, vh, vok = self.v_lo.cpu().numpy(), self.v_hi.cpu().numpy(), self.v_ok.cpu().numpy()
        sl, sh = self.s_lo.cpu().numpy(), self.s_hi.cpu().numpy()
        cells, bad = 0, 0
        for ip in range(n):
            for iv in range(nv):
                k = R[ip, iv]
                if k >= RANK_INF:
                    continue
                cells += 1
                if not S_np[ip]:
                    bad += 1
                    continue
                need = 0 if k == 0 else k - 1
                good = False
                for ia in range(self.L):
                    if not vok[iv, ia]:
                        continue
                    a, b = ip + pl[iv, ia], ip + ph[iv, ia]
                    c, d = ip + sl[iv, ia], ip + sh[iv, ia]
                    if a < 0 or b >= n or c < 0 or d >= n:
                        continue
                    if not S_np[c : d + 1].all():
                        continue
                    if R[a : b + 1, vl[iv, ia] : vh[iv, ia] + 1].max() <= need:
                        good = True
                        break
                bad += 0 if good else 1
        return {"cells": cells, "bad": bad}


# ---------------------------------------------------------------------------------------------- helpers
def _prefix1(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.pad(x.to(torch.int32), (1, 0)).cumsum(0, dtype=torch.int32)


def _prefix2(x: torch.Tensor) -> torch.Tensor:
    p = torch.nn.functional.pad(x.to(torch.int32), (1, 0, 1, 0))
    return p.cumsum(0, dtype=torch.int32).cumsum(1, dtype=torch.int32)


def _count1(P: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return P[hi + 1] - P[lo]


def _count2(P: torch.Tensor, plo, phi, vlo, vhi) -> torch.Tensor:
    return P[phi + 1, vhi + 1] - P[plo, vhi + 1] - P[phi + 1, vlo] + P[plo, vlo]


def _window_max(R: torch.Tensor, plo, phi, vlo, vhi) -> torch.Tensor:
    """Max of ``R (n, nv)`` over the inclusive windows ``[plo, phi] × [vlo, vhi]`` (same-shaped index tensors)."""
    wp = int((phi - plo).max()) + 1 if plo.numel() else 1
    wv = int((vhi - vlo).max()) + 1 if vlo.numel() else 1
    out = torch.full(plo.shape, -1, dtype=R.dtype, device=R.device)
    for dp in range(wp):
        ip = plo + dp
        mp = ip <= phi
        for dv in range(wv):
            iv = vlo + dv
            m = mp & (iv <= vhi)
            val = R[ip.clamp(max=R.shape[0] - 1), iv.clamp(max=R.shape[1] - 1)]
            out = torch.where(m, torch.maximum(out, val), out)
    return out
