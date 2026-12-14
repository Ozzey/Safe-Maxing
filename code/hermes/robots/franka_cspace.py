"""The Franka arm in joint space for the per-axis engine (``docs/plans/2026-10-26-franka-joint14.md``): a sound test
that every configuration of a joint box keeps every link and the hand clear of the workspace obstacles, the predicate
``BoxWorld(free_box=…)`` routes and grows boxes with, an exact collision check for closed-loop accounting, and a joint
box whose every configuration places the TCP in a workspace goal box.

**Enclosure (the plan's lemma).** For a joint box ``q_c ± h`` and body ``j`` (links 1–7, the hand = 8), every point of
the body at any ``q`` in the box lies within ``δ_j = Σ_k h_k (ρ̂_kj + Σ_{i>k} L_ij h_i)`` of its position at ``q_c``:
``ρ̂_kj`` is the largest distance from joint ``k``'s axis to a corner of the body's box(es) at ``q_c``, ``L_ij`` a
configuration-independent bound on the distance from joint ``i``'s origin to any point of body ``j``. The body's
oriented boxes at ``q_c`` grown by ``δ_j + margin`` contain the body everywhere in the joint box.

Float64 forward kinematics; ``margin`` (default 1e-6 m) dominates its rounding. Self-collision is not checked.
"""

import ctypes
import math

import numpy as np
import torch

from .. import native
from ..sets import LINK_BOXES, _corners, hand_boxes, obb_hits_matrix
from . import franka

_SRC = r"""
#include <cmath>
#include <cstring>
#include <cstdint>
extern "C" {
static const double DH_A[7] = {%(a)s}, DH_D[7] = {%(d)s}, DH_CA[7] = {%(ca)s}, DH_SA[7] = {%(sa)s};
static const double FLANGE = %(flange)s, TCPO = %(tcp)s, CY = %(cy)s, SY = %(sy)s;

static inline void mul4(const double* A, const double* B, double* C) {
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      C[r * 4 + c] = A[r * 4] * B[c] + A[r * 4 + 1] * B[4 + c] + A[r * 4 + 2] * B[8 + c] + A[r * 4 + 3] * B[12 + c];
}

// frames F[0..6] (links 1-7) and F[7] (TCP), base = identity: hermes.robots.franka.forward
static void fk(const double* q, double F[8][16]) {
  double T[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  for (int k = 0; k < 7; ++k) {
    double ct = std::cos(q[k]), st = std::sin(q[k]), ca = DH_CA[k], sa = DH_SA[k];
    double Dk[16] = {ct, -st, 0, DH_A[k], st * ca, ct * ca, -sa, -DH_D[k] * sa,
                     st * sa, ct * sa, ca, DH_D[k] * ca, 0, 0, 0, 1};
    mul4(T, Dk, F[k]);
    std::memcpy(T, F[k], sizeof(T));
  }
  double H[16], D[16];
  std::memcpy(H, T, sizeof(H));
  H[3] += T[2] * FLANGE; H[7] += T[6] * FLANGE; H[11] += T[10] * FLANGE;
  double Rz[16] = {CY, -SY, 0, 0, SY, CY, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  mul4(H, Rz, D);
  std::memcpy(F[7], D, sizeof(D));
  F[7][3] += D[2] * TCPO; F[7][7] += D[6] * TCPO; F[7][11] += D[10] * TCPO;
}

// For M joint boxes qc +/- h: the enclosure of every body (FrankaCSpace.enclosure) against K obstacle boxes
// (obb_hits_matrix: 15-axis separating-axis test, a touch within 1e-12 counts as a hit). out[m] = bit mask of the
// obstacles (bit = obs_bit[k]) that meet some grown body box.
void cspace_hits(int M, const double* qc, const double* h, int C, const double* corners, const int64_t* body_of,
                 int NB, const double* mid, const double* half, const int64_t* box_body, const double* L0,
                 const uint8_t* moves, int K, const double* olo, const double* ohi, const int64_t* obs_bit,
                 double margin, int64_t* out, int nt) {
  #pragma omp parallel for schedule(static) num_threads(nt) if (M > 32)
  for (int m = 0; m < M; ++m) {
    const double* q = qc + 7 * m;
    const double* hm = h + 7 * m;
    double F[8][16];
    fk(q, F);
    double rho[8][7];
    for (int j = 0; j < 8; ++j)
      for (int k = 0; k < 7; ++k) rho[j][k] = -INFINITY;
    for (int c = 0; c < C; ++c) {
      const double* R = F[body_of[c]];
      const double* x = corners + 3 * c;
      double p[3];
      for (int a = 0; a < 3; ++a) p[a] = R[a * 4 + 3] + (R[a * 4] * x[0] + R[a * 4 + 1] * x[1] + R[a * 4 + 2] * x[2]);
      for (int k = 0; k < 7; ++k) {
        const double* A = F[k];
        double r0 = p[0] - A[3], r1 = p[1] - A[7], r2 = p[2] - A[11];
        double z0 = A[2], z1 = A[6], z2 = A[10];
        double c0 = r1 * z2 - r2 * z1, c1 = r2 * z0 - r0 * z2, c2 = r0 * z1 - r1 * z0;
        double d = std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
        if (d > rho[body_of[c]][k]) rho[body_of[c]][k] = d;
      }
    }
    double delta[8];
    for (int j = 0; j < 8; ++j) {
      double s = 0.0;
      for (int k = 0; k < 7; ++k) {
        double second = 0.0;
        for (int i = k + 1; i < 7; ++i) second += hm[i] * L0[i * 8 + j];
        double term = hm[k] * (rho[j][k] + second);
        s += moves[k * 8 + j] ? term : 0.0;
      }
      delta[j] = s;
    }
    int64_t mask = 0;
    for (int b = 0; b < NB; ++b) {
      int j = (int)box_body[b];
      const double* R = F[j];
      double c[3], Rm[3][3], hh[3];
      for (int a = 0; a < 3; ++a) {
        c[a] = R[a * 4 + 3] + (R[a * 4] * mid[3 * b] + R[a * 4 + 1] * mid[3 * b + 1] + R[a * 4 + 2] * mid[3 * b + 2]);
        for (int e = 0; e < 3; ++e) Rm[a][e] = R[a * 4 + e];
        hh[a] = half[3 * b + a] + (delta[j] + margin);
      }
      double ax[15][3];  // world axes, the box's axes (columns of R), e_i x a_j
      for (int i = 0; i < 3; ++i) for (int e = 0; e < 3; ++e) ax[i][e] = (i == e) ? 1.0 : 0.0;
      for (int i = 0; i < 3; ++i) for (int e = 0; e < 3; ++e) ax[3 + i][e] = Rm[e][i];
      for (int i = 0; i < 3; ++i)
        for (int jj = 0; jj < 3; ++jj) {
          const double* u = ax[i]; const double* v = ax[3 + jj];
          double* w = ax[6 + 3 * i + jj];
          w[0] = u[1] * v[2] - u[2] * v[1]; w[1] = u[2] * v[0] - u[0] * v[2]; w[2] = u[0] * v[1] - u[1] * v[0];
        }
      double rA[15];
      for (int t = 0; t < 15; ++t) {
        double s = 0.0;
        for (int d = 0; d < 3; ++d) {
          double proj = ax[t][0] * Rm[0][d] + ax[t][1] * Rm[1][d] + ax[t][2] * Rm[2][d];
          s += hh[d] * std::fabs(proj);
        }
        rA[t] = s;
      }
      for (int k = 0; k < K; ++k) {
        if (mask & obs_bit[k]) continue;
        double cb[3], hb[3];
        for (int a = 0; a < 3; ++a) {
          cb[a] = 0.5 * (olo[3 * k + a] + ohi[3 * k + a]);
          hb[a] = 0.5 * (ohi[3 * k + a] - olo[3 * k + a]);
        }
        bool separated = false;
        for (int t = 0; t < 15 && !separated; ++t) {
          double T0 = cb[0] - c[0], T1 = cb[1] - c[1], T2 = cb[2] - c[2];
          double dist = std::fabs(T0 * ax[t][0] + T1 * ax[t][1] + T2 * ax[t][2]);
          double rB = hb[0] * std::fabs(ax[t][0]) + hb[1] * std::fabs(ax[t][1]) + hb[2] * std::fabs(ax[t][2]);
          if (dist > rA[t] + rB + 1e-12) separated = true;
        }
        if (!separated) mask |= obs_bit[k];
      }
    }
    out[m] = mask;
  }
}
}
"""
_lib = None


def _source() -> str:
    """The kernel's C++ source with the Franka constants filled in."""
    fmt = lambda xs: ", ".join(repr(float(x)) for x in xs)  # noqa: E731
    return _SRC % {"a": fmt(d[0] for d in franka.DH), "d": fmt(d[1] for d in franka.DH),
                   "ca": fmt(math.cos(d[2]) for d in franka.DH), "sa": fmt(math.sin(d[2]) for d in franka.DH),
                   "flange": repr(franka.FLANGE_D), "tcp": repr(franka.TCP_OFFSET),
                   "cy": repr(math.cos(franka.HAND_YAW)), "sy": repr(math.sin(franka.HAND_YAW))}  # fmt: skip


def _native_lib():
    global _lib
    if _lib is None:
        L = native.build("cspace", _source())
        P, I, D = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        L.cspace_hits.argtypes = [I, P, P, I, P, P, I, P, P, P, P, P, I, P, P, P, D, P, I]
        L.cspace_hits.restype = None
        _lib = L
    return _lib


N_BODIES = 8
"""Links 1–7 and the hand (its boxes in the TCP frame)."""


def _frames(q: torch.Tensor) -> list[torch.Tensor]:
    """``[(M, 4, 4)] * 8``: the frames of links 1–7 and the TCP frame (the hand's boxes are given in it)."""
    frames, _, tcp = franka.forward(q)
    return frames + [tcp]


class FrankaCSpace:
    """Joint-space free test of the Franka arm among axis-aligned obstacle boxes, on a coarse joint grid.

    ``lo (7,)``: the joint grid's origin; ``cell``: its cell size (rad), the same as the ``BoxWorld``'s. A box of coarse
    cells ``[a, b)`` is free when its enclosure misses every obstacle, or when its two halves (split along the widest
    axis) are free, down to single cells. Per tested box the obstacles it meets are cached as a bit mask, so moving
    obstacle ``i`` re-tests bit ``i`` only."""

    def __init__(self, obstacles: list, lo, cell: float, margin: float = 1e-6, opening: float = franka.FINGER_OPEN,
                 budget: int = 256, device: str = "cpu"):  # fmt: skip
        self.lo = np.asarray(lo, dtype=np.float64)
        self.cell, self.margin, self.device = float(cell), float(margin), torch.device(device)
        dt = torch.float64
        self.obs = [(torch.tensor(a, dtype=dt), torch.tensor(b, dtype=dt)) for a, b in obstacles]
        # body boxes in their own frames: (B_j, 3) lo / hi; the hand has several
        self.boxes = [[LINK_BOXES[k]] for k in range(1, 8)] + [hand_boxes(opening)]
        self.lo_b = [torch.tensor([b[0] for b in bs], dtype=dt) for bs in self.boxes]
        self.hi_b = [torch.tensor([b[1] for b in bs], dtype=dt) for bs in self.boxes]
        self.corners = [torch.cat([_corners(lo_, hi_) for lo_, hi_ in bs]) for bs in self.boxes]  # (8 B_j, 3)
        self.L = self._levers()
        # vectorised enclosure: all corners stacked, a body index per corner, the joints that move each body
        self.C = torch.cat(self.corners)  # (Ctot, 3) in the body frames
        self.body_of = torch.cat([torch.full((c.shape[0],), j) for j, c in enumerate(self.corners)])
        self.moves = torch.tensor([[k <= min(j, 6) for j in range(N_BODIES)] for k in range(7)])  # (7, 8)
        L0 = np.where(np.isfinite(self.L), self.L, 0.0)
        # second-order term: S[k, j] = Σ_{i > k, i moves j} L[i, j] h_i = (U @ (L0 * h)) with U[k, i] = [i > k]
        self.L0 = torch.tensor(L0)
        self.U = torch.triu(torch.ones(7, 7, dtype=torch.float64), diagonal=1)
        self.mid = torch.cat([0.5 * (lo_ + hi_) for lo_, hi_ in zip(self.lo_b, self.hi_b)])  # (nb, 3)
        self.half = torch.cat([0.5 * (hi_ - lo_) for lo_, hi_ in zip(self.lo_b, self.hi_b)])
        self.box_body = torch.cat([torch.full((lo_.shape[0],), j) for j, lo_ in enumerate(self.lo_b)])  # (nb,)
        self._nat = {"C": self.C.numpy().copy(), "body_of": self.body_of.numpy().astype(np.int64),
                     "mid": self.mid.numpy().copy(), "half": self.half.numpy().copy(),
                     "box_body": self.box_body.numpy().astype(np.int64), "L0": self.L0.numpy().copy(),
                     "moves": self.moves.numpy().astype(np.uint8)}  # fmt: skip
        for k in list(self._nat):
            self._nat["p" + k] = self._nat[k].ctypes.data
        self._nat["nC"], self._nat["nNB"] = self.C.shape[0], self.mid.shape[0]
        self._obs_np: dict = {}
        self._nt = native.threads()
        self.budget = int(budget)
        self.cache: dict[tuple, int] = {}
        self.cache_ver: dict[tuple, tuple] = {}
        self.ver = [0] * len(self.obs)
        self.tests = 0

    # ------------------------------------------------------------------------------------------ geometry
    def _levers(self) -> np.ndarray:
        """``L[i, j]`` (joints 0–6 × bodies 0–7): a bound on the distance from joint ``i``'s origin to any point of body
        ``j`` over all configurations — the DH translation norms from frame ``i`` to the body frame plus the body's
        corner radius (``inf`` where joint ``i`` does not move body ``j``)."""
        tr = [math.hypot(a, d) for a, d, _ in franka.DH]  # origin of frame m in frame m-1
        rad = [float(torch.linalg.norm(c, dim=-1).max()) for c in self.corners]
        L = np.full((7, N_BODIES), np.inf)
        for j in range(N_BODIES):
            last = min(j, 6)  # body j < 7 rides on frame j; the hand on frame 6 (link 7) + flange + TCP offset
            for i in range(last + 1):
                chain = sum(tr[m] for m in range(i + 1, last + 1))
                if j == 7:
                    chain += franka.FLANGE_D + franka.TCP_OFFSET
                L[i, j] = chain + rad[j]
        return L

    def enclosure(self, qc: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Oriented boxes ``(centres (M, nb, 3), axes (M, nb, 3, 3), half-extents (M, nb, 3))`` — every box of every
        body (``box_body`` gives its body) — that contain the bodies at every configuration of the joint boxes
        ``qc ± h`` (``(M, 7)`` each)."""
        M = qc.shape[0]
        F = torch.stack(_frames(qc), 1)  # (M, 8, 4, 4)
        Rb, tb = F[:, :, :3, :3], F[:, :, :3, 3]
        Rc, tc = Rb[:, self.body_of], tb[:, self.body_of]  # (M, Ctot, 3, 3), (M, Ctot, 3)
        pts = tc + (Rc @ self.C[None, :, :, None]).squeeze(-1)  # (M, Ctot, 3) corners in the world
        o, z = tb[:, :7], Rb[:, :7, :, 2]  # joint k's axis: z of link k+1's frame through its origin
        rel = pts[:, :, None] - o[:, None]  # (M, Ctot, 7, 3)
        dist = torch.linalg.norm(torch.linalg.cross(rel, z[:, None].expand_as(rel), dim=-1), dim=-1)  # (M, Ctot, 7)
        rho = torch.full((M, N_BODIES, 7), -torch.inf, dtype=qc.dtype)
        rho = rho.scatter_reduce(1, self.body_of[None, :, None].expand(M, -1, 7), dist, "amax")  # (M, 8, 7)
        second = torch.einsum("ki,mi,ij->mkj", self.U, h, self.L0)  # (M, 7, 8): Σ_{i>k} L[i, j] h_i
        delta = (h[:, :, None] * (rho.transpose(1, 2) + second) * self.moves[None]).sum(1)  # (M, 8)
        Rbox = Rb[:, self.box_body]  # (M, nb, 3, 3)
        c = tb[:, self.box_body] + (Rbox @ self.mid[None, :, :, None]).squeeze(-1)
        hh = self.half[None] + (delta[:, self.box_body] + self.margin)[..., None]
        return c, Rbox, hh

    def _hits(self, qc: torch.Tensor, h: torch.Tensor, which: list[int]) -> np.ndarray:
        """``(M,)`` int64 bit masks: bit ``i`` set iff obstacle ``i`` (of ``which``) meets the enclosure. The compiled
        kernel (``cspace_hits``) unless ``HERMES_NATIVE=0``; ``_hits_reference`` is the PyTorch reference."""
        if not native.enabled():
            return self._hits_reference(qc, h, which)
        q = np.ascontiguousarray(qc.numpy() if isinstance(qc, torch.Tensor) else qc, dtype=np.float64)
        hh = np.ascontiguousarray(h.numpy() if isinstance(h, torch.Tensor) else h, dtype=np.float64)
        M = q.shape[0]
        mask = np.zeros(M, dtype=np.int64)
        if M == 0 or not which:
            return mask
        key = tuple(which)
        if self._obs_np.get(key) is None:  # obstacle arrays per subset, rebuilt when an obstacle moves
            self._obs_np[key] = (np.ascontiguousarray(np.stack([self.obs[i][0].numpy() for i in which])),
                                 np.ascontiguousarray(np.stack([self.obs[i][1].numpy() for i in which])),
                                 np.array([1 << i for i in which], dtype=np.int64))  # fmt: skip
        olo, ohi, bits = self._obs_np[key]
        n = self._nat
        _native_lib().cspace_hits(M, q.ctypes.data, hh.ctypes.data, n["nC"], n["pC"], n["pbody_of"], n["nNB"],
                                  n["pmid"], n["phalf"], n["pbox_body"], n["pL0"], n["pmoves"], len(which),
                                  olo.ctypes.data, ohi.ctypes.data, bits.ctypes.data, self.margin, mask.ctypes.data,
                                  self._nt)  # fmt: skip
        self.tests += M
        return mask

    def _hits_reference(self, qc: torch.Tensor, h: torch.Tensor, which: list[int]) -> np.ndarray:
        """The PyTorch reference of ``_hits``."""
        M = qc.shape[0]
        mask = np.zeros(M, dtype=np.int64)
        if M == 0 or not which:
            return mask
        c, R, hh = self.enclosure(qc, h)
        nb = c.shape[1]
        olo = torch.stack([self.obs[i][0] for i in which])
        ohi = torch.stack([self.obs[i][1] for i in which])
        hit = obb_hits_matrix(c.reshape(-1, 3), R.reshape(-1, 3, 3), hh.reshape(-1, 3), olo, ohi)
        hit = hit.reshape(M, nb, len(which)).any(1).numpy()  # (M, K)
        for col, i in enumerate(which):
            mask |= hit[:, col].astype(np.int64) << i
        self.tests += M
        return mask

    def _boxes(self, keys: list[tuple]) -> tuple[torch.Tensor, torch.Tensor]:
        a = np.array([k[0] for k in keys], dtype=np.float64)
        b = np.array([k[1] for k in keys], dtype=np.float64)
        qlo, qhi = self.lo + a * self.cell, self.lo + b * self.cell
        qc, h = 0.5 * (qlo + qhi), 0.5 * (qhi - qlo)
        return (qc, h) if native.enabled() else (torch.tensor(qc), torch.tensor(h))

    def _masks(self, keys: list[tuple]) -> list[int]:
        """Obstacle bit masks of coarse-cell boxes, cached with the obstacle versions they were computed at: a box
        whose cached versions are stale (an obstacle moved since) is re-tested — lazily, only when asked for."""
        ver = tuple(self.ver)
        new = [k for k in dict.fromkeys(keys) if self.cache_ver.get(k) != ver]
        if new:
            qc, h = self._boxes(new)
            for k, m in zip(new, self._hits(qc, h, list(range(len(self.obs))))):
                self.cache[k] = int(m)
                self.cache_ver[k] = ver
        return [self.cache[k] for k in keys]

    # ------------------------------------------------------------------------------------------ API
    def free_boxes(self, boxes: list[tuple[tuple[int, ...], tuple[int, ...]]]) -> list[bool]:
        """For each coarse-cell box ``[a, b)``: every configuration is collision-free. Batched over the boxes and over
        their bisection levels; a box whose bisection needs more than ``budget`` sub-boxes counts as not free
        (conservative)."""
        out = [True] * len(boxes)
        todo = [(r, (tuple(a), tuple(b))) for r, (a, b) in enumerate(boxes)]
        used = [0] * len(boxes)
        while todo:
            masks = self._masks([k for _, k in todo])
            nxt = []
            for (r, (x, y)), m in zip(todo, masks):
                if m == 0 or not out[r]:
                    continue
                w = [y[d] - x[d] for d in range(7)]
                d = int(np.argmax(w))
                used[r] += 2
                if w[d] <= 1 or used[r] > self.budget:
                    out[r] = False
                    continue
                mid = x[d] + w[d] // 2
                nxt += [(r, (x, y[:d] + (mid,) + y[d + 1 :])), (r, (x[:d] + (mid,) + x[d + 1 :], y))]
            todo = [t for t in nxt if out[t[0]]]
        return out

    def free_box(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        """Every configuration of the coarse-cell box ``[a, b)`` is collision-free (the ``BoxWorld`` predicate)."""
        return self.free_boxes([(a, b)])[0]

    def move_obstacle(self, i: int, lo, hi) -> None:
        """Obstacle ``i`` moves to ``[lo, hi]``: O(1) — its version is bumped, and every cached box is re-tested the
        next time it is asked for (``_masks``)."""
        self.obs[i] = (torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64))
        self._obs_np.clear()
        self.ver[i] += 1

    def collides(self, q: torch.Tensor) -> torch.Tensor:
        """``(M,)`` bool: the arm at ``q (M, 7)`` meets an obstacle (exact boxes, no growth): closed-loop accounting."""
        return torch.from_numpy(self._exact(q) != 0)

    def _exact(self, q: torch.Tensor) -> np.ndarray:
        saved, self.margin = self.margin, 0.0
        try:
            return self._hits(q.to(torch.float64), torch.zeros_like(q, dtype=torch.float64), list(range(len(self.obs))))
        finally:
            self.margin = saved

    def tcp_ball(self, qc: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(M, 3)`` TCP at ``qc`` and ``(M,)`` radius of a ball holding the TCP over the joint boxes ``qc ± h``."""
        F = _frames(qc)
        p = F[7][:, :3, 3]
        lev = [math.hypot(a, d) for a, d, _ in franka.DH]
        tool = franka.FLANGE_D + franka.TCP_OFFSET
        Lp = [sum(lev[m] for m in range(i + 1, 7)) + tool for i in range(7)]  # joint i origin → TCP bound
        r = torch.zeros(qc.shape[0], dtype=qc.dtype)
        for k in range(7):
            rho = torch.linalg.norm(torch.linalg.cross(p - F[k][:, :3, 3], F[k][:, :3, 2], dim=-1), dim=-1)
            r += h[:, k] * (rho + sum(Lp[i] * h[:, i] for i in range(k + 1, 7)))
        return p, r + self.margin

    def target_box(self, q_goal, goal_lo, goal_hi) -> tuple[np.ndarray, np.ndarray] | None:
        """The largest joint box of whole coarse cells around ``q_goal`` — ``s`` cells per side, centred on the cell
        holding ``q_goal`` (odd ``s``) or on the nearest cell corner (even ``s``) — whose every configuration puts the
        TCP inside ``[goal_lo, goal_hi]``; None if not even the cell holding ``q_goal`` does."""
        x = (np.asarray(q_goal, dtype=np.float64) - self.lo) / self.cell
        c, g = np.floor(x).astype(np.int64), np.round(x).astype(np.int64)
        glo, ghi = torch.tensor(goal_lo, dtype=torch.float64), torch.tensor(goal_hi, dtype=torch.float64)
        best = None
        for s in range(1, 64):
            a = c - (s - 1) // 2 if s % 2 else g - s // 2
            b = a + s
            qc, h = (torch.as_tensor(x) for x in self._boxes([(tuple(a), tuple(b))]))
            p, r = self.tcp_ball(qc, h)
            if not bool(((p - r[:, None] >= glo) & (p + r[:, None] <= ghi)).all()):
                break
            best = (self.lo + a * self.cell, self.lo + b * self.cell)
        return best

    def tcp_radius(self, q, s: int) -> float:
        """Radius of the TCP ball of the ``s``-cell box ``target_box`` would try first around ``q`` (diagnostics)."""
        qc = torch.tensor(np.asarray(q, dtype=np.float64))[None]
        return float(self.tcp_ball(qc, torch.full((1, 7), s * self.cell / 2, dtype=torch.float64))[1][0])
