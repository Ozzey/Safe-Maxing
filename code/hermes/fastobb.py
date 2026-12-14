"""The obstacle tick's box test in C++ on the CPU (D13 note §4.6): no GPU launch, copy or synchronisation in the tick.

``obb_hits`` is ``sets.obb_hits`` (the strict bounding-box prefilter, then the exact separating-axis test over the 3
obstacle axes, the 3 box axes and their 9 cross products with ``1e-12`` slack; the box's bounds computed as in the
Warp kernel), so decisions equal the PyTorch and Warp versions (``hermes/tests``). ``tiles_unsafe`` is
``ObstacleLayer.all_unsafe`` in one call: per tile the vertices' link boxes (a cell is hit if one of its 8 vertices
is) and the cells' hand boxes, lattice columns whose bounds no obstacle meets skipped (their boxes lie inside them).
"""

from __future__ import annotations

import ctypes

import numpy as np

from . import native

_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
extern "C" {
static inline double ad(double x) { return std::fabs(x); }

void aabb(int M, const double* c, const double* R, const double* h, double* lo, double* hi) {
  for (int m = 0; m < M; ++m) {
    const double* r = R + (size_t)m * 9; const double* hm = h + (size_t)m * 3; const double* cm = c + (size_t)m * 3;
    for (int i = 0; i < 3; ++i) {
      double e = ad(r[i * 3]) * hm[0] + ad(r[i * 3 + 1]) * hm[1] + ad(r[i * 3 + 2]) * hm[2];
      lo[(size_t)m * 3 + i] = cm[i] - e; hi[(size_t)m * 3 + i] = cm[i] + e;
    }
  }
}

static inline bool sep(const double* ax, const double* T, const double* R, const double* h, const double* hb) {
  double rA = h[0] * ad(ax[0] * R[0] + ax[1] * R[3] + ax[2] * R[6]);
  rA += h[1] * ad(ax[0] * R[1] + ax[1] * R[4] + ax[2] * R[7]);
  rA += h[2] * ad(ax[0] * R[2] + ax[1] * R[5] + ax[2] * R[8]);
  double rB = hb[0] * ad(ax[0]) + hb[1] * ad(ax[1]) + hb[2] * ad(ax[2]);
  return ad(T[0] * ax[0] + T[1] * ax[1] + T[2] * ax[2]) > rA + rB + 1e-12;
}

// one oriented box against K obstacles: the strict bounds prefilter, then the exact SAT
static inline uint8_t hit1(const double* c, const double* R, const double* h, const double* lo, const double* hi,
                           int K, const double* olo, const double* ohi) {
  bool cand = false;
  for (int k = 0; k < K && !cand; ++k) {
    const double *a = olo + k * 3, *b = ohi + k * 3;
    cand = lo[0] < b[0] && hi[0] > a[0] && lo[1] < b[1] && hi[1] > a[1] && lo[2] < b[2] && hi[2] > a[2];
  }
  if (!cand) return 0;
  for (int k = 0; k < K; ++k) {
    double cb[3], hb[3], T[3];
    for (int i = 0; i < 3; ++i) {
      cb[i] = (olo[k * 3 + i] + ohi[k * 3 + i]) * 0.5;
      hb[i] = (ohi[k * 3 + i] - olo[k * 3 + i]) * 0.5;
      T[i] = cb[i] - c[i];
    }
    bool s = false;
    for (int i = 0; i < 3 && !s; ++i) { double e[3] = {0, 0, 0}; e[i] = 1.0; s = sep(e, T, R, h, hb); }
    for (int j = 0; j < 3 && !s; ++j) { double a[3] = {R[j], R[3 + j], R[6 + j]}; s = sep(a, T, R, h, hb); }
    for (int i = 0; i < 3 && !s; ++i)
      for (int j = 0; j < 3 && !s; ++j) {
        double e[3] = {0, 0, 0}; e[i] = 1.0;
        double a[3] = {R[j], R[3 + j], R[6 + j]};
        double x[3] = {e[1] * a[2] - e[2] * a[1], e[2] * a[0] - e[0] * a[2], e[0] * a[1] - e[1] * a[0]};
        s = sep(x, T, R, h, hb);
      }
    if (!s) return 1;
  }
  return 0;
}

void obb_hits(int M, const double* c, const double* R, const double* h, const double* lo, const double* hi, int K,
              const double* olo, const double* ohi, uint8_t* out, int nt) {
  #pragma omp parallel for schedule(static) num_threads(nt) if (M > 4096)
  for (int m = 0; m < M; ++m)
    out[m] = hit1(c + (size_t)m * 3, R + (size_t)m * 9, h + (size_t)m * 3, lo + (size_t)m * 3, hi + (size_t)m * 3, K,
                  olo, ohi);
}

static inline bool meets(const double* lo, const double* hi, int K, const double* olo, const double* ohi) {
  for (int k = 0; k < K; ++k) {
    const double *a = olo + k * 3, *b = ohi + k * 3;
    if (lo[0] < b[0] && hi[0] > a[0] && lo[1] < b[1] && hi[1] > a[1] && lo[2] < b[2] && hi[2] > a[2]) return true;
  }
  return false;
}

// per tile t: link boxes at (n+1)^3 vertices x 7 links, hand boxes at n^3 cells x nb. Bounds per column of the
// lattice (fixed x, y): cl (T, n+1, n+1, 2, 3) the links' [lo, hi] over the column's vertices, ch (T, n, n, 2, 3) the
// hands' over the column's cells; a column whose bounds no obstacle meets is skipped (its boxes lie inside them).
// U (T, n, n, n): the cell's vertex links or its hand boxes meet an obstacle; any (T,): the tile has a hit cell
void tiles_unsafe(int T, int n, int nb, const double* lc, const double* lR, const double* lh, const double* llo,
                  const double* lhi, const double* hc, const double* hR, const double* hh, const double* hlo,
                  const double* hhi, const double* cl, const double* ch, int K, const double* olo, const double* ohi,
                  uint8_t* U, uint8_t* any, int nt) {
  const int V1 = n + 1, V = V1 * V1 * V1, C = n * n * n;
  uint8_t* vh = new uint8_t[(size_t)T * V]();
  std::memset(U, 0, (size_t)T * C);
  #pragma omp parallel num_threads(nt)
  {
    #pragma omp for schedule(dynamic, 8)
    for (int col = 0; col < T * V1 * V1; ++col) {  // vertices' links, column by column
      const double* b = cl + (size_t)col * 6;
      if (!meets(b, b + 3, K, olo, ohi)) continue;
      int t = col / (V1 * V1), xy = col % (V1 * V1);
      for (int z = 0; z < V1; ++z) {
        int v = xy * V1 + z;
        uint8_t hv = 0;
        for (int k = 6; k >= 0 && !hv; --k) {  // the hand-side links first: they are the ones that hit
          size_t o = ((size_t)t * V + v) * 7 + k;
          hv = hit1(lc + o * 3, lR + o * 9, lh + o * 3, llo + o * 3, lhi + o * 3, K, olo, ohi);
        }
        vh[(size_t)t * V + v] = hv;
      }
    }
    #pragma omp for schedule(dynamic, 8)
    for (int col = 0; col < T * n * n; ++col) {  // cells: a hit vertex, else their hand boxes
      int t = col / (n * n), x = (col / n) % n, y = col % n;
      const uint8_t* w = vh + (size_t)t * V;
      uint8_t* u = U + (size_t)t * C + (size_t)(x * n + y) * n;
      for (int z = 0; z < n; ++z) {
        uint8_t s = 0;
        for (int d = 0; d < 8 && !s; ++d) s = w[((x + (d >> 2)) * V1 + y + ((d >> 1) & 1)) * V1 + z + (d & 1)];
        u[z] = s;
      }
      const double* b = ch + (size_t)col * 6;
      if (!meets(b, b + 3, K, olo, ohi)) continue;
      for (int z = 0; z < n; ++z) {
        if (u[z]) continue;
        size_t cidx = (size_t)(x * n + y) * n + z;
        for (int bb = 0; bb < nb && !u[z]; ++bb) {
          size_t o = (size_t)t * C * nb + cidx * nb + bb;
          u[z] = hit1(hc + o * 3, hR + o * 9, hh + o * 3, hlo + o * 3, hhi + o * 3, K, olo, ohi);
        }
      }
    }
  }
  delete[] vh;
  for (int t = 0; t < T; ++t) {
    uint8_t a = 0;
    for (int c = 0; c < C && !a; ++c) a = U[(size_t)t * C + c];
    any[t] = a;
  }
}
}
"""

_lib = None
_P, _I = ctypes.c_void_p, ctypes.c_int


def lib():
    global _lib
    if _lib is None:
        L = native.build("fastobb", _SRC)
        L.aabb.argtypes = [_I, _P, _P, _P, _P, _P]
        L.obb_hits.argtypes = [_I, _P, _P, _P, _P, _P, _I, _P, _P, _P, _I]
        L.tiles_unsafe.argtypes = [_I, _I, _I] + [_P] * 12 + [_I, _P, _P, _P, _P, _I]
        _lib = L
    return _lib


def _c(a) -> np.ndarray:
    a = a.detach().cpu().numpy() if hasattr(a, "detach") else a
    return np.ascontiguousarray(a, dtype=np.float64)


class Boxes:
    """Oriented boxes ``c (M, 3)``, ``R (M, 3, 3)``, ``h (M, 3)`` packed for the CPU test, with their bounds."""

    def __init__(self, c, R, h):
        self.c, self.R, self.h = _c(c).reshape(-1, 3), _c(R).reshape(-1, 3, 3), _c(h).reshape(-1, 3)
        self.M = self.c.shape[0]
        self.lo, self.hi = np.empty((self.M, 3)), np.empty((self.M, 3))
        p = native.ptr
        lib().aabb(self.M, p(self.c), p(self.R), p(self.h), p(self.lo), p(self.hi))

    def hits(self, olo, ohi, nt: int = 1) -> np.ndarray:
        """``(M,)`` bool, as ``sets.obb_hits``."""
        olo, ohi = _c(olo).reshape(-1, 3), _c(ohi).reshape(-1, 3)
        out = np.zeros(self.M, dtype=np.uint8)
        if self.M and olo.shape[0]:
            p = native.ptr
            lib().obb_hits(self.M, p(self.c), p(self.R), p(self.h), p(self.lo), p(self.hi), olo.shape[0], p(olo),
                           p(ohi), p(out), nt)  # fmt: skip
        return out.view(np.bool_)


class Tiles:
    """Every tile's link boxes ``(T·(n+1)³·7)`` and hand boxes ``(T·n³·nb)``, in ``all_unsafe``'s order."""

    def __init__(self, links: Boxes, hand: Boxes, T: int, n: int, nb: int):
        self.links, self.hand, self.T, self.n, self.nb = links, hand, T, n, nb
        V1 = n + 1
        lo, hi = links.lo.reshape(T, V1, V1, V1 * 7, 3).min(-2), links.hi.reshape(T, V1, V1, V1 * 7, 3).max(-2)
        self.cl = np.ascontiguousarray(np.stack([lo, hi], -2))  # (T, n+1, n+1, 2, 3) per column of vertices
        lo, hi = hand.lo.reshape(T, n, n, n * nb, 3).min(-2), hand.hi.reshape(T, n, n, n * nb, 3).max(-2)
        self.ch = np.ascontiguousarray(np.stack([lo, hi], -2))  # (T, n, n, 2, 3) per column of cells

    def unsafe(self, olo, ohi, nt: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """``(T, n, n, n)`` bool hit cells and ``(T,)`` bool tiles with any."""
        olo, ohi = _c(olo).reshape(-1, 3), _c(ohi).reshape(-1, 3)
        T, n = self.T, self.n
        U, anyt = np.zeros((T, n, n, n), dtype=np.uint8), np.zeros(T, dtype=np.uint8)
        L, H, p = self.links, self.hand, native.ptr
        lib().tiles_unsafe(T, n, self.nb, p(L.c), p(L.R), p(L.h), p(L.lo), p(L.hi), p(H.c), p(H.R), p(H.h), p(H.lo),
                           p(H.hi), p(self.cl), p(self.ch), olo.shape[0], p(olo), p(ohi), p(U), p(anyt),
                           nt)  # fmt: skip
        return U.view(np.bool_), anyt.view(np.bool_)
