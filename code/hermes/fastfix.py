"""Compiled 1-D fixpoints and the runtime test (D13 note §2.2, §4.6), C++ on the CPU (built by ``hermes.native``).

- ``invariant_cpp`` / ``reach_cpp``: the passes of ``AxisEngine.invariant`` / ``reach`` (2-D prefix sums of the
  complement of the current set and of the safe positions, then every cell × input against its successor and swept
  windows), each pass after the first restricted to the positions whose successor window holds a cell the last pass
  changed (a cell's verdict can change only then: exact). OpenMP over cells with ``nt`` threads; ``ctypes`` releases
  the GIL, so independent problems also run side by side from Python threads.
- ``rows_cpp``: ``AxisEngine.levels_rows`` / ``rank_rows`` read in place on a ``RankBank``'s rows.

Results equal the PyTorch reference exactly (``hermes/tests/test_axis.py``, ``test_native.py``).
"""

from __future__ import annotations

import ctypes

import numpy as np
import torch

from . import native

_CPP = r"""
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
extern "C" {
// One pass: out[ip, iv] = some input keeps every successor in X and every swept cell in S. Only the positions in
// `cand` (null: all) and the cells in `need` (null: all) are evaluated; the others get `dflt` (the caller knows them).
static void pass(const uint8_t* S, const uint8_t* X, int n, int nv, int L, const int* p_lo, const int* p_hi,
                 const int* v_lo, const int* v_hi, const int* s_lo, const int* s_hi, const uint8_t* v_ok,
                 const uint8_t* cand, const uint8_t* need, uint8_t dflt, uint8_t* out, int nt) {
  std::vector<int> PX((n + 1) * (nv + 1), 0), PS(n + 1, 0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < nv; ++j)
      PX[(i + 1) * (nv + 1) + j + 1] = PX[i * (nv + 1) + j + 1] + PX[(i + 1) * (nv + 1) + j] - PX[i * (nv + 1) + j]
                                       + (X[i * nv + j] ? 0 : 1);
  for (int i = 0; i < n; ++i) PS[i + 1] = PS[i] + (S[i] ? 0 : 1);
  #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1 && n * nv > 4096)
  for (int ip = 0; ip < n; ++ip)
    for (int iv = 0; iv < nv; ++iv) {
      if ((cand && !cand[ip]) || (need && !need[ip * nv + iv])) { out[ip * nv + iv] = dflt; continue; }
      uint8_t ok = 0;
      for (int l = 0; l < L && !ok; ++l) {
        int t = iv * L + l;
        if (!v_ok[t]) continue;
        int plo = ip + p_lo[t], phi = ip + p_hi[t], slo = ip + s_lo[t], shi = ip + s_hi[t];
        if (plo < 0 || phi >= n || slo < 0 || shi >= n) continue;
        int vlo = v_lo[t], vhi = v_hi[t];
        int bx = PX[(phi + 1) * (nv + 1) + vhi + 1] - PX[plo * (nv + 1) + vhi + 1] - PX[(phi + 1) * (nv + 1) + vlo]
                 + PX[plo * (nv + 1) + vlo];
        if (bx != 0 || PS[shi + 1] - PS[slo] != 0) continue;
        ok = 1;
      }
      out[ip * nv + iv] = ok;
    }
}

// The successor window over all inputs: a cell at ip has successors in positions [ip + plo, ip + phi].
static void window(int nv, int L, const int* p_lo, const int* p_hi, const uint8_t* v_ok, int* plo, int* phi) {
  *plo = 1 << 30; *phi = -(1 << 30);
  for (int t = 0; t < nv * L; ++t)
    if (v_ok[t]) { *plo = std::min(*plo, p_lo[t]); *phi = std::max(*phi, p_hi[t]); }
}

// cand[ip] = some position i in `hit` has ip + plo <= i <= ip + phi (ip's successors can include i): the only
// positions whose verdict a change at `hit` can change (the worklist of the passes, at position granularity)
static void dilate(const uint8_t* hit, int n, int plo, int phi, uint8_t* cand) {
  std::vector<int> d(n + 1, 0);
  for (int i = 0; i < n; ++i)
    if (hit[i]) {
      int a = std::max(0, i - phi), b = std::min(n - 1, i - plo);
      if (a <= b) { d[a] += 1; d[b + 1] -= 1; }
    }
  int run = 0;
  for (int i = 0; i < n; ++i) { run += d[i]; cand[i] = run > 0; }
}

void invariant(const uint8_t* S, const uint8_t* X0, int n, int nv, int L, const int* p_lo, const int* p_hi,
               const int* v_lo, const int* v_hi, const int* s_lo, const int* s_hi, const uint8_t* v_ok, uint8_t* X,
               int nt) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < nv; ++j) X[i * nv + j] = (S[i] && X0[i * nv + j]) ? 1 : 0;
  int plo, phi;
  window(nv, L, p_lo, p_hi, v_ok, &plo, &phi);
  std::vector<uint8_t> adm(n * nv), removed(n), cand(n);
  const uint8_t* cp = nullptr;  // the first pass sees every position
  while (true) {
    pass(S, X, n, nv, L, p_lo, p_hi, v_lo, v_hi, s_lo, s_hi, v_ok, cp, X, 1, adm.data(), nt);
    bool changed = false;
    std::fill(removed.begin(), removed.end(), 0);
    for (int k = 0; k < n * nv; ++k)
      if (X[k] && !adm[k]) { X[k] = 0; changed = true; removed[k / nv] = 1; }
    if (!changed) return;
    dilate(removed.data(), n, plo, phi, cand.data());  // only cells whose successors lost a cell can lose their input
    cp = cand.data();
  }
}

void reach(const uint8_t* S, const uint8_t* K, const uint8_t* X0, int n, int nv, int L, const int* p_lo,
           const int* p_hi, const int* v_lo, const int* v_hi, const int* s_lo, const int* s_hi, const uint8_t* v_ok,
           int16_t* rank, int nt) {
  std::vector<uint8_t> X(n * nv), adm(n * nv), need(n * nv), added(n, 0), cand(n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < nv; ++j) {
      X[i * nv + j] = (K[i * nv + j] && S[i]) ? 1 : 0;
      rank[i * nv + j] = X[i * nv + j] ? 0 : 32767;
      if (X[i * nv + j]) added[i] = 1;
    }
  int plo, phi;
  window(nv, L, p_lo, p_hi, v_ok, &plo, &phi);
  for (int k = 1;; ++k) {
    // layer k: cells outside X whose successors can include a cell of layer k - 1 (any other was decided before)
    dilate(added.data(), n, plo, phi, cand.data());
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < nv; ++j) need[i * nv + j] = !X[i * nv + j] && S[i] && X0[i * nv + j];
    pass(S, X.data(), n, nv, L, p_lo, p_hi, v_lo, v_hi, s_lo, s_hi, v_ok, cand.data(), need.data(), 0, adm.data(),
         nt);
    int nw = 0;
    std::fill(added.begin(), added.end(), 0);
    for (int c = 0; c < n * nv; ++c)
      if (need[c] && adm[c]) { rank[c] = k; ++nw; added[c / nv] = 1; }
    if (nw == 0) return;
    for (int c = 0; c < n * nv; ++c)
      if (rank[c] == k) X[c] = 1;
  }
}

// sweep_extent (synth.abstraction): min (lower) or max over t in [0, dt] of v t + a t^2 / 2, the same operations
static inline double sweep(double v, double a, double dt, bool lower) {
  double end = v * dt + 0.5 * a * dt * dt;
  double ts = a != 0.0 ? -v / a : 0.0;
  bool in = ts > 0.0 && ts < dt;
  double mid = in ? v * ts + 0.5 * a * ts * ts : 0.0;
  double m = in ? mid : 0.0;
  return lower ? std::min(std::min(0.0, end), m) : std::max(std::max(0.0, end), m);
}

// AxisEngine.levels_rows / rank_rows on the rows of a RankBank: row m is rows[m] (n[m], nv) int16 and Ss[m] (n[m],).
// bound given: out[q, l] = input box l at (p[q], v[q]) of row idx[q] keeps every successor cell at rank <= bound[q]
// and every swept cell in S (the same operations as the PyTorch levels_bank); bound == null: rank[q] = the rank of the
// cell holding (p[q], v[q]) (rank_bank), RANK_INF off the grid.
void rows(int nv, int L, const uint64_t* rows, const uint64_t* Ss, const long* nr, const double* lo, int Q,
          const long* idx, const double* P, const double* V, const int* bound, const double* a_lo,
          const double* a_hi, double dt, double eta, double eta_v, double w_p, double w_v, double v0, double eps,
          uint8_t* out, int* rank) {
  for (int q = 0; q < Q; ++q) {
    long m = idx[q], n = nr[m];
    const int16_t* R = (const int16_t*)rows[m];
    const uint8_t* Sm = (const uint8_t*)Ss[m];
    double p = P[q] - lo[m], v = V[q];
    if (!bound) {
      long ip = (long)std::floor(p / eta), iv = (long)std::floor((v - v0) / eta_v);
      rank[q] = (ip >= 0 && ip < n && iv >= 0 && iv < nv) ? (int)R[ip * nv + iv] : 32767;
      continue;
    }
    for (int l = 0; l < L; ++l) {
      long kp_lo = (long)std::floor((p + v * dt + 0.5 * a_lo[l] * dt * dt - w_p) / eta - eps);
      long kp_hi = (long)std::ceil((p + v * dt + 0.5 * a_hi[l] * dt * dt + w_p) / eta + eps) - 1;
      long kv_lo = (long)std::floor((v + a_lo[l] * dt - w_v - v0) / eta_v - eps);
      long kv_hi = (long)std::ceil((v + a_hi[l] * dt + w_v - v0) / eta_v + eps) - 1;
      long ks_lo = (long)std::floor((p + sweep(v, a_lo[l], dt, true) - w_p) / eta - eps);
      long ks_hi = (long)std::ceil((p + sweep(v, a_hi[l], dt, false) + w_p) / eta + eps) - 1;
      bool ok = kp_lo >= 0 && kp_hi < n && kv_lo >= 0 && kv_hi < nv && ks_lo >= 0 && ks_hi < n;
      if (!ok) { out[(size_t)q * L + l] = 0; continue; }
      int worst = -1;
      for (long ip = kp_lo; ip <= kp_hi; ++ip)
        for (long iv = kv_lo; iv <= kv_hi; ++iv) worst = std::max(worst, (int)R[ip * nv + iv]);
      bool bad = false;
      for (long is = ks_lo; is <= ks_hi && !bad; ++is) bad = !Sm[is];
      out[(size_t)q * L + l] = worst <= bound[q] && !bad;
    }
  }
}
}
"""


def cpp() -> ctypes.CDLL:
    """The C++ kernels (built on first use)."""
    lib = native.build("fastfix", _CPP)
    if not getattr(lib, "_typed", False):
        P_, I_, D_ = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        lib.rows.argtypes = [I_, I_, P_, P_, P_, P_, I_, P_, P_, P_, P_, P_, P_] + [D_] * 7 + [P_, P_]
        lib._typed = True
    return lib


def tables(eng) -> tuple:
    """The engine's transition tables as NumPy arrays: ``p_lo, p_hi, v_lo, v_hi, s_lo, s_hi (nv, L)`` int32,
    ``v_ok (nv, L)`` uint8."""
    f = lambda t: np.ascontiguousarray(t.cpu().numpy().astype(np.int32))  # noqa: E731
    return (f(eng.p_lo), f(eng.p_hi), f(eng.v_lo), f(eng.v_hi), f(eng.s_lo), f(eng.s_hi),
            np.ascontiguousarray(eng.v_ok.cpu().numpy().astype(np.uint8)))  # fmt: skip


def _u8(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.uint8)


def invariant_cpp(S, X0, t: tuple, nt: int | None = None) -> np.ndarray:
    """``(n, nv)`` bool invariant set of ``S (n,)`` within ``X0 (n, nv)`` (``tables(eng)``)."""
    n, nv = X0.shape
    S8, X08, X = _u8(S), _u8(X0), np.empty((n, nv), dtype=np.uint8)
    cpp().invariant(native.ptr(S8), native.ptr(X08), n, nv, t[0].shape[1], *(native.ptr(x) for x in t[:6]),
                    native.ptr(t[6]), native.ptr(X), native.threads() if nt is None else nt)  # fmt: skip
    return X.view(np.bool_)


def reach_cpp(S, K, X0, t: tuple, nt: int | None = None) -> np.ndarray:
    """``(n, nv)`` int16 rank map to ``K`` inside ``S``, ``X0`` (``RANK_INF``: not reached)."""
    n, nv = K.shape
    S8, K8, X08, rank = _u8(S), _u8(K), _u8(X0), np.empty((n, nv), dtype=np.int16)
    cpp().reach(native.ptr(S8), native.ptr(K8), native.ptr(X08), n, nv, t[0].shape[1], *(native.ptr(x) for x in t[:6]),
                native.ptr(t[6]), native.ptr(rank), native.threads() if nt is None else nt)  # fmt: skip
    return rank


def rows_cpp(eng, B, idx, p, v, bound, eps: float) -> torch.Tensor:
    """``levels_rows`` (``bound`` given: ``(Q, L)`` bool) or ``rank_rows`` (``bound`` None: ``(Q,)`` int32) on the
    rows of the ``RankBank`` ``B``, in place."""
    k = eng.kind
    rp, sp, nr = B.ptrs()
    c = lambda x, dt: np.ascontiguousarray(x.detach().cpu().numpy().astype(dt, copy=False))  # noqa: E731
    Q, L = idx.shape[0], eng.L
    ix, pq, vq, lo_ = (
        c(idx, np.int64),
        c(p.to(torch.float64), np.float64),
        c(v.to(torch.float64), np.float64),
        c(B.lo, np.float64),
    )
    a_lo, a_hi = c(eng.levels - eng.half, np.float64), c(eng.levels + eng.half, np.float64)
    if bound is None:
        rank, out, bq = np.zeros(Q, dtype=np.int32), np.zeros(1, dtype=np.uint8), None
    else:
        rank, out, bq = np.zeros(1, dtype=np.int32), np.zeros((Q, L), dtype=np.uint8), c(bound, np.int32)
    q = native.ptr
    cpp().rows(eng.nv, L, q(rp), q(sp), q(nr), q(lo_), Q, q(ix), q(pq), q(vq), None if bq is None else q(bq), q(a_lo),
               q(a_hi), k.dt, k.eta, k.eta_v, k.w_p, k.w_v, k.v0, eps, q(out), q(rank))  # fmt: skip
    return torch.from_numpy(rank) if bound is None else torch.from_numpy(out.view(np.bool_))
