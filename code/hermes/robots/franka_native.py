"""Franka kinematics in C++ (D13 note §4.6): the offline build's IK without one GPU launch per joint per iteration.

The same algorithms as ``synth.franka`` / ``synth.sets``, one native call each, OpenMP over rows:

- ``ik``: damped least squares with the exact-nullspace posture pull, joints clipped, the batch-wide early stop
  (``franka.ik``);
- ``ik_grid``: the continuation walk across a tile's vertex lattice (``franka.ik_grid``), every vertex seeded by its
  solved neighbour, in the reference's order;
- ``arm_boxes``: link box centres and axes, and the Lipschitz gains ‖J_c J⁺‖ of each link centre per TCP metre and
  radian (``sets.arm_at``).

Constants are formatted from ``synth.franka`` (one source). 6×6 systems are solved by LU with partial pivoting (as
``torch.linalg.solve``), singular values by cyclic Jacobi; results agree with PyTorch to round-off, and the discrete
verdicts (tiles, paths, winning sets) are compared on real builds (``hermes/tests``, the note §4.6).
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
import torch

from .. import native
from . import franka

_SRC = r"""
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
extern "C" {
static const double DH_A[7] = {%(a)s}, DH_D[7] = {%(d)s}, DH_CA[7] = {%(ca)s}, DH_SA[7] = {%(sa)s};
static const double FLANGE = %(flange)s, TCPO = %(tcp)s, CY = %(cy)s, SY = %(sy)s;

static inline void mul4(const double* A, const double* B, double* C) {  // row-major 4x4
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      C[r * 4 + c] = A[r * 4] * B[c] + A[r * 4 + 1] * B[4 + c] + A[r * 4 + 2] * B[8 + c] + A[r * 4 + 3] * B[12 + c];
}

// frames F[k] (k = 0..6: panda_link1..7) and the TCP frame, base = identity
static void fk(const double* q, double F[7][16], double* tcp) {
  double T[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, D[16];
  for (int k = 0; k < 7; ++k) {
    double ct = std::cos(q[k]), st = std::sin(q[k]), ca = DH_CA[k], sa = DH_SA[k];
    double Dk[16] = {ct, -st, 0, DH_A[k], st * ca, ct * ca, -sa, -DH_D[k] * sa,
                     st * sa, ct * sa, ca, DH_D[k] * ca, 0, 0, 0, 1};
    mul4(T, Dk, F[k]);
    std::memcpy(T, F[k], sizeof(T));
  }
  double H[16];
  std::memcpy(H, T, sizeof(H));
  H[3] += T[2] * FLANGE; H[7] += T[6] * FLANGE; H[11] += T[10] * FLANGE;
  double Rz[16] = {CY, -SY, 0, 0, SY, CY, 0, -0.0, 0, 0, 1, 0, 0, 0, 0, 1};
  mul4(H, Rz, D);
  std::memcpy(tcp, D, sizeof(D));
  tcp[3] += D[2] * TCPO; tcp[7] += D[6] * TCPO; tcp[11] += D[10] * TCPO;
}

static inline void cross(const double* a, const double* b, double* c) {
  c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0];
}

static void jac(double F[7][16], const double* tcp, double J[6][7]) {
  double p[3] = {tcp[3], tcp[7], tcp[11]};
  for (int k = 0; k < 7; ++k) {
    double z[3] = {F[k][2], F[k][6], F[k][10]}, r[3] = {p[0] - F[k][3], p[1] - F[k][7], p[2] - F[k][11]}, c[3];
    cross(z, r, c);
    for (int i = 0; i < 3; ++i) { J[i][k] = c[i]; J[3 + i][k] = z[i]; }
  }
}

static void err(const double* T, const double* tcp, double* e) {  // position error, then rotation_error
  e[0] = T[3] - tcp[3]; e[1] = T[7] - tcp[7]; e[2] = T[11] - tcp[11];
  double d[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      d[i][j] = T[i * 4] * tcp[j * 4] + T[i * 4 + 1] * tcp[j * 4 + 1] + T[i * 4 + 2] * tcp[j * 4 + 2];
  e[3] = 0.5 * (d[2][1] - d[1][2]); e[4] = 0.5 * (d[0][2] - d[2][0]); e[5] = 0.5 * (d[1][0] - d[0][1]);
}

// solve A X = B in place (A n x n, B n x m), LU with partial pivoting
static void solve(double* A, double* B, int n, int m) {
  for (int c = 0; c < n; ++c) {
    int p = c;
    for (int r = c + 1; r < n; ++r) if (std::fabs(A[r * n + c]) > std::fabs(A[p * n + c])) p = r;
    if (p != c) {
      for (int j = 0; j < n; ++j) std::swap(A[c * n + j], A[p * n + j]);
      for (int j = 0; j < m; ++j) std::swap(B[c * m + j], B[p * m + j]);
    }
    double piv = A[c * n + c];
    for (int r = c + 1; r < n; ++r) {
      double f = A[r * n + c] / piv;
      if (f == 0.0) continue;
      for (int j = c; j < n; ++j) A[r * n + j] -= f * A[c * n + j];
      for (int j = 0; j < m; ++j) B[r * m + j] -= f * B[c * m + j];
    }
  }
  for (int c = n - 1; c >= 0; --c)
    for (int j = 0; j < m; ++j) {
      double s = B[c * m + j];
      for (int k = c + 1; k < n; ++k) s -= A[c * n + k] * B[k * m + j];
      B[c * m + j] = s / A[c * n + c];
    }
}

// eigenvalues of a symmetric n x n matrix (cyclic Jacobi), ascending in w
static void eig(double* A, int n, double* w) {
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0.0, tot = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        tot += A[i * n + j] * A[i * n + j];
        if (i != j) off += A[i * n + j] * A[i * n + j];
      }
    if (off <= 1e-30 * tot || off == 0.0) break;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        double apq = A[p * n + q];
        if (apq == 0.0) continue;
        double th = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          double akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          double apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk;
        }
      }
  }
  for (int i = 0; i < n; ++i) w[i] = A[i * n + i];
  std::sort(w, w + n);
}

// one damped-least-squares iteration (franka.ik's loop body): q -> qn
static void ik_iter(const double* T, const double* q, const double* post, double damping, double step,
                    const double* lo, const double* hi, double gain, double* qn) {
  double F[7][16], tcp[16], J[6][7], e[6], JJ[36], A[36];
  fk(q, F, tcp);
  err(T, tcp, e);
  jac(F, tcp, J);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
      double s = 0;
      for (int k = 0; k < 7; ++k) s += J[i][k] * J[j][k];
      JJ[i * 6 + j] = s;
    }
  std::memcpy(A, JJ, sizeof(A));
  for (int i = 0; i < 6; ++i) A[i * 6 + i] += damping;
  double x[6];
  std::memcpy(x, e, sizeof(x));
  solve(A, x, 6, 1);
  double dq[7];
  for (int k = 0; k < 7; ++k) { double s = 0; for (int i = 0; i < 6; ++i) s += J[i][k] * x[i]; dq[k] = s; }
  if (post) {  // dq += (I - J^T (J J^T)^-1 J) g, g = gain (posture - q)
    double g[7], Jg[6];
    for (int k = 0; k < 7; ++k) g[k] = gain * (post[k] - q[k]);
    for (int i = 0; i < 6; ++i) { double s = 0; for (int k = 0; k < 7; ++k) s += J[i][k] * g[k]; Jg[i] = s; }
    std::memcpy(A, JJ, sizeof(A));
    for (int i = 0; i < 6; ++i) A[i * 6 + i] += 1e-12;
    solve(A, Jg, 6, 1);
    for (int k = 0; k < 7; ++k) { double s = 0; for (int i = 0; i < 6; ++i) s += J[i][k] * Jg[i]; dq[k] += g[k] - s; }
  }
  for (int k = 0; k < 7; ++k) qn[k] = std::min(std::max(q[k] + step * dq[k], lo[k]), hi[k]);
}

static void ik_report(const double* T, const double* q, const double* lo, const double* hi, double* pe, double* re,
                      uint8_t* lim, double* smin) {
  double F[7][16], tcp[16], J[6][7], e[6], JJ[36], w[6];
  fk(q, F, tcp);
  err(T, tcp, e);
  *pe = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
  *re = std::sqrt(e[3] * e[3] + e[4] * e[4] + e[5] * e[5]);
  uint8_t l = 0;
  for (int k = 0; k < 7; ++k) l |= (std::fabs(q[k] - lo[k]) < 1e-6) || (std::fabs(hi[k] - q[k]) < 1e-6);
  *lim = l;
  jac(F, tcp, J);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) { double s = 0; for (int k = 0; k < 7; ++k) s += J[i][k] * J[j][k]; JJ[i * 6 + j] = s; }
  eig(JJ, 6, w);
  *smin = std::sqrt(std::max(w[0], 0.0));
}

// franka.ik over M rows in lockstep (the batch-wide stop: every 10 iterations, no joint of any row moved > tol);
// post_stride 0: one posture (7,), 7: one per row, -1: none
void ik(int M, const double* T, const double* q0, const double* post, int post_stride, int iters, double damping,
        double step, const double* lo, const double* hi, double gain, double tol, double* q, double* pe, double* re,
        uint8_t* lim, double* smin, int nt) {
  double* qn = new double[(size_t)M * 7];
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < 7; ++k) q[m * 7 + k] = std::min(std::max(q0[m * 7 + k], lo[k]), hi[k]);
  for (int it = 0; it < iters; ++it) {
    double md = 0.0;
    #pragma omp parallel for schedule(static) reduction(max : md) num_threads(nt) if (M > 16)
    for (int m = 0; m < M; ++m) {
      const double* pm = post_stride < 0 ? nullptr : post + (size_t)m * post_stride;
      ik_iter(T + (size_t)m * 16, q + (size_t)m * 7, pm, damping, step, lo, hi, gain, qn + (size_t)m * 7);
      for (int k = 0; k < 7; ++k) md = std::max(md, std::fabs(qn[m * 7 + k] - q[m * 7 + k]));
    }
    std::memcpy(q, qn, sizeof(double) * M * 7);
    if (it %% 10 == 9 && md < tol) break;
  }
  delete[] qn;
  #pragma omp parallel for schedule(static) num_threads(nt) if (M > 16)
  for (int m = 0; m < M; ++m)
    ik_report(T + (size_t)m * 16, q + (size_t)m * 7, lo, hi, pe + m, re + m, lim + m, smin + m);
}

// franka.ik_grid: vertex positions P (A, B, C, 3), one rotation R (3x3); every vertex `steps` iterations from its
// solved neighbour: outward from the start along C, then B, then A (both ways), as the reference
static void solve_at(const double* P, const double* R, int i, const double* seed, const double* post, int steps,
                     const double* lo, const double* hi, double* out) {
  double T[16] = {R[0], R[1], R[2], P[i * 3], R[3], R[4], R[5], P[i * 3 + 1],
                  R[6], R[7], R[8], P[i * 3 + 2], 0, 0, 0, 1};
  double q[7], qn[7];
  for (int k = 0; k < 7; ++k) q[k] = std::min(std::max(seed[k], lo[k]), hi[k]);
  for (int it = 0; it < steps; ++it) { ik_iter(T, q, post, 1e-3, 0.7, lo, hi, 0.2, qn); std::memcpy(q, qn, sizeof(q)); }
  std::memcpy(out + (size_t)i * 7, q, sizeof(q));
}

void ik_grid(int A, int B, int C, const double* P, const double* R, const double* seed, const double* post,
             int a0, int b0, int c0, int steps, const double* lo, const double* hi, double* Q, int nt) {
  auto id = [&](int a, int b, int c) { return (a * B + b) * C + c; };
  solve_at(P, R, id(a0, b0, c0), seed, post, steps, lo, hi, Q);
  for (int c = c0 + 1; c < C; ++c)
    solve_at(P, R, id(a0, b0, c), Q + (size_t)id(a0, b0, c - 1) * 7, post, steps, lo, hi, Q);
  for (int c = c0 - 1; c >= 0; --c)
    solve_at(P, R, id(a0, b0, c), Q + (size_t)id(a0, b0, c + 1) * 7, post, steps, lo, hi, Q);
  for (int dir = 0; dir < 2; ++dir)
    for (int b = dir ? b0 - 1 : b0 + 1; dir ? b >= 0 : b < B; b += dir ? -1 : 1) {
      int bp = dir ? b + 1 : b - 1;
      #pragma omp parallel for schedule(static) num_threads(nt) if (C > 4)
      for (int c = 0; c < C; ++c) solve_at(P, R, id(a0, b, c), Q + (size_t)id(a0, bp, c) * 7, post, steps, lo, hi, Q);
    }
  for (int dir = 0; dir < 2; ++dir)
    for (int a = dir ? a0 - 1 : a0 + 1; dir ? a >= 0 : a < A; a += dir ? -1 : 1) {
      int ap = dir ? a + 1 : a - 1;
      #pragma omp parallel for schedule(static) num_threads(nt) collapse(2)
      for (int b = 0; b < B; ++b)
        for (int c = 0; c < C; ++c) solve_at(P, R, id(a, b, c), Q + (size_t)id(ap, b, c) * 7, post, steps, lo, hi, Q);
    }
}

static double norm2_3x3(const double* M3) {  // spectral norm: sqrt of the largest eigenvalue of M M^T
  double S[9], w[3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      S[i * 3 + j] = M3[i * 3] * M3[j * 3] + M3[i * 3 + 1] * M3[j * 3 + 1] + M3[i * 3 + 2] * M3[j * 3 + 2];
  eig(S, 3, w);
  return std::sqrt(std::max(w[2], 0.0));
}

// sets.arm_at's link boxes: centre (M, 7, 3), axes (M, 7, 3, 3), gains per TCP metre / radian (M, 7)
void arm_boxes(int M, const double* q, const double* mid, double* centre, double* axes, double* gl, double* gr,
               int nt) {
  #pragma omp parallel for schedule(static) num_threads(nt) if (M > 16)
  for (int m = 0; m < M; ++m) {
    double F[7][16], tcp[16], J[6][7], JJ[36], X[42];
    fk(q + (size_t)m * 7, F, tcp);
    jac(F, tcp, J);
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) {
        double s = 0;
        for (int k = 0; k < 7; ++k) s += J[i][k] * J[j][k];
        JJ[i * 6 + j] = s;
      }
    for (int i = 0; i < 6; ++i)
      for (int k = 0; k < 7; ++k) X[i * 7 + k] = J[i][k];
    solve(JJ, X, 6, 7);  // X = (J J^T)^-1 J, so J+ = X^T (7 x 6)
    for (int k = 0; k < 7; ++k) {
      const double* f = F[k];
      double ck[3];
      for (int i = 0; i < 3; ++i)
        ck[i] = f[i * 4 + 3] + (f[i * 4] * mid[k * 3] + f[i * 4 + 1] * mid[k * 3 + 1] + f[i * 4 + 2] * mid[k * 3 + 2]);
      double Cm[3][7] = {};
      for (int j = 0; j <= k; ++j) {
        double z[3] = {F[j][2], F[j][6], F[j][10]}, r[3] = {ck[0] - F[j][3], ck[1] - F[j][7], ck[2] - F[j][11]}, c[3];
        cross(z, r, c);
        for (int i = 0; i < 3; ++i) Cm[i][j] = c[i];
      }
      double Mk[3][6];
      for (int i = 0; i < 3; ++i)
        for (int t = 0; t < 6; ++t) {
          double s = 0;
          for (int j = 0; j < 7; ++j) s += Cm[i][j] * X[t * 7 + j];
          Mk[i][t] = s;
        }
      double L[9], Rr[9];
      for (int i = 0; i < 3; ++i)
        for (int t = 0; t < 3; ++t) { L[i * 3 + t] = Mk[i][t]; Rr[i * 3 + t] = Mk[i][3 + t]; }
      size_t o = (size_t)m * 7 + k;
      gl[o] = norm2_3x3(L); gr[o] = norm2_3x3(Rr);
      for (int i = 0; i < 3; ++i) {
        centre[o * 3 + i] = ck[i];
        for (int j = 0; j < 3; ++j) axes[o * 9 + i * 3 + j] = f[i * 4 + j];
      }
    }
  }
}
}
"""


def _source() -> str:
    f = lambda xs: ", ".join(repr(float(x)) for x in xs)  # noqa: E731
    return _SRC % {
        "a": f(a for a, _, _ in franka.DH), "d": f(d for _, d, _ in franka.DH),
        "ca": f(math.cos(al) for _, _, al in franka.DH), "sa": f(math.sin(al) for _, _, al in franka.DH),
        "flange": repr(franka.FLANGE_D), "tcp": repr(franka.TCP_OFFSET),
        "cy": repr(math.cos(franka.HAND_YAW)), "sy": repr(math.sin(franka.HAND_YAW)),
    }  # fmt: skip


_lib = None
_P, _I, _D = ctypes.c_void_p, ctypes.c_int, ctypes.c_double


def lib():
    global _lib
    if _lib is None:
        L = native.build("fastkin", _source())
        L.ik.argtypes = [_I, _P, _P, _P, _I, _I, _D, _D, _P, _P, _D, _D, _P, _P, _P, _P, _P, _I]
        L.ik_grid.argtypes = [_I, _I, _I, _P, _P, _P, _P, _I, _I, _I, _I, _P, _P, _P, _I]
        L.arm_boxes.argtypes = [_I, _P, _P, _P, _P, _P, _P, _I]
        _lib = L
    return _lib


def _np(x: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(x.detach().to("cpu", torch.float64).numpy())


def _limits(margin: float) -> tuple[np.ndarray, np.ndarray]:
    lim = np.array(franka.JOINT_LIMITS, dtype=np.float64)
    return np.ascontiguousarray(lim[:, 0] + margin), np.ascontiguousarray(lim[:, 1] - margin)


def ik(target, q0, posture=None, iterations=120, damping=1e-3, step=0.7, limit_margin=0.0, posture_gain=0.2, tol=1e-9,
       nt: int | None = None) -> dict[str, torch.Tensor]:  # fmt: skip
    """``franka.ik`` (identity base) natively; tensors come back on ``q0``'s device."""
    M = q0.shape[0]
    T, Q0 = _np(target).reshape(M, 16), _np(q0).reshape(M, 7)
    if posture is None:
        P, stride = np.zeros(7), -1
    else:
        P = _np(posture)
        stride = 7 if P.ndim == 2 and P.shape[0] == M and M > 1 else 0
        P = np.ascontiguousarray(P.reshape(-1, 7)[: (M if stride else 1)])
    lo, hi = _limits(limit_margin)
    q, pe, re, sm = np.empty((M, 7)), np.empty(M), np.empty(M), np.empty(M)
    lim = np.empty(M, dtype=np.uint8)
    p = native.ptr
    lib().ik(M, p(T), p(Q0), p(P), stride, iterations, damping, step, p(lo), p(hi), posture_gain, tol, p(q), p(pe),
             p(re), p(lim), p(sm), nt or native.threads())  # fmt: skip
    dev = q0.device
    t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    return {"q": t(q), "pos_err": t(pe), "rot_err": t(re), "at_limit": t(lim.astype(np.bool_)), "sigma_min": t(sm)}


def ik_grid(pos, rot, seed, posture, start=(0, 0, 0), steps=12, nt: int | None = None) -> torch.Tensor:
    """``franka.ik_grid`` natively: ``q (A, B, C, 7)`` on ``pos``'s device."""
    A, B, C = pos.shape[:3]
    P, R = _np(pos).reshape(-1, 3), _np(rot).reshape(9)
    S, Po = _np(seed).reshape(7), _np(posture).reshape(7)
    lo, hi = _limits(0.0)
    Q = np.empty((A * B * C, 7))
    p = native.ptr
    lib().ik_grid(A, B, C, p(P), p(R), p(S), p(Po), *(int(s) for s in start), steps, p(lo), p(hi), p(Q),
                  nt or native.threads())  # fmt: skip
    return torch.from_numpy(Q.reshape(A, B, C, 7)).to(pos.device)


def arm_boxes(q, nt: int | None = None) -> tuple[torch.Tensor, ...]:
    """Link box centres ``(M, 7, 3)``, axes ``(M, 7, 3, 3)`` and gains ``(M, 7)`` per TCP metre and radian."""
    from ..sets import LINK_BOXES  # noqa: PLC0415

    M = q.shape[0]
    mid = np.ascontiguousarray([[0.5 * (lo + hi) for lo, hi in zip(*LINK_BOXES[k])] for k in range(1, 8)],
                               dtype=np.float64)  # fmt: skip
    c, ax, gl, gr = np.empty((M, 7, 3)), np.empty((M, 7, 3, 3)), np.empty((M, 7)), np.empty((M, 7))
    p = native.ptr
    lib().arm_boxes(M, p(_np(q).reshape(M, 7)), p(mid), p(c), p(ax), p(gl), p(gr), nt or native.threads())
    t = lambda a: torch.from_numpy(a).to(q.device)  # noqa: E731
    return t(c), t(ax), t(gl), t(gr)
