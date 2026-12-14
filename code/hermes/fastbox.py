"""Compiled kernels for the obstacle tick (D13 note §4.5): box growth inside a cell grid with forbidden cells.

``grow_boxes`` grows, from each seed cell, an axis-aligned box face by face (one cell per face per pass, faces in the
order −x, +x, −y, +y, −z, +z) for as long as it holds no forbidden cell — compiled C++ (``hermes.native``), the same
rule as the Python reference ``grow_boxes_py`` (``HERMES_NATIVE=0``; decisions identical, ``hermes/tests``).
"""

from __future__ import annotations

import numpy as np

from . import native


def prefix3(U: np.ndarray) -> np.ndarray:
    """``(n0+1, n1+1, n2+1)`` int32 3-D prefix sum of the bool grid ``U`` (a box count is eight lookups)."""
    P = np.zeros((U.shape[0] + 1, U.shape[1] + 1, U.shape[2] + 1), dtype=np.int32)
    P[1:, 1:, 1:] = U.astype(np.int32).cumsum(0).cumsum(1).cumsum(2)
    return P


def _count(P, a0, a1, a2, z0, z1, z2):
    return (P[z0, z1, z2] - P[a0, z1, z2] - P[z0, a1, z2] - P[z0, z1, a2]
            + P[a0, a1, z2] + P[a0, z1, a2] + P[z0, a1, a2] - P[a0, a1, a2])  # fmt: skip


def grow_boxes_py(P: np.ndarray, size: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """``(k, 6)`` int64 ``[lo0, lo1, lo2, hi0, hi1, hi2]`` per seed (``-1`` row: the seed cell is forbidden)."""
    out = np.full((seeds.shape[0], 6), -1, dtype=np.int64)
    for s in range(seeds.shape[0]):
        lo = [min(max(int(seeds[s, i]), 0), int(size[i]) - 1) for i in range(3)]
        if _count(P, lo[0], lo[1], lo[2], lo[0] + 1, lo[1] + 1, lo[2] + 1) != 0:
            continue
        hi = [c + 1 for c in lo]
        grew = True
        while grew:
            grew = False
            for d in range(3):
                for side in range(2):
                    a, z = list(lo), list(hi)
                    if side == 0 and lo[d] > 0:
                        a[d] -= 1
                    elif side == 1 and hi[d] < size[d]:
                        z[d] += 1
                    else:
                        continue
                    if _count(P, a[0], a[1], a[2], z[0], z[1], z[2]) == 0:
                        lo, hi, grew = a, z, True
        out[s] = lo + hi
    return out


_SRC = r"""
#include <cstdint>
extern "C" {
static inline long cnt(const int* P, long s1, long s2, long a0, long a1, long a2, long z0, long z1, long z2) {
  auto at = [&](long x, long y, long z) { return (long)P[(x * s1 + y) * s2 + z]; };
  return at(z0, z1, z2) - at(a0, z1, z2) - at(z0, a1, z2) - at(z0, z1, a2) + at(a0, a1, z2) + at(a0, z1, a2)
         + at(z0, a1, a2) - at(a0, a1, a2);
}

// grow_boxes_py: from each seed, faces -x, +x, -y, +y, -z, +z one cell per pass while the box holds no forbidden cell
void grow(const int* P, const long* size, int k, const long* seeds, long* out) {
  long s1 = size[1] + 1, s2 = size[2] + 1;
  for (int s = 0; s < k; ++s) {
    long lo[3], hi[3];
    for (int i = 0; i < 3; ++i) {
      long c = seeds[s * 3 + i];
      lo[i] = c < 0 ? 0 : (c > size[i] - 1 ? size[i] - 1 : c);
      hi[i] = lo[i] + 1;
    }
    for (int i = 0; i < 6; ++i) out[s * 6 + i] = -1;
    if (cnt(P, s1, s2, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]) != 0) continue;
    bool grew = true;
    while (grew) {
      grew = false;
      for (int d = 0; d < 3; ++d)
        for (int side = 0; side < 2; ++side) {
          long a[3] = {lo[0], lo[1], lo[2]}, z[3] = {hi[0], hi[1], hi[2]};
          if (side == 0 && lo[d] > 0) a[d] -= 1;
          else if (side == 1 && hi[d] < size[d]) z[d] += 1;
          else continue;
          if (cnt(P, s1, s2, a[0], a[1], a[2], z[0], z[1], z[2]) == 0) {
            for (int i = 0; i < 3; ++i) { lo[i] = a[i]; hi[i] = z[i]; }
            grew = true;
          }
        }
    }
    for (int i = 0; i < 3; ++i) { out[s * 6 + i] = lo[i]; out[s * 6 + 3 + i] = hi[i]; }
  }
}
}
"""


def grow_boxes(P: np.ndarray, size, seeds) -> np.ndarray:
    """``grow_boxes_py``, compiled (``hermes.native``) unless ``HERMES_NATIVE=0``."""
    size = np.ascontiguousarray(size, dtype=np.int64)
    seeds = np.ascontiguousarray(np.asarray(seeds, dtype=np.int64).reshape(-1, 3))
    if not native.enabled():
        return grow_boxes_py(P, size, seeds)
    P = np.ascontiguousarray(P, dtype=np.int32)
    out = np.empty((seeds.shape[0], 6), dtype=np.int64)
    native.build("fastbox", _SRC).grow(native.ptr(P), native.ptr(size), seeds.shape[0], native.ptr(seeds),
                                       native.ptr(out))  # fmt: skip
    return out
