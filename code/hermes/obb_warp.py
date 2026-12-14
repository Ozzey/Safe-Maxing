"""``sets.obb_hits`` as one fused NVIDIA Warp kernel (D13 note §4.5: the external-obstacle tick).

One thread per oriented box: the same bounding-box prefilter (strict overlap with any obstacle) and the same exact
separating-axis test (the 3 obstacle axes, the 3 box axes, their 9 cross products; ``1e-12`` slack), in float64, so its
decisions equal ``sets.obb_hits`` (checked in ``hermes/tests``). Warp ships with Isaac Lab; without it ``available`` is
False and callers use the PyTorch version.
"""

from __future__ import annotations

import torch

try:
    import warp as wp

    wp.config.quiet = True
    wp.init()
    available = True
except Exception:  # noqa: BLE001 - optional accelerator
    available = False

if available:

    @wp.func
    def _sep(ax: wp.vec3d, T: wp.vec3d, R: wp.mat33d, h: wp.vec3d, hb: wp.vec3d) -> bool:
        rA = h[0] * wp.abs(wp.dot(ax, wp.vec3d(R[0, 0], R[1, 0], R[2, 0])))
        rA += h[1] * wp.abs(wp.dot(ax, wp.vec3d(R[0, 1], R[1, 1], R[2, 1])))
        rA += h[2] * wp.abs(wp.dot(ax, wp.vec3d(R[0, 2], R[1, 2], R[2, 2])))
        rB = hb[0] * wp.abs(ax[0]) + hb[1] * wp.abs(ax[1]) + hb[2] * wp.abs(ax[2])
        return wp.abs(wp.dot(T, ax)) > rA + rB + wp.float64(1e-12)

    @wp.kernel
    def _obb_hits(
        c: wp.array(dtype=wp.vec3d),
        R: wp.array(dtype=wp.mat33d),
        h: wp.array(dtype=wp.vec3d),
        olo: wp.array(dtype=wp.vec3d),
        ohi: wp.array(dtype=wp.vec3d),
        out: wp.array(dtype=wp.int8),
    ):
        m = wp.tid()
        Rm, cm, hm = R[m], c[m], h[m]
        ext = wp.vec3d(
            wp.abs(Rm[0, 0]) * hm[0] + wp.abs(Rm[0, 1]) * hm[1] + wp.abs(Rm[0, 2]) * hm[2],
            wp.abs(Rm[1, 0]) * hm[0] + wp.abs(Rm[1, 1]) * hm[1] + wp.abs(Rm[1, 2]) * hm[2],
            wp.abs(Rm[2, 0]) * hm[0] + wp.abs(Rm[2, 1]) * hm[1] + wp.abs(Rm[2, 2]) * hm[2],
        )
        lo, hi = cm - ext, cm + ext
        cand = int(0)  # noqa: UP018 - Warp: a dynamic (mutable) loop variable
        for k in range(olo.shape[0]):
            a, b = olo[k], ohi[k]
            if lo[0] < b[0] and hi[0] > a[0] and lo[1] < b[1] and hi[1] > a[1] and lo[2] < b[2] and hi[2] > a[2]:
                cand = 1
        if cand == 0:
            out[m] = wp.int8(0)
            return
        hit = int(0)  # noqa: UP018 - Warp: a dynamic (mutable) loop variable
        for k in range(olo.shape[0]):
            cb = (olo[k] + ohi[k]) * wp.float64(0.5)
            hb = (ohi[k] - olo[k]) * wp.float64(0.5)
            T = cb - cm
            sep = int(0)  # noqa: UP018 - Warp: a dynamic (mutable) loop variable
            for i in range(3):
                e = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
                e[i] = wp.float64(1.0)
                if _sep(e, T, Rm, hm, hb):
                    sep = 1
            for j in range(3):
                if _sep(wp.vec3d(Rm[0, j], Rm[1, j], Rm[2, j]), T, Rm, hm, hb):
                    sep = 1
            for i in range(3):
                e = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
                e[i] = wp.float64(1.0)
                for j in range(3):
                    if _sep(wp.cross(e, wp.vec3d(Rm[0, j], Rm[1, j], Rm[2, j])), T, Rm, hm, hb):
                        sep = 1
            if sep == 0:
                hit = 1
        out[m] = wp.int8(hit)


def obb_hits(c: torch.Tensor, R: torch.Tensor, h: torch.Tensor, olo: torch.Tensor, ohi: torch.Tensor) -> torch.Tensor:
    """``sets.obb_hits`` on CUDA tensors (float64), one kernel launch: ``(M,)`` bool."""
    M = c.shape[0]
    out = torch.zeros(M, dtype=torch.int8, device=c.device)
    if M == 0 or olo.shape[0] == 0:
        return out.bool()
    f = lambda t: t.contiguous().to(torch.float64)  # noqa: E731
    wp.launch(_obb_hits, dim=M, device=str(c.device),
              inputs=[wp.from_torch(f(c), dtype=wp.vec3d), wp.from_torch(f(R), dtype=wp.mat33d),
                      wp.from_torch(f(h), dtype=wp.vec3d), wp.from_torch(f(olo), dtype=wp.vec3d),
                      wp.from_torch(f(ohi), dtype=wp.vec3d), wp.from_torch(out)])  # fmt: skip
    return out.bool()
