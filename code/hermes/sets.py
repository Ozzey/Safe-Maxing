"""Safe-position sets from geometry (design doc §4.2, §5.2): the hand, the fingers, a held object and every arm link
against the scene's obstacle boxes, for the three kinds of factor.

- **free** (translation table of one orientation region): a position cell is safe iff, for every TCP position in the
  cell and every orientation in the region, the hand hull misses every obstacle, and the arm — at the configuration
  the posture-regularised IK gives at the cell's corners — misses every obstacle with a margin for the posture drift,
  stays ``limit_margin`` inside its joint limits and away from singular configurations (``sigma_min``).
- **line** (docking, pressing): the TCP moves along ``p0 + s d`` at one orientation; a bin of ``s`` is safe iff the
  same holds over the bin, with the lateral tube as margin; the part being touched is excluded from the obstacles by
  the caller.
- **path** (door arc, dial twist): the TCP pose is a function of the part coordinate; per bin, sampled poses.

Boxes are axis-aligned ``(lo, hi)`` in the robot base frame. The hand is described in the TCP frame (z along the
approach, y the fingers' closing axis). The orientation region is a box ``|θ_i| ≤ θ_r`` of rotation vectors applied in
the base frame to the nominal orientation; its hull uses the exact first-order sweep ``|Δ_i| ≤ θ_r (|r_j| + |r_k|)``
plus the second-order term ``|r| (√3 θ_r)² / 2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import native
from .robots import franka

HAND_BODY = ((-0.032, -0.104, -0.1294), (0.032, 0.100, -0.0374))
"""The hand's collision box in the TCP frame (``panda_hand`` mesh bound, shifted by ``TCP_OFFSET``)."""
FINGER_HALF_X, FINGER_THICK, FINGER_Z = 0.0105, 0.0264, (-0.0450, 0.0088)
"""Finger boxes: half-width across, thickness along the closing axis, z range in the TCP frame."""
LINK_BOXES = {
    1: ((-0.055, -0.1294, -0.192), (0.0552, 0.0552, 0.055)),
    2: ((-0.0552, -0.194, -0.0551), (0.055, 0.0552, 0.1295)),
    3: ((-0.0546, -0.0549, -0.121), (0.1376, 0.1112, 0.0552)),
    4: ((-0.1376, -0.0551, -0.0552), (0.0551, 0.124, 0.1111)),
    5: ((-0.055, -0.0551, -0.2646), (0.0551, 0.1299, 0.0522)),
    6: ((-0.048, -0.0514, -0.044), (0.1322, 0.0817, 0.0563)),
    7: ((-0.044, -0.044, 0.052), (0.0813, 0.0812, 0.1068)),
}
"""Arm link collision boxes in their own frames (``kitchen/scripts/probe_franka.py``, the Isaac asset's meshes)."""


def hand_boxes(opening: float, held_radius: float = 0.0, held_offset: float = 0.0) -> list[tuple[tuple, tuple]]:
    """TCP-frame boxes of the hand with each finger ``opening`` m from the centre (``franka.FINGER_OPEN`` open, 0
    closed, the object's half-width when holding it); with ``held_radius`` a held sphere centred ``held_offset``
    along the approach axis."""
    y0, y1 = opening, opening + FINGER_THICK
    boxes = [
        HAND_BODY,
        ((-FINGER_HALF_X, y0, FINGER_Z[0]), (FINGER_HALF_X, y1, FINGER_Z[1])),
        ((-FINGER_HALF_X, -y1, FINGER_Z[0]), (FINGER_HALF_X, -y0, FINGER_Z[1])),
    ]  # the gap between the fingers is free (a handle bar, the dial's ridge, the apple sit in it)
    if held_radius > 0:
        r = held_radius
        boxes.append(((-r, -r, held_offset - r), (r, r, held_offset + r)))
    return boxes


def _corners(lo, hi, dtype=torch.float64, device=None) -> torch.Tensor:
    lo = torch.as_tensor(lo, dtype=dtype, device=device)
    hi = torch.as_tensor(hi, dtype=dtype, device=device)
    s = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=dtype, device=device)
    return lo + s * (hi - lo)


def rotated_hull(boxes, rot: torch.Tensor, theta_r: float) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: D417
    """Base-frame bounding box ``(lo (3,), hi (3,))`` of TCP-frame ``boxes`` rotated by ``exp(θ) rot`` for every
    ``|θ_i| ≤ theta_r``, relative to the TCP."""
    pts = torch.cat([_corners(lo, hi, rot.dtype, rot.device) for lo, hi in boxes]) @ rot.T  # (P, 3)
    a = pts.abs()
    first = theta_r * torch.stack([a[:, 1] + a[:, 2], a[:, 0] + a[:, 2], a[:, 0] + a[:, 1]], -1)
    second = 0.5 * (math.sqrt(3) * theta_r) ** 2 * torch.linalg.norm(pts, dim=-1, keepdim=True)
    grow = first + second
    return (pts - grow).min(0).values, (pts + grow).max(0).values


def overlaps(lo: torch.Tensor, hi: torch.Tensor, olo: torch.Tensor, ohi: torch.Tensor, chunk: int = 65536):
    """``(M,)`` bool: box ``m`` (``(M, 3)`` each) meets any obstacle box (``(K, 3)`` each)."""
    out = []
    for i in range(0, lo.shape[0], chunk):
        a, b = lo[i : i + chunk, None], hi[i : i + chunk, None]
        out.append(((a < ohi[None]) & (b > olo[None])).all(-1).any(-1))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.bool, device=lo.device)


def obb_hits(
    c: torch.Tensor, R: torch.Tensor, h: torch.Tensor, olo: torch.Tensor, ohi: torch.Tensor, chunk: int = 16384
) -> torch.Tensor:
    """``(M,)`` bool: the oriented box ``(c (M, 3), R (M, 3, 3) columns = its axes, h (M, 3) half-extents)`` meets
    any axis-aligned obstacle ``(olo, ohi) (K, 3)`` — exact separating-axis test (3 + 3 + 9 axes), after a cheap
    bounding-box prefilter."""
    M = c.shape[0]
    out = torch.zeros(M, dtype=torch.bool, device=c.device)
    if M == 0 or olo.shape[0] == 0:
        return out
    ext = (R.abs() @ h.unsqueeze(-1)).squeeze(-1)  # the OBB's own AABB half-extents
    cand = overlaps(c - ext, c + ext, olo, ohi)
    idx = cand.nonzero().flatten()
    cb, hb = 0.5 * (olo + ohi), 0.5 * (ohi - olo)  # (K, 3)
    eye = torch.eye(3, dtype=c.dtype, device=c.device)
    for i in range(0, idx.shape[0], chunk):
        j = idx[i : i + chunk]
        Rj, hj, cj = R[j], h[j], c[j]
        a = Rj.transpose(-1, -2)  # (m, 3, 3): rows = OBB axes
        cross = torch.linalg.cross(
            eye[None, :, None, :].expand(len(j), 3, 3, 3), a[:, None, :, :].expand(len(j), 3, 3, 3), dim=-1
        )
        axes = torch.cat((eye.expand(len(j), 3, 3), a, cross.reshape(len(j), 9, 3)), 1)  # (m, 15, 3)
        rA = (hj[:, None, :] * (axes @ Rj).abs()).sum(-1)  # (m, 15)
        T = cb[None] - cj[:, None]  # (m, K, 3)
        dist = (T @ axes.transpose(-1, -2)).abs()  # (m, K, 15)
        rB = (hb[None, None] * axes.abs()[:, :, None, :]).sum(-1).transpose(1, 2)  # (m, K, 15)
        separated = (dist > rA[:, None, :] + rB + 1e-12).any(-1)  # (m, K)
        out[j] = (~separated).any(-1)
    return out


def obb_hits_matrix(c: torch.Tensor, R: torch.Tensor, h: torch.Tensor, olo: torch.Tensor, ohi: torch.Tensor,
                    chunk: int = 8192) -> torch.Tensor:  # fmt: skip
    """``(M, K)`` bool: oriented box ``m`` meets obstacle ``k`` — ``obb_hits`` per obstacle (the same separating-axis
    test and ``1e-12`` slack, so a touch counts as a hit)."""
    M, K = c.shape[0], olo.shape[0]
    out = torch.zeros(M, K, dtype=torch.bool, device=c.device)
    if M == 0 or K == 0:
        return out
    cb, hb = 0.5 * (olo + ohi), 0.5 * (ohi - olo)
    eye = torch.eye(3, dtype=c.dtype, device=c.device)
    for i in range(0, M, chunk):
        Rj, hj, cj = R[i : i + chunk], h[i : i + chunk], c[i : i + chunk]
        m = Rj.shape[0]
        a = Rj.transpose(-1, -2)
        cross = torch.linalg.cross(
            eye[None, :, None, :].expand(m, 3, 3, 3), a[:, None, :, :].expand(m, 3, 3, 3), dim=-1
        )
        axes = torch.cat((eye.expand(m, 3, 3), a, cross.reshape(m, 9, 3)), 1)  # (m, 15, 3)
        rA = (hj[:, None, :] * (axes @ Rj).abs()).sum(-1)  # (m, 15)
        T = cb[None] - cj[:, None]  # (m, K, 3)
        dist = (T @ axes.transpose(-1, -2)).abs()  # (m, K, 15)
        rB = (hb[None, None] * axes.abs()[:, :, None, :]).sum(-1).transpose(1, 2)  # (m, K, 15)
        out[i : i + chunk] = ~(dist > rA[:, None, :] + rB + 1e-12).any(-1)
    return out


def obb_hits_fast(c, R, h, olo, ohi) -> torch.Tensor:
    """``obb_hits`` with the fused Warp kernel on CUDA (``synth.obb_warp``, decisions identical), else PyTorch."""
    if c.is_cuda:
        from . import obb_warp  # noqa: PLC0415 - optional accelerator

        if obb_warp.available:
            return obb_warp.obb_hits(c, R, h, olo, ohi)
    return obb_hits(c, R, h, olo, ohi)


def box_obbs(boxes, pos: torch.Tensor, rot: torch.Tensor, inflate: torch.Tensor | float):
    """Oriented boxes of TCP-frame ``boxes`` at TCP poses ``pos (M, 3)``, ``rot (M, 3, 3)``: centres ``(M*B, 3)``,
    axes ``(M*B, 3, 3)``, half-extents ``(M*B, 3)`` grown by ``inflate`` (scalar, ``(M,)``, ``(M, B)`` or per box axis
    ``(M, B, 3)``)."""
    lo = torch.tensor([b[0] for b in boxes], dtype=pos.dtype, device=pos.device)
    hi = torch.tensor([b[1] for b in boxes], dtype=pos.dtype, device=pos.device)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)  # (B, 3)
    c = pos[:, None] + (rot[:, None] @ mid[None, :, :, None]).squeeze(-1)  # (M, B, 3)
    infl = torch.as_tensor(inflate, dtype=pos.dtype, device=pos.device)
    if infl.dim() <= 1:  # scalar or (M,)
        infl = infl.reshape(-1, 1, 1)
    elif infl.dim() == 2:  # (M, B): the same on every axis
        infl = infl[..., None]
    h = half[None].expand(pos.shape[0], -1, -1) + infl
    R = rot[:, None].expand(-1, lo.shape[0], 3, 3)
    return c.reshape(-1, 3), R.reshape(-1, 3, 3), h.reshape(-1, 3)


def rotation_growth(boxes, alpha: float | torch.Tensor, dtype=torch.float64, device=None) -> torch.Tensor:
    """``(..., B, 3)``: how far a rotation of the hand by an angle ≤ ``alpha`` (rad, about any axis through the TCP) can
    move each box's points along each of its own axes: ``α √(p_j² + p_k²) + α²/2 |p|`` at the farthest corner (the
    exact displacement ``sin α (k × p) + (1 − cos α) k × (k × p)``, component by component). Tighter than ``α |p|``
    on every axis for flat boxes such as the hand's."""
    a = torch.as_tensor(alpha, dtype=dtype, device=device)[..., None, None]
    lev, rad = [], []
    for lo, hi in boxes:
        c = _corners(lo, hi, dtype=dtype, device=device)  # (8, 3)
        lev.append(torch.stack([torch.sqrt(c[:, j] ** 2 + c[:, k] ** 2).max() for j, k in ((1, 2), (0, 2), (0, 1))]))
        rad.append(torch.linalg.norm(c, dim=-1).max())
    lev, rad = torch.stack(lev), torch.stack(rad)  # (B, 3), (B,)
    return a * lev + 0.5 * a * a * rad[:, None]


def max_radius(boxes) -> float:
    """Farthest corner of ``boxes`` from the TCP."""
    return max(box_radii(boxes))


def box_radii(boxes) -> list[float]:
    """Farthest corner of each box from the TCP (the lever of a rotation about the TCP)."""
    return [float(torch.linalg.norm(_corners(lo, hi), dim=-1).max()) for lo, hi in boxes]


@dataclass
class ArmCheck:
    """Arm validity and link boxes at given TCP poses."""

    ok: torch.Tensor
    """``(M,)`` IK converged, joints inside the margin, conditioning above the bound."""
    centre: torch.Tensor
    """``(M, 7, 3)`` link box centres (base frame)."""
    axes: torch.Tensor
    """``(M, 7, 3, 3)`` link box axes."""
    q: torch.Tensor
    """``(M, 7)``."""
    reason: dict
    gain_lin: torch.Tensor = None
    """``(M, 7)`` ‖J_c J⁺‖ of each link centre per metre of TCP displacement (first-order Lipschitz bound)."""
    gain_rot: torch.Tensor = None
    """``(M, 7)`` the same per radian of hand rotation about the TCP."""

    def inflation(self, margin: float, r_lin: float, r_rot: float) -> torch.Tensor:
        """``(M, 7)`` growth of each link box covering TCP displacements up to ``r_lin`` and rotations up to
        ``r_rot`` from the IK pose, plus ``margin``."""
        return margin + self.gain_lin * r_lin + self.gain_rot * r_rot

    @staticmethod
    def half(dtype, device) -> torch.Tensor:
        return torch.tensor([[(h - l) / 2 for l, h in zip(*LINK_BOXES[k])] for k in range(1, 8)], dtype=dtype,
                            device=device)  # fmt: skip

    def hits(self, olo, ohi, inflate) -> torch.Tensor:
        """``(M, 7)`` bool: link ``k`` (half-extents grown by ``inflate``: scalar, ``(7,)`` or ``(M, 7)``) meets an
        obstacle."""
        M = self.q.shape[0]
        infl = torch.as_tensor(inflate, dtype=self.q.dtype, device=self.q.device)
        infl = infl.expand(M, 7) if infl.dim() <= 1 else infl
        h = self.half(self.q.dtype, self.q.device)[None] + infl[..., None]
        hit = obb_hits(self.centre.reshape(-1, 3), self.axes.reshape(-1, 3, 3), h.reshape(-1, 3), olo, ohi)
        return hit.reshape(M, 7)


def link_obbs(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Link box centres ``(M, 7, 3)`` and axes ``(M, 7, 3, 3)`` at joints ``q (M, 7)`` (base frame)."""
    frames, _, _ = franka.forward(q)
    centres, axes = [], []
    for k in range(1, 8):
        lo, hi = (torch.tensor(v, dtype=q.dtype, device=q.device) for v in LINK_BOXES[k])
        f = frames[k - 1]
        centres.append(f[:, :3, 3] + (f[:, :3, :3] @ (0.5 * (lo + hi))[:, None]).squeeze(-1))
        axes.append(f[:, :3, :3])
    return torch.stack(centres, 1), torch.stack(axes, 1)


def links_hit(q: torch.Tensor, olo: torch.Tensor, ohi: torch.Tensor, inflate: float) -> torch.Tensor:
    """``(M,)`` bool: some link box of ``q (M, 7)``, grown by ``inflate``, meets an obstacle."""
    c, R = link_obbs(q)
    h = ArmCheck.half(q.dtype, q.device)[None].expand(q.shape[0], 7, 3) + inflate
    return obb_hits(c.reshape(-1, 3), R.reshape(-1, 3, 3), h.reshape(-1, 3), olo, ohi).reshape(-1, 7).any(-1)


def arm_at(
    pos: torch.Tensor,
    rot: torch.Tensor,
    seed: torch.Tensor,
    posture: torch.Tensor,
    limit_margin: float,
    sigma_min: float,
    chunk: int = 32768,
    iterations: int = 120,
    reseed: bool = True,
) -> ArmCheck:
    """IK (posture-regularised) at TCP poses ``pos (M, 3)``, ``rot (M, 3, 3)`` (base frame), seeded from ``seed``
    (``(7,)`` or ``(M, 7)``; with good per-pose seeds a few ``iterations`` suffice); a second pass
    re-seeds failures from the nearest success. Link boxes are the ``LINK_BOXES`` at the solution."""
    dev, dt = pos.device, pos.dtype
    lim = torch.tensor(franka.JOINT_LIMITS, dtype=dt, device=dev)
    seeds = seed.expand(pos.shape[0], 7).clone() if seed.dim() == 1 else seed.clone()

    def solve(sd, iterations=iterations):
        res = {k: [] for k in ("q", "pos_err", "rot_err", "at_limit", "sigma_min")}
        for i in range(0, pos.shape[0], chunk):
            target = franka.pose_matrix(pos[i : i + chunk], rot[i : i + chunk])
            r = franka.ik(target, sd[i : i + chunk], posture=posture, iterations=iterations)
            for k in res:
                res[k].append(r[k])
        return {k: torch.cat(v) for k, v in res.items()}

    def valid(r):
        inside = ((r["q"] - lim[:, 0]) > limit_margin) & ((lim[:, 1] - r["q"]) > limit_margin)
        return (r["pos_err"] < 2e-3) & (r["rot_err"] < 1e-2), inside.all(-1), r["sigma_min"] >= sigma_min

    r = solve(seeds)
    conv, inside, cond = valid(r)
    ok = conv & inside & cond
    if reseed and ok.any() and (~ok).any():
        good = ok.nonzero().flatten()
        bad = (~ok).nonzero().flatten()
        near = torch.cat([torch.cdist(pos[bad[i : i + 4096]], pos[good]).argmin(1) for i in range(0, len(bad), 4096)])
        sd2 = seeds.clone()
        sd2[bad] = r["q"][good[near]]
        r2 = solve(sd2, iterations=300)
        c2, i2, s2 = valid(r2)
        take = (c2 & i2 & s2) & ~ok
        for k in r:
            r[k] = torch.where(take.reshape(-1, *([1] * (r[k].dim() - 1))), r2[k], r[k])
        conv, inside, cond = conv | (take & c2), inside | (take & i2), cond | (take & s2)
        ok = ok | take
    reason = {
        "ik": int((~conv).sum()),
        "joint_limit": int((conv & ~inside).sum()),
        "singular": int((conv & ~cond).sum()),
    }
    if dt == torch.float64 and native.enabled():
        from .robots import franka_native as fastkin  # noqa: PLC0415

        centre, axes, gl, gr = fastkin.arm_boxes(r["q"])
        return ArmCheck(ok, centre, axes, r["q"], reason, gl, gr)
    frames, _, tcp = franka.forward(r["q"])
    jac = franka.jacobian(frames, tcp)
    jpinv = torch.linalg.pinv(jac)  # (M, 7, 6)
    centres, axes, g_lin, g_rot = [], [], [], []
    for k in range(1, 8):
        lo, hi = (torch.tensor(v, dtype=dt, device=dev) for v in LINK_BOXES[k])
        f = frames[k - 1]
        ck = f[:, :3, 3] + (f[:, :3, :3] @ (0.5 * (lo + hi))[:, None]).squeeze(-1)
        cols = [torch.linalg.cross(frames[j][:, :3, 2], ck - frames[j][:, :3, 3], dim=-1) if j < k
                else torch.zeros_like(ck) for j in range(7)]  # fmt: skip
        Mk = torch.stack(cols, -1) @ jpinv  # (M, 3, 6): link-centre motion per TCP twist
        g_lin.append(torch.linalg.matrix_norm(Mk[:, :, :3], ord=2))
        g_rot.append(torch.linalg.matrix_norm(Mk[:, :, 3:], ord=2))
        centres.append(ck)
        axes.append(f[:, :3, :3])
    return ArmCheck(ok, torch.stack(centres, 1), torch.stack(axes, 1), r["q"], reason, torch.stack(g_lin, 1),
                    torch.stack(g_rot, 1))  # fmt: skip


@dataclass
class FreeSet:
    S: torch.Tensor
    """``(n1, n2, n3)`` bool safe positions."""
    reason: dict
    """Cell counts per first reason: corridor, hand, arm, ik, joint_limit, singular."""
    q_vertex: torch.Tensor
    """``(n1+1, n2+1, n3+1, 7)`` IK configuration at the grid vertices (the pinned posture)."""
    q_grid: torch.Tensor | None = None
    """``(n1+1, n2+1, n3+1, 7)``: the continuation sweep's IK before refinement — pass it back as ``q_grid`` to
    re-check the tile against other obstacles without solving the IK again."""
    arm_cache: dict | None = None
    """The vertices' kinematic verdict (``ok``), link boxes (``centre``, ``axes``) and their growth (``infl``): pass it
    back as ``arm_cache`` to re-check the tile against other obstacles with the box test alone."""


BRANCH_JUMP = 0.25
"""rad: the largest joint change between IK solutions of neighbouring vertices (1 cm apart, measured ≤ 0.003 rad
between independent solves and a continuation sweep, 2026-10-23); larger means a branch switch between them."""


def hand_cells(lo, n, eta: float, rot: torch.Tensor, theta_r: float, hand: list, hand_margin: float,
               alpha: float | None = None):  # fmt: skip
    """The hand's oriented boxes at every cell of a tile (``free_set``'s hand test): centred at the cell centres,
    grown by the cell's half-size projected on each box axis, by the rotation growth of the orientation box and the
    margin. Returns centres ``(C·B, 3)``, axes ``(C·B, 3, 3)``, half-extents ``(C·B, 3)`` (``C`` cells, ``B`` boxes).
    ``alpha``: the largest rotation from ``rot`` to cover (default ``√3 θ_r``, the whole orientation box)."""
    dev, dt = rot.device, rot.dtype
    axes = [torch.arange(n[i], dtype=dt, device=dev) * eta + lo[i] + eta / 2 for i in range(3)]
    centres = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    cell_grow = (eta / 2) * rot.abs().sum(0)  # (3,) per box axis
    a = math.sqrt(3) * theta_r if alpha is None else alpha
    grow = rotation_growth(hand, a, dt, dev) + hand_margin  # (B, 3): any orientation within ``a`` of ``rot``
    c, R, h = box_obbs(hand, centres, rot.expand(centres.shape[0], 3, 3), grow.expand(centres.shape[0], -1, -1))
    return c, R, h + cell_grow


def _free_arm(verts, V, rot, seed, posture, olo, ohi, eta, theta_r, arm_margin, limit_margin, sigma_min, continuation,
              start_vertex, q_grid):  # fmt: skip
    """The arm half of ``free_set``: IK at the vertices (one branch), their verdict, link boxes, growth and hits."""
    dev = rot.device
    if (
        continuation
    ):  # the IK integrated vertex to vertex from ``seed`` (at the first vertex): one branch by construction
        if q_grid is None:
            q_grid = franka.ik_grid(verts.reshape(*V, 3), rot, seed, posture, start=start_vertex)
        q_grid = q_grid.to(dev)
        arm = arm_at(verts, rot.expand(verts.shape[0], 3, 3), q_grid.reshape(-1, 7), posture, limit_margin, sigma_min,
                     iterations=4, reseed=False)  # fmt: skip
    else:
        arm = arm_at(verts, rot.expand(verts.shape[0], 3, 3), seed, posture, limit_margin, sigma_min)
    # one IK branch across the lattice: neighbouring vertices whose solutions jump (a branch switch between them)
    # are not ok — the Lipschitz growth between vertices assumes the configuration moves continuously
    qv = arm.q.reshape(*V, 7)
    jump = torch.zeros(V, dtype=torch.bool, device=dev)
    for d in range(3):
        a, b = qv.narrow(d, 0, V[d] - 1), qv.narrow(d, 1, V[d] - 1)
        j = (a - b).abs().amax(-1) > BRANCH_JUMP
        jump.narrow(d, 0, V[d] - 1).logical_or_(j)
        jump.narrow(d, 1, V[d] - 1).logical_or_(j)
    arm.ok = arm.ok & ~jump.reshape(-1)
    # a vertex's links cover the TCP anywhere within one cell diagonal of it and any orientation of the region
    infl = arm.inflation(arm_margin, math.sqrt(3) * eta, math.sqrt(3) * theta_r)
    vhit = arm.hits(olo, ohi, infl).any(-1).reshape(V)
    return arm.ok.reshape(V), vhit, infl, arm, q_grid


def free_set(
    lo: tuple[float, float, float],
    n: tuple[int, int, int],
    eta: float,
    rot: torch.Tensor,
    theta_r: float,
    hand: list,
    obstacles: tuple[torch.Tensor, torch.Tensor],
    seed: torch.Tensor,
    posture: torch.Tensor,
    corridor: torch.Tensor | None = None,
    hand_margin: float = 0.01,
    arm_margin: float = 0.02,
    limit_margin: float = 0.4,
    sigma_min: float = 0.15,
    continuation: bool = False,
    start_vertex: tuple[int, int, int] = (0, 0, 0),
    q_grid: torch.Tensor | None = None,
    arm_cache: dict | None = None,
) -> FreeSet:
    """Safe positions of a translation table (see the module docstring). ``corridor``: ``(n1, n2, n3)`` bool cells
    to build (the rest is unexplored = unsafe).

    Hand: at every cell the hand's boxes at the nominal orientation, centred at the cell centre, grown by the cell's
    half-size projected on each box axis, by ``√3 θ_r r_max`` (any orientation of the region) and the margin — an
    exact oriented-box test. Arm: the link boxes at the IK of every grid vertex, grown by the margin, by the largest
    displacement of the link between a vertex and its neighbours (the cell interior) and by ``θ_r`` times the lever
    from the TCP (the region's orientations); a cell is unsafe if any of its vertices' links is. ``q_grid``: a previous
    call's ``FreeSet.q_grid`` (same tile, rotation, seed and posture): the sweep is skipped, only the obstacles
    differ. ``arm_cache``: a previous call's ``FreeSet.arm_cache`` (the same, plus the margins): no kinematics at
    all."""
    dev, dt = rot.device, rot.dtype
    olo, ohi = obstacles
    axes = [torch.arange(n[i] + 1, dtype=dt, device=dev) * eta + lo[i] for i in range(3)]
    verts = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    V = (n[0] + 1, n[1] + 1, n[2] + 1)
    c, R, h = hand_cells(lo, n, eta, rot, theta_r, hand, hand_margin)
    hand_hit = obb_hits(c, R, h, olo, ohi).reshape(n[0] * n[1] * n[2], -1).any(-1).reshape(n)
    # arm
    if arm_cache is not None:  # the kinematics are the scene's invariant: only the box test is redone
        ac = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in arm_cache.items()}
        h_l = ArmCheck.half(dt, dev)[None] + ac["infl"][..., None]
        vhit = obb_hits(ac["centre"].reshape(-1, 3), ac["axes"].reshape(-1, 3, 3), h_l.reshape(-1, 3), olo, ohi)
        vhit = vhit.reshape(-1, 7).any(-1).reshape(V)
        vok, infl, arm = ac["ok"].reshape(V), ac["infl"], None
    else:
        vok, vhit, infl, arm, q_grid = _free_arm(verts, V, rot, seed, posture, olo, ohi, eta, theta_r,
                                                 arm_margin, limit_margin, sigma_min, continuation, start_vertex,
                                                 q_grid)  # fmt: skip
    ok = torch.ones(n, dtype=torch.bool, device=dev)
    arm_hit = torch.zeros(n, dtype=torch.bool, device=dev)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                sl = (slice(dx, dx + n[0]), slice(dy, dy + n[1]), slice(dz, dz + n[2]))
                ok &= vok[sl]
                arm_hit |= vhit[sl]
    S = ok & ~hand_hit & ~arm_hit
    reason = {}
    if corridor is not None:
        reason["corridor"] = int((~corridor).sum())
        S &= corridor
    base = corridor if corridor is not None else torch.ones(n, dtype=torch.bool, device=dev)
    reason["hand"] = int((base & hand_hit).sum())
    reason["arm_kinematics"] = int((base & ~ok).sum())
    reason["arm_collision"] = int((base & ok & arm_hit).sum())
    vflat = vok.reshape(-1)
    reason["vertices"] = arm.reason if arm is not None else "cached"
    reason["arm_inflate_p50_max"] = [
        round(float(infl[vflat].median()), 4) if vflat.any() else None,
        round(float(infl[vflat].max()), 4) if vflat.any() else None,
    ]
    if arm is None:
        return FreeSet(S, reason, None, q_grid, arm_cache)
    cache = {
        "ok": arm.ok.cpu(),
        "centre": arm.centre.cpu(),
        "axes": arm.axes.cpu(),
        "infl": infl.cpu(),
        "gl": arm.gain_lin.cpu(),
        "gr": arm.gain_rot.cpu(),
        "margin": arm_margin,
        "r_lin": math.sqrt(3) * eta,
    }
    return FreeSet(S, reason, arm.q.reshape(*V, 7), q_grid.reshape(*V, 7) if continuation else None, cache)


def path_set(
    pos: torch.Tensor,
    rot: torch.Tensor,
    hand: list,
    obstacles: tuple[torch.Tensor, torch.Tensor],
    seed: torch.Tensor,
    posture: torch.Tensor,
    lateral: float | torch.Tensor,
    theta_r: float | torch.Tensor = 0.0,
    hand_margin: float = 0.005,
    arm_margin: float = 0.02,
    limit_margin: float = 0.4,
    sigma_min: float = 0.15,
    extra_per_bin: list | None = None,
    extra_hand: bool = True,
    extra_relief: float = 0.0,
    q_init: torch.Tensor | None = None,
    cache_out: dict | None = None,
) -> tuple[torch.Tensor, dict, torch.Tensor]:
    """Safe bins of a line or path factor. ``pos (B, K, 3)``, ``rot (B, K, 3, 3)``: ``K`` sampled TCP poses per bin
    (base frame, the bin's ends included). ``lateral``: the tube across the path (m; scalar or ``(B,)`` per bin);
    ``theta_r``: the rotation
    tube. ``extra_per_bin``: extra obstacles, one ``(lo, hi)`` per bin (the door the hand moves), checked against the
    hand too unless ``extra_hand`` is False (a gripped part: the caller checks the hand in the part's frame), with the
    hand's growth reduced by ``extra_relief`` (a margin that moves the part with the hand). Hand and
    links are oriented boxes at every sample, grown by the margin, the tubes and half the motion between samples.
    Returns ``(B,)`` bool, the reasons and the IK configurations ``(B, K, 7)`` (one branch along the path).
    ``q_init``: a previous call's configurations for the same poses and posture — the IK is refined from them (no
    seeding, no sweep) and only the obstacles differ. ``cache_out``: filled with the samples' link and hand boxes and
    their growth, for ``path_hits`` (a re-check against other obstacles with the box test alone)."""
    B, K = pos.shape[:2]
    dev, dt = pos.device, pos.dtype
    olo, ohi = obstacles
    flat_p, flat_R = pos.reshape(-1, 3), rot.reshape(-1, 3, 3)
    gap = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1).amax() if K > 1 else torch.tensor(0.0)
    rgap = franka.matrix_to_axis_angle(rot[:, 1:] @ rot[:, :-1].transpose(-1, -2)).norm(dim=-1).amax() if K > 1 else 0.0
    lat = torch.as_tensor(lateral, dtype=dt, device=dev).expand(B)  # per bin (a decaying entry transient)
    th_r = torch.as_tensor(theta_r, dtype=dt, device=dev).expand(B)
    rg = rotation_growth(hand, math.sqrt(3) * (th_r + 0.5 * float(rgap)), dt, dev)  # (B, nb, 3)
    grow = (lat + hand_margin + 0.5 * float(gap))[:, None, None] + rg
    c, R, h = box_obbs(hand, flat_p, flat_R, grow[:, None].expand(B, K, -1, -1).reshape(B * K, -1, 3))
    nb = len(hand)
    hand_hit = obb_hits(c, R, h, olo, ohi).reshape(B, K * nb).any(-1)
    # IK for every sample at once from the seed; then a forward sweep re-solves, by continuation from the previous bin,
    # the bins that failed or whose solution jumps from the previous bin (a branch switch)
    if q_init is not None:
        arm = arm_at(flat_p, flat_R, q_init.reshape(-1, 7).to(dev), posture, limit_margin, sigma_min, iterations=4,
                     reseed=False)  # fmt: skip
    else:
        arm = arm_at(flat_p, flat_R, seed, posture, limit_margin, sigma_min)
    q = arm.q.reshape(B, K, 7).clone()
    ok_s = arm.ok.reshape(B, K).clone()
    rows = {k: getattr(arm, k).reshape(B, K, *getattr(arm, k).shape[1:]).clone()
            for k in ("centre", "axes", "gain_lin", "gain_rot")}  # fmt: skip
    for b in range(B if q_init is None else 0):
        prev = seed if b == 0 else q[b - 1, -1]
        jump = (q[b, 1:] - q[b, :-1]).abs().amax() > BRANCH_JUMP or (
            b > 0 and float((q[b, 0] - q[b - 1, -1]).abs().max()) > BRANCH_JUMP
        )
        if bool(ok_s[b].all()) and not jump:
            continue
        a2 = arm_at(pos[b], rot[b], prev, posture, limit_margin, sigma_min)
        q[b], ok_s[b] = a2.q, a2.ok
        for k in rows:
            rows[k][b] = getattr(a2, k)
    jump_b = (q[:, 1:] - q[:, :-1]).abs().amax((-1, -2)) > BRANCH_JUMP
    jump_b[1:] |= (q[1:, 0] - q[:-1, -1]).abs().amax(-1) > BRANCH_JUMP
    ok = ok_s.all(-1) & ~jump_b
    reasons = {"ik": int((~ok_s).any(-1).sum()), "branch_jump": int(jump_b.sum())}
    flat = {k: v.reshape(B * K, *v.shape[2:]) for k, v in rows.items()}
    full = ArmCheck(ok_s.reshape(-1), flat["centre"], flat["axes"], q.reshape(-1, 7), {}, flat["gain_lin"],
                    flat["gain_rot"])  # fmt: skip
    # each sample's links cover the TCP within the lateral tube and half the gap to the next sample
    r_lin = (lat + 0.5 * float(gap)).repeat_interleave(K)[:, None]
    r_rot = (math.sqrt(3) * (th_r + 0.5 * float(rgap))).repeat_interleave(K)[:, None]
    infl = full.inflation(arm_margin, r_lin, r_rot)  # (B·K, 7)
    infl_max = float(infl.max())
    arm_hit = full.hits(olo, ohi, infl).reshape(B, K * 7).any(-1)
    if extra_per_bin is not None:
        for b in range(B):
            elo, ehi = extra_per_bin[b]
            sl = slice(b * K, (b + 1) * K)
            sub = ArmCheck(full.ok[sl], full.centre[sl], full.axes[sl], full.q[sl], {}, full.gain_lin[sl],
                           full.gain_rot[sl])  # fmt: skip
            arm_hit[b] |= sub.hits(elo, ehi, infl[sl]).any()
            if not extra_hand:
                continue
            cb, Rb, hb = box_obbs(hand, pos[b], rot[b], (grow[b] - extra_relief).expand(K, -1, -1))
            hand_hit[b] |= obb_hits(cb, Rb, hb, elo, ehi).any()
    qs = q
    if cache_out is not None:
        cache_out.update({"B": B, "centre": full.centre.cpu(), "axes": full.axes.cpu(), "infl": infl.cpu(),
                          "hand": tuple(x.cpu() for x in (c, R, h))})  # fmt: skip
    safe = ok & ~hand_hit & ~arm_hit
    reasons |= {"hand": int(hand_hit.sum()), "arm_collision": int((ok & arm_hit).sum()),
                "arm_kinematics": int((~ok).sum()), "arm_inflate_max": round(infl_max, 4)}  # fmt: skip
    return safe, reasons, qs


def path_hits(cache: dict, obstacles: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """``(B,)`` bool: a path's bins whose link or hand boxes (as ``path_set`` grew them, ``cache_out``) meet
    ``obstacles``."""
    olo, ohi = obstacles
    dev, dt, B = olo.device, olo.dtype, cache["B"]
    infl = cache["infl"].to(dev)
    h_l = ArmCheck.half(dt, dev)[None] + infl[..., None]
    arm = obb_hits_fast(cache["centre"].to(dev).reshape(-1, 3), cache["axes"].to(dev).reshape(-1, 3, 3),
                        h_l.reshape(-1, 3), olo, ohi).reshape(B, -1).any(-1)  # fmt: skip
    c, R, h = (x.to(dev) for x in cache["hand"])
    hand = obb_hits_fast(c, R, h, olo, ohi).reshape(B, -1).any(-1)
    return arm | hand


def corridor_mask(lo, n, eta: float, polyline: torch.Tensor, radius: float) -> torch.Tensor:
    """``(n1, n2, n3)`` bool: cells whose centre lies within ``radius`` of the polyline ``(P, 3)``."""
    dev, dt = polyline.device, polyline.dtype
    axes = [torch.arange(n[i], dtype=dt, device=dev) * eta + lo[i] + eta / 2 for i in range(3)]
    c = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    a, b = polyline[:-1], polyline[1:]
    best = torch.full((c.shape[0],), math.inf, dtype=dt, device=dev)
    for i in range(a.shape[0]):
        ab = b[i] - a[i]
        t = ((c - a[i]) @ ab / (ab @ ab).clamp_min(1e-12)).clamp(0, 1)
        best = torch.minimum(best, torch.linalg.norm(c - (a[i] + t[:, None] * ab), dim=-1))
    if polyline.shape[0] == 1:
        best = torch.linalg.norm(c - polyline[0], dim=-1)
    return (best <= radius).reshape(n)
