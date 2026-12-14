"""Franka Panda kinematics and collision geometry without a simulator (torch only).

Ported from the previous iteration's ``kitchen_benchmark/scene/franka_kinematics.py``: modified-DH forward kinematics
of every joint frame, the TCP's geometric Jacobian and a batched damped-least-squares IK whose redundancy is resolved
toward a posture through the Jacobian's nullspace (the same posture task the operational-space controller runs, so IK
solutions and the controlled arm lie on one branch). Link frames are the URDF's (``panda_linkk`` = joint ``k``'s child
frame); the TCP is the pad centre, ``TCP_OFFSET`` along the hand's z.

``LINK_BOXES`` are the collision geometry: one box per link in its own frame, measured from the Isaac asset's collision
meshes by ``kitchen/scripts/probe_franka.py`` (robot geometry, not scene geometry).
"""

from __future__ import annotations

import math

import torch

from .. import native

JOINT_LIMITS = (
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
)
"""Joint limits [rad] (``franka.urdf``)."""
DH = (
    # (a, d, alpha): modified (Craig) parameters of joint k's frame relative to joint k-1's
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
)
FLANGE_D = 0.107
"""``panda_link8`` (flange) along link 7's z."""
HAND_YAW = -math.pi / 4
"""``panda_hand`` is the flange turned by this about z."""
TCP_OFFSET = 0.1034
"""TCP along the hand's z (pad centre)."""
FINGER_OPEN = 0.04
"""Finger joint travel when open [m] (each finger)."""


def _dh(a: float, d: float, alpha: float, theta: torch.Tensor) -> torch.Tensor:
    """``(M, 4, 4)`` modified-DH transforms for joint angles ``theta (M,)``."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = torch.cos(theta), torch.sin(theta)
    z, o = torch.zeros_like(ct), torch.ones_like(ct)
    rows = [
        torch.stack([ct, -st, z, torch.full_like(ct, a)], dim=-1),
        torch.stack([st * ca, ct * ca, torch.full_like(ct, -sa), torch.full_like(ct, -d * sa)], dim=-1),
        torch.stack([st * sa, ct * sa, torch.full_like(ct, ca), torch.full_like(ct, d * ca)], dim=-1),
        torch.stack([z, z, z, o], dim=-1),
    ]
    return torch.stack(rows, dim=-2)


def forward(q: torch.Tensor, base: torch.Tensor | None = None) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Joint frames ``[(M, 4, 4)] * 7`` (``panda_link1..7``), the hand frame and the TCP frame ``(M, 4, 4)`` for
    joints ``q (M, 7)``; ``base (4, 4)`` is the pose of ``panda_link0`` (default identity)."""
    m = q.shape[0]
    t = torch.eye(4, dtype=q.dtype, device=q.device) if base is None else base.to(q)
    t = t.expand(m, 4, 4)
    frames = []
    for k, (a, d, alpha) in enumerate(DH):
        t = t @ _dh(a, d, alpha, q[:, k])
        frames.append(t)
    hand = t.clone()
    hand[:, :3, 3] += t[:, :3, 2] * FLANGE_D
    hand = hand @ _dh(0.0, 0.0, 0.0, torch.full((m,), HAND_YAW, dtype=q.dtype, device=q.device))
    tcp = hand.clone()
    tcp[:, :3, 3] += hand[:, :3, 2] * TCP_OFFSET
    return frames, hand, tcp


def jacobian(frames: list[torch.Tensor], tcp: torch.Tensor) -> torch.Tensor:
    """Geometric Jacobian ``(M, 6, 7)`` of the TCP (linear rows first): joint ``k`` turns about its frame's z."""
    p = tcp[:, :3, 3]
    cols = [torch.cat([torch.linalg.cross(f[:, :3, 2], p - f[:, :3, 3], dim=-1), f[:, :3, 2]], dim=-1) for f in frames]
    return torch.stack(cols, dim=-1)


def rotation_error(r: torch.Tensor, r_target: torch.Tensor) -> torch.Tensor:
    """Rotation vector ``(M, 3)`` taking ``r`` to ``r_target`` (small-angle form of ``log(r_target rᵀ)``)."""
    d = r_target @ r.transpose(-1, -2)
    return 0.5 * torch.stack([d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0], d[:, 1, 0] - d[:, 0, 1]], dim=-1)


def ik(
    target: torch.Tensor,
    q0: torch.Tensor,
    base: torch.Tensor | None = None,
    posture: torch.Tensor | None = None,
    iterations: int = 120,
    damping: float = 1e-3,
    step: float = 0.7,
    limit_margin: float = 0.0,
    posture_gain: float = 0.2,
    tol: float = 1e-9,
) -> dict[str, torch.Tensor]:
    """Damped-least-squares IK for TCP poses ``target (M, 4, 4)`` from seeds ``q0 (M, 7)``, joints clipped to their
    limits shrunk by ``limit_margin``; with ``posture (7,)`` (or ``(M, 7)``) the redundancy moves toward it in the
    nullspace (projector ``I − Jᵀ (J Jᵀ)⁻¹ J``, an undamped solve: no posture leak into the TCP). Stops early once no
    joint of any
    row moves more than ``tol`` rad in an iteration (checked every 10). Returns ``q (M, 7)``, ``pos_err (M,)`` [m],
    ``rot_err (M,)`` [rad], ``at_limit (M,)`` and ``sigma_min (M,)`` (the Jacobian's smallest singular value at the
    solution). Runs natively (``synth.fastkin``) for float64 with the identity base unless ``HERMES_NATIVE=0``."""
    if base is None and q0.dtype == torch.float64 and native.enabled():
        from . import franka_native as fastkin  # noqa: PLC0415

        return fastkin.ik(target, q0, posture, iterations, damping, step, limit_margin, posture_gain, tol)
    lim = torch.tensor(JOINT_LIMITS, dtype=q0.dtype, device=q0.device)
    lo, hi = lim[:, 0] + limit_margin, lim[:, 1] - limit_margin
    q = q0.clone().clamp(lo, hi)
    eye = torch.eye(6, dtype=q0.dtype, device=q0.device)
    eye7 = torch.eye(7, dtype=q0.dtype, device=q0.device)
    for it in range(iterations):
        frames, _, tcp = forward(q, base)
        e = torch.cat([target[:, :3, 3] - tcp[:, :3, 3], rotation_error(tcp[:, :3, :3], target[:, :3, :3])], dim=-1)
        jac = jacobian(frames, tcp)
        jt = jac.transpose(-1, -2)
        JJ = jac @ jt
        dq = (jt @ torch.linalg.solve(JJ + damping * eye, e.unsqueeze(-1))).squeeze(-1)
        if posture is not None:  # exact nullspace (an undamped solve): the posture pull must not leak into the TCP
            null = eye7 - jt @ torch.linalg.solve(JJ + 1e-12 * eye, jac)
            dq = dq + (null @ (posture_gain * (posture.to(q) - q)).unsqueeze(-1)).squeeze(-1)
        q_new = (q + step * dq).clamp(lo, hi)
        if it % 10 == 9 and float((q_new - q).abs().max()) < tol:
            q = q_new
            break
        q = q_new
    frames, _, tcp = forward(q, base)
    pos_err = torch.linalg.norm(target[:, :3, 3] - tcp[:, :3, 3], dim=-1)
    rot_err = torch.linalg.norm(rotation_error(tcp[:, :3, :3], target[:, :3, :3]), dim=-1)
    at_limit = (((q - lo).abs() < 1e-6) | ((hi - q).abs() < 1e-6)).any(dim=-1)
    sigma_min = torch.linalg.svdvals(jacobian(frames, tcp))[:, -1]
    return {"q": q, "pos_err": pos_err, "rot_err": rot_err, "at_limit": at_limit, "sigma_min": sigma_min}


def ik_grid(
    pos: torch.Tensor,
    rot: torch.Tensor,
    seed: torch.Tensor,
    posture: torch.Tensor,
    start: tuple[int, int, int] = (0, 0, 0),
    steps: int = 12,
) -> torch.Tensor:
    """IK at every vertex of a regular grid of TCP positions ``pos (A, B, C, 3)`` at one orientation ``rot (3, 3)`` by
    continuation — the IK ODE ``q̇ = J⁺ ẋ + (I − J⁺J) k (q_posture − q)`` integrated vertex to vertex from ``seed``
    (a configuration near the vertex ``start``, on the wanted branch): outward from ``start`` along the last axis, then
    the second, then the first (both directions), every vertex starting from its solved neighbour (``steps``
    damped-least-squares iterations: a predictor, then correctors). Neighbouring vertices stay on one branch. Returns
    ``q (A, B, C, 7)``; the caller validates. Runs natively (one call for the whole walk) unless ``HERMES_NATIVE=0``."""
    if pos.dtype == torch.float64 and native.enabled():
        from . import franka_native as fastkin  # noqa: PLC0415

        return fastkin.ik_grid(pos, rot, seed, posture, start, steps)
    A, B, C = pos.shape[:3]
    a0, b0, c0 = start
    R = rot.expand(1, 3, 3)
    q = torch.zeros(A, B, C, 7, dtype=pos.dtype, device=pos.device)

    def solve(p, q0):  # p (M, 3), q0 (M, 7)
        t = pose_matrix(p, R.expand(p.shape[0], 3, 3))
        return ik(t, q0, posture=posture, iterations=steps, tol=0.0)["q"]

    def outward(n, k0):  # (index, its solved neighbour) pairs, from k0 outward both ways
        return [(k, k - 1) for k in range(k0 + 1, n)] + [(k, k + 1) for k in range(k0 - 1, -1, -1)]

    q[a0, b0, c0] = solve(pos[a0, b0, c0][None], seed.expand(1, 7))[0]
    for c, cp in outward(C, c0):
        q[a0, b0, c] = solve(pos[a0, b0, c][None], q[a0, b0, cp][None])[0]
    for b, bp in outward(B, b0):
        q[a0, b] = solve(pos[a0, b], q[a0, bp])
    for a, ap in outward(A, a0):
        q[a] = solve(pos[a].reshape(-1, 3), q[ap].reshape(-1, 7)).reshape(B, C, 7)
    return q


def pose_matrix(pos: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """``(M, 4, 4)`` from positions ``(M, 3)`` and rotation matrices ``(M, 3, 3)``."""
    t = torch.eye(4, dtype=pos.dtype, device=pos.device).expand(pos.shape[0], 4, 4).clone()
    t[:, :3, :3] = rot
    t[:, :3, 3] = pos
    return t


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``(..., 3, 3)`` of unit quaternions ``(..., 4)`` (w, x, y, z)."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def axis_angle_to_matrix(rv: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``(..., 3, 3)`` of rotation vectors ``(..., 3)`` (Rodrigues)."""
    th = torch.linalg.norm(rv, dim=-1, keepdim=True).unsqueeze(-1)
    k = rv / torch.linalg.norm(rv, dim=-1, keepdim=True).clamp_min(1e-12)
    kx, ky, kz = k.unbind(-1)
    z = torch.zeros_like(kx)
    kk = torch.stack([torch.stack([z, -kz, ky], -1), torch.stack([kz, z, -kx], -1), torch.stack([-ky, kx, z], -1)], -2)
    eye = torch.eye(3, dtype=rv.dtype, device=rv.device).expand(kk.shape)
    return eye + torch.sin(th) * kk + (1 - torch.cos(th)) * (kk @ kk)


def matrix_to_axis_angle(r: torch.Tensor) -> torch.Tensor:
    """Rotation vectors ``(..., 3)`` of rotation matrices ``(..., 3, 3)``, angles in ``[0, π]``. Near π the axis comes
    from the symmetric part ``(R + Rᵀ)/2 − cos θ I = (1 − cos θ) k kᵀ`` (the antisymmetric part vanishes there; the
    top-down grasp is a rotation of exactly π), its sign from the antisymmetric part where that is not zero."""
    cos = ((r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2] - 1) / 2).clamp(-1.0, 1.0)
    th = torch.acos(cos)
    v = torch.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    s = torch.sin(th).unsqueeze(-1)
    small = (th < 1e-6).unsqueeze(-1)
    out = torch.where(small, 0.5 * v, v * (th.unsqueeze(-1) / (2 * s.clamp_min(1e-12))))
    near_pi = th > math.pi - 1e-3
    # branch-free (no host synchronisation, capturable in a CUDA graph): the near-π axis is computed everywhere and
    # selected where it applies; the result equals the branching form's
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    B = 0.5 * (r + r.transpose(-1, -2)) - cos[..., None, None] * eye  # (1 − cos θ) k kᵀ
    i = torch.diagonal(B, dim1=-2, dim2=-1).argmax(-1)  # the largest component of k
    col = torch.take_along_dim(B, i[..., None, None].expand(*B.shape[:-2], 3, 1), -1).squeeze(-1)
    k = col / col.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    sign = torch.where((k * v).sum(-1, keepdim=True) < 0, -1.0, 1.0).to(r.dtype)
    return torch.where(near_pi[..., None], sign * k * th.unsqueeze(-1), out)


def tcp_state(q: torch.Tensor, qd: torch.Tensor, base: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """The TCP state from the joint encoders alone (D8: what the real robot measures): ``pos (N, 3)``,
    ``rot (N, 3, 3)``, ``v (N, 3)``, ``w (N, 3)`` in the base frame, from ``q, qd (N, 7)``."""
    frames, _, tcp = forward(q, base)
    twist = (jacobian(frames, tcp) @ qd.unsqueeze(-1)).squeeze(-1)
    return {"pos": tcp[:, :3, 3], "rot": tcp[:, :3, :3], "v": twist[:, :3], "w": twist[:, 3:]}


def matrix_to_quat(r: torch.Tensor) -> torch.Tensor:
    """Unit quaternions ``(..., 4)`` (w, x, y, z, w ≥ 0) of rotation matrices ``(..., 3, 3)``."""
    m = r
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cands = torch.stack(
        [
            torch.stack(
                [1 + t, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1
            ),
            torch.stack(
                [
                    m[..., 2, 1] - m[..., 1, 2],
                    1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                    m[..., 0, 1] + m[..., 1, 0],
                    m[..., 0, 2] + m[..., 2, 0],
                ],
                -1,
            ),
            torch.stack(
                [
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 0, 1] + m[..., 1, 0],
                    1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                    m[..., 1, 2] + m[..., 2, 1],
                ],
                -1,
            ),
            torch.stack(
                [
                    m[..., 1, 0] - m[..., 0, 1],
                    m[..., 0, 2] + m[..., 2, 0],
                    m[..., 1, 2] + m[..., 2, 1],
                    1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
                ],
                -1,
            ),
        ],
        -2,
    )  # (..., 4, 4): row k is 4 q_k q (a different well-conditioned form per largest component)
    diag = torch.stack(
        [
            1 + t,
            1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
        ],
        -1,
    )
    k = diag.argmax(-1)
    q = torch.gather(cands, -2, k[..., None, None].expand(*k.shape, 1, 4)).squeeze(-2)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    return torch.where(q[..., :1] < 0, -q, q)
