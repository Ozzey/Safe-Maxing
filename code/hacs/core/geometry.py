"""Small geometry helpers: rotation vectors and the rounded-box shape of a floating obstacle."""
import numpy as np


def rotvec(r):
    """Axis-angle vector of a rotation matrix."""
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1., 1.))
    if angle < 1e-9:
        return np.zeros(3)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return angle / (2 * np.sin(angle)) * w


def expmap(w):
    """Rotation matrix of an axis-angle vector (Rodrigues)."""
    angle = np.linalg.norm(w)
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def obstacle_shape(kind, size, axis=0):
    """(half-extents (3,), rounding radius) of a floating obstacle as a rounded axis-aligned box.
    size: sphere radius | box half-extents (3,) | capsule (radius, half-length) along world axis `axis`."""
    size, half = np.atleast_1d(np.asarray(size, float)), np.zeros(3)
    if kind == 'sphere':
        return half, float(size[0])
    if kind == 'box':
        return size.copy(), 0.
    half[int(axis)] = size[1]
    return half, float(size[0])
