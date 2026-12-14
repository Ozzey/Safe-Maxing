"""Decode a pFaces gb_fp ``.raw`` dump: a text header, ``[METADATA]`` lines, then ``x-width × u-width`` records of
``xu-bag-size`` bytes, u fastest. A record is ``2 · D`` float32 (post rectangle lower / upper corner) followed by one
flag byte: ``| is_Z(k) | is_PiZ+ | is_Z(k−1) | is_PiZ− | +/− | isX_A | isX_S | isX_T |`` (bit 7 … bit 0).

After a reach run (``kernel-pack/gb_fp/gb_fp_synthesize_xu.cl``): the record ``(x, u = 0)`` carries the state's
flags, so ``x`` is winning iff ``is_PiZ+`` or ``is_PiZ−`` is set and ``isX_A`` is not; per record, ``is_Z(k)`` (0x80)
means every post of ``(x, u)`` lies in the final winning set (the maximally permissive controller) and bit 0 (0x01)
is pFaces's saved controller (inputs that took ``x`` into the set when it first entered; set on every input of a
target cell by initialisation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_END = b"[/METADATA]"


@dataclass
class RawDump:
    meta: dict
    D: int
    M: int
    steps: tuple[int, ...]
    """Cells per state dimension (``ss-steps``), dimension 0 fastest in the flat index."""
    x_width: int
    u_width: int
    lo: np.ndarray
    """``(X, U, D)`` float32 lower corners of the post rectangles."""
    hi: np.ndarray
    flags: np.ndarray
    """``(X, U)`` uint8."""

    @property
    def avoid(self) -> np.ndarray:
        return (self.flags[:, 0] & 0x04) != 0

    @property
    def winning(self) -> np.ndarray:
        """``(X,)`` bool: the state is in the final fixpoint set (reach: winning domain; safe: invariant set)."""
        f = self.flags[:, 0]
        return ((f & 0x50) != 0) & ((f & 0x04) == 0)

    @property
    def all_posts_in(self) -> np.ndarray:
        """``(X, U)`` bool: every post cell of ``(x, u)`` lies in the final set (0x80)."""
        return (self.flags & 0x80) != 0

    @property
    def controller(self) -> np.ndarray:
        """``(X, U)`` bool: pFaces's saved controller bit (0x01)."""
        return (self.flags & 0x01) != 0

    def grid(self, x: np.ndarray) -> np.ndarray:
        """Reshape a per-state array ``(X, ...)`` to ``steps`` (dimension 0 fastest → C order reversed)."""
        return x.reshape(tuple(reversed(self.steps)) + x.shape[1:])


def load(path: str) -> RawDump:
    with open(path, "rb") as f:
        head = f.read(1 << 16)
        end = head.find(_END)
        if end < 0:
            raise ValueError(f"{path}: no [/METADATA] in the first 64 KiB")
        text = head[: end + len(_END)].decode("latin-1")
        meta = dict(re.findall(r"^([A-Za-z0-9_-]+)=(.*)$", text, flags=re.M))
        D, M = int(meta["ss-dimension"]), int(meta["is-dimension"])
        X, U = int(meta["x-width"]), int(meta["u-width"])
        bag = int(meta["xu-bag-size"])
        if bag != 8 * D + 1:
            raise ValueError(f"{path}: bag size {bag} ≠ 8·D + 1 (memory-efficient dumps carry no rectangles)")
        size = int(meta["raw-data-size"])
        f.seek(end + len(_END))
        nl = f.read(1)
    start = end + len(_END) + (1 if nl in (b"\r", b"\n") else 0)
    if size != X * U * bag:
        raise ValueError(f"{path}: {size} data bytes, expected {X}·{U}·{bag}")
    # memory-mapped: dumps reach several GB; the flags are a strided read, the corners a lazy view
    rec = np.memmap(path, dtype=np.uint8, mode="r", offset=start, shape=(X, U, bag))
    corners = np.ndarray((X, U, 2 * D), dtype=np.float32, buffer=rec, offset=0,
                         strides=(U * bag, bag, 4))  # fmt: skip
    steps = tuple(int(s) for s in meta["ss-steps"].split(","))
    return RawDump(meta, D, M, steps, X, U, corners[:, :, :D], corners[:, :, D:], np.array(rec[:, :, 8 * D]))
