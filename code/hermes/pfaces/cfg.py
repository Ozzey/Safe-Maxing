"""Parse a pFaces configuration file (``key = "value";`` pairs inside nested ``scope { ... }`` blocks; ``#`` comments)
into a nested dict, and read the ``gb_fp`` problem out of it (grids, period, dynamics strings, sets).

Only what the gb_fp examples use is interpreted. Dynamics strings are returned verbatim (OpenCL C); an example
ports them by hand (``examples/<name>/``) or through ``hermes.pfaces.expr``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN = re.compile(
    r'\s*(?:(#[^\n]*)|([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"\s*;|([A-Za-z_][A-Za-z0-9_]*)\s*\{|(\})|(;))'
)


def parse(text: str) -> dict:
    """Nested dict of scopes and string values. Later duplicates overwrite earlier ones (as pFaces reads them)."""
    root: dict = {}
    stack = [root]
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise ValueError(f"pFaces cfg: cannot parse at offset {pos}: {text[pos : pos + 40]!r}")
        pos = m.end()
        comment, key, val, scope, close, _semi = m.groups()
        if comment is not None or _semi is not None:
            continue
        if key is not None:
            stack[-1][key] = val
        elif scope is not None:
            d = stack[-1].setdefault(scope, {})
            stack.append(d)
        elif close is not None:
            stack.pop()
    return root


def load(path: str) -> dict:
    with open(path) as f:
        return parse(f.read())


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.replace(" ", "").split(",") if x)


def _rects(scope: dict | None, prefix: str) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    """``{{a,b},{c,d},...}`` rectangles of a ``target`` / ``safe`` / ``obstacles`` scope, in index order."""
    if not scope:
        return []
    n = int(scope.get("count", "0"))
    out = []
    for i in range(1, n + 1):
        r = scope.get(f"{prefix}{i}")
        if not r or r.get("type") != "rectangle":
            raise ValueError(f"pFaces cfg: {prefix}{i} missing or not a rectangle")
        pairs = re.findall(r"\{\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\}", r["h"])
        out.append((tuple(float(a) for a, _ in pairs), tuple(float(b) for _, b in pairs)))
    return out


@dataclass
class GbfpProblem:
    """The gb_fp problem of one configuration file."""

    name: str
    tau: float
    ss_lb: tuple[float, ...]
    ss_ub: tuple[float, ...]
    ss_eta: tuple[float, ...]
    ss_err: tuple[float, ...]
    is_lb: tuple[float, ...]
    is_ub: tuple[float, ...]
    is_eta: tuple[float, ...]
    post: list[str]
    """``xx1..xxD`` expressions (OpenCL C) of the post map, or the ODE right-hand side when ``post_ode``."""
    post_ode: bool
    growth: list[str]
    """``rr1..rrD`` expressions of the growth bound (variables ``r``, ``u``), or its ODE when ``growth_ode``."""
    growth_ode: bool
    pre: dict = field(default_factory=dict)
    """Preambles ``{post_init, post_finish, growth_init, growth_finish}``: lists of C lines (``initcode_k``,
    ``finishcode_k`` in order), placeholders dropped."""
    targets: list = field(default_factory=list)
    avoids: list = field(default_factory=list)
    safes: list = field(default_factory=list)

    @property
    def D(self) -> int:
        return len(self.ss_lb)

    @property
    def M(self) -> int:
        return len(self.is_lb)


def _code(scope: dict, prefix: str) -> list[str]:
    out = []
    for k in range(1, 101):
        v = scope.get(f"{prefix}_{k}")
        if v is not None and v not in ("opencl-code", "EMPTY", "xxxx"):
            out.append(v)
    return out


def problem(cfg: dict) -> GbfpProblem:
    st, inp, post, growth = cfg["states"], cfg["inputs"], cfg["post"], cfg["growth"]
    D = int(st["dim"])
    return GbfpProblem(
        name=cfg.get("project_name", "pfaces"),
        tau=float(cfg["samplingperiod"]),
        ss_lb=_floats(st["lb"]), ss_ub=_floats(st["ub"]), ss_eta=_floats(st["eta"]),
        ss_err=_floats(st.get("err", ",".join(["0"] * D))),
        is_lb=_floats(inp["lb"]), is_ub=_floats(inp["ub"]), is_eta=_floats(inp["eta"]),
        post=[post[f"xx{i + 1}"] for i in range(D)],
        post_ode=post.get("useode", "false") == "true",
        growth=[growth[f"rr{i + 1}"] for i in range(D)],
        growth_ode=growth.get("useode", "false") == "true",
        pre={"post_init": _code(post, "initcode"), "post_finish": _code(post, "finishcode"),
             "growth_init": _code(growth, "initcode"), "growth_finish": _code(growth, "finishcode")},
        targets=_rects(cfg.get("target"), "t"),
        avoids=_rects(cfg.get("obstacles"), "ob"),
        safes=_rects(cfg.get("safe"), "s"),
    )  # fmt: skip
