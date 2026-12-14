"""Translate the dynamics expressions of a pFaces gb_fp configuration (OpenCL C over ``x1..xD``, ``u1..uM``,
``r1..rD``) into PyTorch functions (batched, for ``hermes.grid``) and Warp functions (for ``hermes.grid_warp``) that
reproduce the kernel's float32 arithmetic **including C's type promotion**: a literal without an ``f`` suffix is a
``double``, so ``tan(u2)/2.0`` is evaluated in double and rounded to float only where the code casts (``(float)``) or
assigns; an integer literal keeps the other operand's type (``2*x3`` is a float product). Supported: ``+ - * /``,
unary minus, parentheses, ``(float)`` / ``(double)`` casts, ``sin cos tan asin acos atan sinh cosh tanh exp log sqrt
fabs pow fmin fmax``. Anything else raises.

The Warp functions are written to a module file (Warp reads kernel source with ``inspect``), one per translation.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import sys
import tempfile
from dataclasses import dataclass

import numpy as np

I32, F32, F64 = "i32", "f32", "f64"
_RANK = {I32: 0, F32: 1, F64: 2}
_FUNCS = {"sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "fabs", "pow",
          "fmin", "fmax"}  # fmt: skip
_TOK = re.compile(
    r"\s*(?:(\d+\.\d*(?:[eE][-+]?\d+)?f?|\.\d+(?:[eE][-+]?\d+)?f?|\d+[eE][-+]?\d+f?|\d+f?)|([A-Za-z_]\w*)|(\S))"
)


@dataclass
class Node:
    kind: str  # num | var | un | bin | call | cast
    typ: str
    val: object = None
    args: tuple = ()


class _Parser:
    def __init__(self, text: str, D: int, M: int):
        self.toks = [(n, i, o) for n, i, o in _TOK.findall(text) if n or i or o]
        self.pos = 0
        self.D, self.M = D, M

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else (None, None, None)

    def take(self):
        t = self.peek()
        self.pos += 1
        return t

    def expect(self, ch: str):
        t = self.take()
        if t[2] != ch:
            raise ValueError(f"expected {ch!r} at token {self.pos}: {t}")

    def parse(self) -> Node:
        n = self.expr()
        if self.pos != len(self.toks):
            raise ValueError(f"trailing tokens: {self.toks[self.pos :]}")
        return n

    def expr(self) -> Node:
        n = self.term()
        while self.peek()[2] in ("+", "-"):
            op = self.take()[2]
            n = _bin(op, n, self.term())
        return n

    def term(self) -> Node:
        n = self.unary()
        while self.peek()[2] in ("*", "/"):
            op = self.take()[2]
            n = _bin(op, n, self.unary())
        return n

    def unary(self) -> Node:
        if self.peek()[2] == "-":
            self.take()
            a = self.unary()
            return Node("un", a.typ, "-", (a,))
        if self.peek()[2] == "+":
            self.take()
            return self.unary()
        return self.primary()

    def primary(self) -> Node:
        num, ident, op = self.take()
        if num:
            if num.endswith("f"):
                return Node("num", F32, float(num[:-1]))
            if re.fullmatch(r"\d+", num):
                return Node("num", I32, int(num))
            return Node("num", F64, float(num))
        if ident:
            if ident in _FUNCS:
                self.expect("(")
                args = [self.expr()]
                while self.peek()[2] == ",":
                    self.take()
                    args.append(self.expr())
                self.expect(")")
                typ = max((a.typ for a in args), key=_RANK.get)
                if typ == I32:
                    typ = F64  # C: an integer argument converts to double
                return Node("call", typ, ident, tuple(args))
            m = re.fullmatch(r"([xur])(\d+)", ident)
            if not m:
                raise ValueError(f"unknown identifier {ident!r}")
            idx = int(m.group(2)) - 1
            lim = self.M if m.group(1) == "u" else self.D
            if not 0 <= idx < lim:
                raise ValueError(f"{ident}: index out of range")
            return Node("var", F32, (m.group(1), idx))
        if op == "(":
            if self.peek()[1] in ("float", "double"):
                typ = F32 if self.take()[1] == "float" else F64
                self.expect(")")
                a = self.unary()
                return Node("cast", typ, None, (a,))
            n = self.expr()
            self.expect(")")
            return n
        raise ValueError(f"unexpected token {op!r}")


def _bin(op: str, a: Node, b: Node) -> Node:
    typ = max(a.typ, b.typ, key=_RANK.get)
    return Node("bin", typ, op, (a, b))


def parse(text: str, D: int, M: int) -> Node:
    return _Parser(text, D, M).parse()


# -------------------------------------------------------------------------------------------------------- torch
_RANKT = {I32: 0, F32: 1, F64: 2}


def _common(a: Node, b: Node) -> str:
    return max((a.typ, b.typ), key=lambda t: _RANKT.get(t, 0))


def _torch_bool(n: Node, names: dict) -> str:
    """A boolean tensor expression of a condition node."""
    if n.kind == "cmp":
        t = _common(*n.args)
        a, b = (_torch(x, t, names) for x in n.args)
        return f"({a} {n.val} {b})"
    if n.kind == "logic":
        a, b = (_torch_bool(x, names) for x in n.args)
        return f"({a} {'&' if n.val == 'and' else '|'} {b})"
    if n.kind == "not":
        return f"(~{_torch_bool(n.args[0], names)})"
    if n.kind == "num":
        return f"torch.as_tensor({bool(n.val)!r}, device=x.device)"
    return f"({_torch(n, n.typ if n.typ != 'bool' else F64, names)} != 0)"


def _torch(n: Node, want: str, names: dict) -> str:
    """Code of ``n`` as type ``want`` (tensor expressions; integer values of type ``int`` are float tensors holding
    integers, or Python ints for literals)."""
    if n.kind == "num":
        if n.typ == I32 and want == I32:
            return repr(int(n.val))
        if want == F32:  # a float32 scalar tensor: float32 arithmetic even between two literals
            return f"_F32({float(np.float32(float(n.val)))!r})"
        return repr(float(n.val))  # double literal: Python float arithmetic is IEEE double, as C's
    if n.kind == "var":
        base = f"{names[n.val[0]]}[:, {n.val[1]}]"
        return base if want == F32 else f"{base}.double()" if want == F64 else f"torch.trunc({base})"
    if n.kind == "cast":
        inner = _torch(n.args[0], n.args[0].typ, names)
        code = inner if n.args[0].typ == n.typ else _conv_torch(inner, n.args[0].typ, n.typ)
        return _conv_torch(code, n.typ, want) if want != n.typ else code
    if n.kind == "un":
        return _conv_torch(f"(-{_torch(n.args[0], n.typ, names)})", n.typ, want)
    if n.kind == "bin":
        a, b = (_torch(x, n.typ, names) for x in n.args)
        return _conv_torch(f"({a} {n.val} {b})", n.typ, want)
    if n.kind == "call":
        args = [_torch(x, n.typ, names) for x in n.args]
        if n.val == "round":  # C: halfway cases away from zero (torch.round: to even)
            a = args[0]
            tie = f"torch.abs({a} - torch.trunc({a})) == 0.5"
            code = f"torch.where({tie}, torch.trunc({a}) + torch.sign({a}), torch.round({a}))"
            return _conv_torch(code, n.typ, want)
        f = {"fabs": "torch.abs", "fmin": "torch.minimum", "fmax": "torch.maximum", "pow": "torch.pow"}.get(
            n.val, f"torch.{n.val}"
        )
        return _conv_torch(f"{f}({', '.join(args)})", n.typ, want)
    if n.kind == "select":
        dt = {F32: "torch.float32", F64: "torch.float64", I32: "torch.float64"}[n.typ]
        c = _torch_bool(n.args[0], names)
        a, b = (f"torch.as_tensor({_torch(x, n.typ, names)}, dtype={dt}, device=x.device)" for x in n.args[1:])
        return _conv_torch(f"torch.where({c}, {a}, {b})", n.typ, want)
    if n.kind in ("cmp", "logic", "not"):
        return _conv_torch(f"({_torch_bool(n, names)}).double()", F64, want)
    raise ValueError(n.kind)


def _conv_torch(code: str, have: str, want: str) -> str:
    """Convert ``code`` (a tensor, or a Python number for constant subexpressions) from type ``have`` to ``want``."""
    if have == want:
        return code
    src = {F32: "torch.float32", F64: "torch.float64", I32: "torch.float64"}.get(have, "torch.float64")
    if want == I32:
        return f"torch.trunc(torch.as_tensor({code}, dtype={src}))"
    if want == F64:
        return f"torch.as_tensor({code}, dtype={src}).double()"
    if want == F32:
        return f"torch.as_tensor({code}, dtype={src}).float()"
    return code


def _nodes(post, growth, D, M, pre: dict | None):
    from .cprog import interpret  # noqa: PLC0415

    pre = pre or {}
    xs = interpret(pre.get("post_init", ()), post, pre.get("post_finish", ()), D, M, "x")
    rs = interpret(pre.get("growth_init", ()), growth, pre.get("growth_finish", ()), D, M, "r")
    return xs, rs


def torch_functions(post: list[str], growth: list[str], D: int, M: int, pre: dict | None = None):
    """``(post(x, u), growth(r, u))`` batched float32 torch functions of the configuration's expressions (and its
    preambles ``pre = {post_init, post_finish, growth_init, growth_finish}``)."""
    import numpy as np  # noqa: F401
    import torch  # noqa: F401

    xs, rs = _nodes(post, growth, D, M, pre)

    def make(nodes: list[Node]):
        comps = [_torch(n, F32, {"x": "x", "u": "u"}) for n in nodes]
        cols = ", ".join(
            f"torch.as_tensor({c}, dtype=torch.float32, device=x.device).expand_as(x[:, 0])" for c in comps
        )
        src = f"def f(x, u):\n    return torch.stack([{cols}], 1)\n"
        ns = {"torch": torch, "np": np, "_F32": lambda v: torch.tensor(v, dtype=torch.float32)}
        exec(src, ns)
        return ns["f"]

    return make(xs), make(rs)


# --------------------------------------------------------------------------------------------------------- warp
def _warp_bool(n: Node, names: dict) -> str:
    if n.kind == "cmp":
        t = _common(*n.args)
        a, b = (_warp(x, t, names) for x in n.args)
        return f"({a} {n.val} {b})"
    if n.kind == "logic":
        a, b = (_warp_bool(x, names) for x in n.args)
        return f"({a} {n.val} {b})"
    if n.kind == "not":
        return f"(not {_warp_bool(n.args[0], names)})"
    if n.kind == "num":
        return "True" if n.val else "False"
    return f"({_warp(n, n.typ, names)} != {_warp(Node('num', n.typ, 0), n.typ, names)})"


def _warp(n: Node, want: str, names: dict) -> str:
    wt = {F32: "wp.float32", F64: "wp.float64", I32: "wp.int32"}
    if n.kind == "num":
        return f"{wt[want]}({float(n.val)!r})" if want != I32 else f"wp.int32({int(n.val)})"
    if n.kind == "var":
        base = f"{names[n.val[0]]}[{n.val[1]}]"
        return base if want == F32 else f"{wt[want]}({base})"
    if n.kind == "cast":
        inner = _warp(n.args[0], n.args[0].typ, names)
        code = inner if n.args[0].typ == n.typ else f"{wt[n.typ]}({inner})"
        return code if want == n.typ else f"{wt[want]}({code})"
    if n.kind == "un":
        code = f"(-{_warp(n.args[0], n.typ, names)})"
        return code if want == n.typ else f"{wt[want]}({code})"
    if n.kind == "bin":
        a, b = (_warp(x, n.typ, names) for x in n.args)
        code = f"({a} {n.val} {b})"
        return code if want == n.typ else f"{wt[want]}({code})"
    if n.kind == "call":
        args = [_warp(x, n.typ, names) for x in n.args]
        f = {"fabs": "wp.abs", "fmin": "wp.min", "fmax": "wp.max"}.get(n.val, f"wp.{n.val}")
        code = f"{f}({', '.join(args)})"
        return code if want == n.typ else f"{wt[want]}({code})"
    if n.kind == "select":
        c = _warp_bool(n.args[0], names)
        a, b = (_warp(x, n.typ, names) for x in n.args[1:])
        code = f"wp.where({c}, {a}, {b})"
        return code if want == n.typ else f"{wt[want]}({code})"
    if n.kind in ("cmp", "logic", "not"):
        return f"wp.where({_warp_bool(n, names)}, {wt[want]}(1.0), {wt[want]}(0.0))"
    raise ValueError(n.kind)


class _CSE:
    """Warp code with common subexpressions emitted once as locals (structural hashing of the expression DAG): the
    same operations in the same order as ``_warp``, so per-operation rounding is unchanged."""

    WT = {F32: "wp.float32", F64: "wp.float64", I32: "wp.int32"}

    def __init__(self, names: dict):
        self.names, self.lines, self.memo, self.keys = names, [], {}, {}

    def key(self, n: Node):
        k = self.keys.get(id(n))
        if k is None:
            k = (n.kind, n.typ, repr(n.val), tuple(self.key(a) for a in n.args))
            self.keys[id(n)] = k
        return k

    def conv(self, code: str, have: str, want: str) -> str:
        if have == want:
            return code
        if have == "bool":
            return f"wp.where({code}, {self.WT[want]}(1.0), {self.WT[want]}(0.0))"
        if want == "bool":
            return f"({code} != {self.WT[have]}(0.0))"
        return f"{self.WT[want]}({code})"

    def ref(self, n: Node, want: str) -> str:
        if n.kind == "num":
            if want == "bool":
                return "True" if n.val else "False"
            return f"{self.WT[want]}({float(n.val)!r})" if want != I32 else f"wp.int32({int(n.val)})"
        if n.kind == "var":
            return self.conv(f"{self.names[n.val[0]]}[{n.val[1]}]", F32, want)
        return self.conv(self.emit(n), n.typ, want)

    def emit(self, n: Node) -> str:
        k = self.key(n)
        if k in self.memo:
            return self.memo[k]
        if n.kind == "cast":
            code = self.ref(n.args[0], n.typ) if n.args[0].typ != n.typ else self.ref(n.args[0], n.typ)
        elif n.kind == "un":
            code = f"(-{self.ref(n.args[0], n.typ)})"
        elif n.kind == "bin":
            a, b = (self.ref(x, n.typ) for x in n.args)
            code = f"({a} {n.val} {b})"
        elif n.kind == "call":
            args = [self.ref(x, n.typ) for x in n.args]
            f = {"fabs": "wp.abs", "fmin": "wp.min", "fmax": "wp.max"}.get(n.val, f"wp.{n.val}")
            code = f"{f}({', '.join(args)})"
        elif n.kind == "select":
            code = (
                f"wp.where({self.ref(n.args[0], 'bool')}, {self.ref(n.args[1], n.typ)}, {self.ref(n.args[2], n.typ)})"
            )
        elif n.kind == "cmp":
            t = _common(*n.args)
            code = f"({self.ref(n.args[0], t)} {n.val} {self.ref(n.args[1], t)})"
        elif n.kind == "logic":
            code = f"({self.ref(n.args[0], 'bool')} {n.val} {self.ref(n.args[1], 'bool')})"
        elif n.kind == "not":
            code = f"(not {self.ref(n.args[0], 'bool')})"
        else:
            raise ValueError(n.kind)
        var = f"t{len(self.memo)}"
        self.lines.append(f"    {var} = {code}")
        self.memo[k] = var
        return var


def warp_functions(post: list[str], growth: list[str], D: int, M: int, pre: dict | None = None):
    """``(post, growth)`` as ``wp.func``s on ``vec(D)`` / ``vec(M)`` float32, compiled from a generated module."""
    xs, rs = _nodes(post, growth, D, M, pre)
    lines = ["import warp as wp", f"vecD = wp.types.vector(length={D}, dtype=wp.float32)",
             f"vecM = wp.types.vector(length={M}, dtype=wp.float32)", ""]  # fmt: skip
    for name, nodes, var in (("post", xs, "x"), ("growth", rs, "r")):
        if os.environ.get("HERMES_EXPR_CSE", "1") != "0":
            c = _CSE({"x": var, "u": "u"})
            comps = [c.ref(n, F32) for n in nodes]
            lines += ["@wp.func", f"def {name}({var}: vecD, u: vecM) -> vecD:", *c.lines,
                      f"    return vecD({', '.join(comps)})", ""]  # fmt: skip
        else:
            comps = [_warp(n, F32, {"x": var, "u": "u"}) for n in nodes]
            lines += [
                "@wp.func",
                f"def {name}({var}: vecD, u: vecM) -> vecD:",
                f"    return vecD({', '.join(comps)})",
                "",
            ]
    src = "\n".join(lines)
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    d = os.path.join(tempfile.gettempdir(), f"hermes_pfaces_dyn_{os.getuid()}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"dyn_{h}.py")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(src)
    modname = f"hermes_pfaces_dyn_{h}"
    if modname not in sys.modules:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
    mod = sys.modules[modname]
    return mod.post, mod.growth, src
