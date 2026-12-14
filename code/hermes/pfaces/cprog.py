"""Interpret a pFaces ``post`` / ``growth`` function body (preamble ``initcode_*``, the ``xx[i] = …;`` / ``rr[i] = …;``
lines, closing ``finishcode_*``) as pFaces's kernel assembles it (``gb_fp_utils.cl``), into one expression tree per
output component that ``hermes.pfaces.expr`` turns into torch and Warp code with C's float/double promotion.

Supported C subset (what pFaces's examples use): ``#define NAME text`` (textual), declarations
``[private|const] (float|double|concrete_t|int) a[, b[N][M]] [= e];``, assignments ``v = e;`` / ``a[i][j] = e;`` (and
``+= -= *= /=``), ``if (c) {…} else {…}`` (both branches interpreted, merged with a select), ``for (int i = A; i < B;
i++) {…}`` with constant bounds (unrolled), ``c ? a : b``, comparisons, ``&& || !``, casts ``(float) (double) (int)``,
calls ``sin cos tan asin acos atan sinh cosh tanh exp log sqrt fabs pow fmin fmax round``. Before parsing, the ``xx``
/ ``rr`` expressions get pFaces's own rewrite (plain string replacement of ``x{j+1}`` → ``x[j]``, ``u{j+1}`` →
``u[j]``, or ``r{j+1}`` → ``r[j]`` and ``u{j+1}`` → ``u[j]``, highest index first, ``j`` up to the state dimension);
preambles are not rewritten.
"""

from __future__ import annotations

import copy
import re

from .expr import F32, F64, I32, Node, _bin

BOOL = "bool"
_TYPES = {"float": F32, "concrete_t": F32, "double": F64, "int": I32}
_FUNCS = {"sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "fabs", "pow",
          "fmin", "fmax", "round"}  # fmt: skip
_TOK = re.compile(
    r"\s*(?:(\d+\.\d*(?:[eE][-+]?\d+)?f?|\.\d+(?:[eE][-+]?\d+)?f?|\d+[eE][-+]?\d+f?|\d+f?)"
    r"|([A-Za-z_]\w*)|(==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|[-+*/%<>=!?:;,(){}\[\]]))"
)


def pfaces_rewrite(expr: str, D: int, var: str) -> str:
    """pFaces's ``gbfpConfigReader`` rewrite of one ``xx`` / ``rr`` expression (``var`` = ``"x"`` or ``"r"``)."""
    for j in range(D - 1, -1, -1):  # the state (radius) name, then the input name, per index (pFaces's order)
        expr = expr.replace(f"{var}{j + 1}", f"{var}[{j}]")
        expr = expr.replace(f"u{j + 1}", f"u[{j}]")
    return expr


def _macros(lines: list[str]) -> tuple[dict, list[str]]:
    macros, rest = {}, []
    for ln in lines:
        m = re.match(r"\s*#\s*define\s+([A-Za-z_]\w*)\s+(.*)$", ln)
        if m:
            macros[m.group(1)] = m.group(2).strip()
        else:
            rest.append(ln)
    return macros, rest


def _expand(text: str, macros: dict) -> str:
    for _ in range(8):  # nested macros
        new = text
        for k, v in macros.items():
            new = re.sub(rf"\b{re.escape(k)}\b", f"({v})", new)
        if new == text:
            break
        text = new
    return text


def _const(n: Node):
    return n.val if n.kind == "num" else None


class _Interp:
    def __init__(self, text: str, D: int, M: int, out_name: str, in_name: str):
        self.toks = [t for t in _TOK.findall(text)]
        self.toks = [(a, b, c) for a, b, c in self.toks if a or b or c]
        self.pos = 0
        self.D, self.M = D, M
        self.out, self.inp = out_name, in_name
        self.env: dict = {out_name: {"typ": F32, "arr": {}}}

    # -------------------------------------------------------------------------------------------- tokens
    def peek(self, k: int = 0):
        i = self.pos + k
        return self.toks[i] if i < len(self.toks) else (None, None, None)

    def take(self):
        t = self.peek()
        self.pos += 1
        return t

    def expect(self, s: str):
        t = self.take()
        if (t[2] or t[1]) != s:
            raise ValueError(f"expected {s!r}, got {t} at token {self.pos}")

    def at(self, s: str) -> bool:
        t = self.peek()
        return (t[2] or t[1]) == s

    # -------------------------------------------------------------------------------------------- statements
    def run(self) -> None:
        while self.pos < len(self.toks):
            self.stmt()

    def stmt(self) -> None:
        num, ident, op = self.peek()
        if op == ";":
            self.take()
            return
        if op == "{":
            self.take()
            while not self.at("}"):
                self.stmt()
            self.take()
            return
        if ident == "if":
            return self.if_stmt()
        if ident == "for":
            return self.for_stmt()
        if ident in ("private", "const") or ident in _TYPES:
            return self.decl()
        return self.assign()

    def decl(self) -> None:
        while self.peek()[1] in ("private", "const"):
            self.take()
        typ = _TYPES[self.take()[1]]
        while True:
            name = self.take()[1]
            dims = []
            while self.at("["):
                self.take()
                dims.append(int(self.take()[0]))
                self.expect("]")
            if dims:
                self.env[name] = {"typ": typ, "arr": {}}
            else:
                self.env[name] = {"typ": typ, "val": None}
            if self.at("="):
                self.take()
                self.env[name]["val"] = _cast(self.expr(), typ)
            if self.at(","):
                self.take()
                continue
            self.expect(";")
            return

    def lvalue(self):
        name = self.take()[1]
        idx = []
        while self.at("["):
            self.take()
            k = _const(self.expr())
            if k is None:
                raise ValueError(f"non-constant index of {name}")
            idx.append(int(k))
            self.expect("]")
        return name, tuple(idx)

    def assign(self) -> None:
        name, idx = self.lvalue()
        op = self.take()[2]
        if op == "++" or op == "--":
            rhs = _bin("+" if op == "++" else "-", self.read(name, idx), Node("num", I32, 1))
        else:
            rhs = self.expr()
            if op != "=":
                rhs = _bin(op[0], self.read(name, idx), rhs)
        self.expect(";")
        self.write(name, idx, rhs)

    def write(self, name: str, idx: tuple, val: Node) -> None:
        if name not in self.env:
            raise ValueError(f"assignment to undeclared {name}")
        v = self.env[name]
        if idx:
            v["arr"][idx] = _cast(val, v["typ"])
        else:
            v["val"] = _cast(val, v["typ"])

    def read(self, name: str, idx: tuple) -> Node:
        v = self.env[name]
        out = v["arr"].get(idx) if idx else v["val"]
        if out is None:
            raise ValueError(f"read of unset {name}{list(idx)}")
        return out

    def skip_stmt(self) -> int:
        """Token position after the next statement (for interpreting a branch twice)."""
        save = self.pos
        depth = 0
        while True:
            t = self.take()
            s = t[2] or t[1]
            if s == "{":
                depth += 1
            elif s == "}":
                depth -= 1
                if depth == 0:
                    break
            elif s == ";" and depth == 0:
                break
        end = self.pos
        self.pos = save
        return end

    def if_stmt(self) -> None:
        self.take()
        self.expect("(")
        cond = self.expr()
        self.expect(")")
        then_start = self.pos
        then_end = self.skip_stmt()
        has_else = then_end < len(self.toks) and (self.toks[then_end][1] == "else")
        c = _const(cond)
        base = copy.deepcopy(self.env)
        self.pos = then_start
        self.stmt()
        env_then = self.env
        if has_else:
            self.pos = then_end + 1
            self.env = copy.deepcopy(base)
            self.stmt()
            env_else = self.env
        else:
            self.pos = then_end
            env_else = base
        end = self.pos
        if c is not None:
            self.env = env_then if c else env_else
        else:
            self.env = _merge(cond, env_then, env_else)
        self.pos = end

    def for_stmt(self) -> None:
        self.take()
        self.expect("(")
        if self.peek()[1] in _TYPES:
            self.take()
        var = self.take()[1]
        self.expect("=")
        a = int(_const(self.expr()))
        self.expect(";")
        assert self.take()[1] == var
        cmp = self.take()[2]
        b = int(_const(self.expr()))
        self.expect(";")
        assert self.take()[1] == var
        self.expect("++")
        self.expect(")")
        body = self.pos
        end = self.skip_stmt()
        stop = b if cmp == "<" else b + 1
        saved = self.env.get(var)
        for i in range(a, stop):
            self.env[var] = {"typ": I32, "val": Node("num", I32, i)}
            self.pos = body
            self.stmt()
        self.pos = end
        if saved is None:
            self.env.pop(var, None)
        else:
            self.env[var] = saved

    # -------------------------------------------------------------------------------------------- expressions
    def expr(self) -> Node:
        c = self.logic_or()
        if self.at("?"):
            self.take()
            a = self.expr()
            self.expect(":")
            b = self.expr()
            k = _const(c)
            if k is not None:
                return a if k else b
            return _select(c, a, b)
        return c

    def logic_or(self) -> Node:
        n = self.logic_and()
        while self.at("||"):
            self.take()
            n = Node("logic", BOOL, "or", (n, self.logic_and()))
        return n

    def logic_and(self) -> Node:
        n = self.equality()
        while self.at("&&"):
            self.take()
            n = Node("logic", BOOL, "and", (n, self.equality()))
        return n

    def equality(self) -> Node:
        n = self.relational()
        while self.peek()[2] in ("==", "!="):
            op = self.take()[2]
            n = _cmp(op, n, self.relational())
        return n

    def relational(self) -> Node:
        n = self.additive()
        while self.peek()[2] in ("<", ">", "<=", ">="):
            op = self.take()[2]
            n = _cmp(op, n, self.additive())
        return n

    def additive(self) -> Node:
        n = self.term()
        while self.peek()[2] in ("+", "-"):
            op = self.take()[2]
            n = _fold(_bin(op, n, self.term()))
        return n

    def term(self) -> Node:
        n = self.unary()
        while self.peek()[2] in ("*", "/"):
            op = self.take()[2]
            n = _fold(_bin(op, n, self.unary()))
        return n

    def unary(self) -> Node:
        op = self.peek()[2]
        if op == "-":
            self.take()
            a = self.unary()
            return _fold(Node("un", a.typ, "-", (a,)))
        if op == "+":
            self.take()
            return self.unary()
        if op == "!":
            self.take()
            return Node("not", BOOL, None, (self.unary(),))
        if op == "(" and self.peek(1)[1] in _TYPES and self.peek(2)[2] == ")":
            self.take()
            typ = _TYPES[self.take()[1]]
            self.take()
            return _cast(self.unary(), typ)
        return self.primary()

    def primary(self) -> Node:
        num, ident, op = self.take()
        if num:
            if num.endswith("f"):
                return Node("num", F32, float(num[:-1]))
            if re.fullmatch(r"\d+", num):
                return Node("num", I32, int(num))
            return Node("num", F64, float(num))
        if op == "(":
            n = self.expr()
            self.expect(")")
            return n
        if ident in _FUNCS:
            self.expect("(")
            args = [self.expr()]
            while self.at(","):
                self.take()
                args.append(self.expr())
            self.expect(")")
            typ = max((a.typ for a in args), key=lambda t: {I32: 0, F32: 1, F64: 2}.get(t, 0))
            if typ in (I32, BOOL):
                typ = F64
            return Node("call", typ, ident, tuple(_cast(a, typ) for a in args))
        if ident in (self.inp, "u") and self.at("["):
            self.take()
            k = int(_const(self.expr()))
            self.expect("]")
            lim = self.M if ident == "u" else self.D
            if not 0 <= k < lim:
                raise ValueError(f"{ident}[{k}] out of range")
            return Node("var", F32, ("u" if ident == "u" else "x", k))
        if ident in self.env:
            idx = []
            while self.at("["):
                self.take()
                idx.append(int(_const(self.expr())))
                self.expect("]")
            return self.read(ident, tuple(idx))
        raise ValueError(f"unknown identifier {ident!r}")


# ------------------------------------------------------------------------------------------------ node helpers
def _cast(n: Node, typ: str) -> Node:
    if n.typ == typ:
        return n
    if n.kind == "num":
        v = n.val
        if typ == I32:
            return Node("num", I32, int(v))
        return Node("num", typ, float(v)) if typ != BOOL else Node("num", BOOL, bool(v))
    return Node("cast", typ, None, (n,))


def _cmp(op: str, a: Node, b: Node) -> Node:
    ka, kb = _const(a), _const(b)
    if ka is not None and kb is not None:
        return Node("num", I32, int(eval(f"{ka!r} {op} {kb!r}")))  # noqa: S307 - two numbers
    return Node("cmp", BOOL, op, (a, b))


def _select(c: Node, a: Node, b: Node) -> Node:
    typ = max((a.typ, b.typ), key=lambda t: {I32: 0, F32: 1, F64: 2}.get(t, 0))
    return Node("select", typ, None, (c, _cast(a, typ), _cast(b, typ)))


def _fold(n: Node) -> Node:
    if n.kind == "bin" and all(a.kind == "num" for a in n.args) and n.typ == I32:
        a, b = (x.val for x in n.args)
        v = {"+": a + b, "-": a - b, "*": a * b, "/": int(a / b) if b else 0}[n.val]
        return Node("num", I32, v)
    if n.kind == "un" and n.args[0].kind == "num":
        return Node("num", n.typ, -n.args[0].val)
    return n


def _merge(cond: Node, t: dict, e: dict) -> dict:
    out = {}
    for name in set(t) | set(e):
        if name not in t or name not in e:
            continue  # declared in one branch only: scoped to it
        vt, ve = t[name], e[name]
        if "arr" in vt:
            arr = {}
            for k in set(vt["arr"]) | set(ve["arr"]):
                a, b = vt["arr"].get(k), ve["arr"].get(k)
                arr[k] = a if b is None else b if a is None else (a if a is b else _select(cond, a, b))
            out[name] = {"typ": vt["typ"], "arr": arr}
        else:
            a, b = vt["val"], ve["val"]
            out[name] = {"typ": vt["typ"], "val": a if (a is b or b is None) else b if a is None else
                         _select(cond, a, b)}  # fmt: skip
    return out


def interpret(init: list[str], body: list[str], finish: list[str], D: int, M: int, which: str) -> list[Node]:
    """Output components of a ``post`` (``which="x"``) or ``growth`` (``which="r"``) function: ``init`` / ``finish``
    preamble lines, ``body`` the ``xx{i}`` / ``rr{i}`` expressions as written in the configuration."""
    out_name = "xx" if which == "x" else "rr"
    lines = (
        list(init) + [f"{out_name}[{i}] = {pfaces_rewrite(e, D, which)};" for i, e in enumerate(body)] + list(finish)
    )
    macros, rest = _macros(lines)
    text = _expand("\n".join(rest), macros)
    it = _Interp(text, D, M, out_name, which)
    it.run()
    arr = it.env[out_name]["arr"]
    return [arr[(i,)] for i in range(D)]
