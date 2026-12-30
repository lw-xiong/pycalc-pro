"""Tolerant normalizer + safe recursive-descent parser for LLM-shaped math.

No `eval`, no `ast` execution: source text is tokenized, parsed into a tiny
tuple AST, and evaluated by ops.py walking that AST.
"""
from __future__ import annotations

import re

from pycalc_result import EvalError

MAX_LEN = 2000
MAX_DEPTH = 80
MAX_NODES = 500

_REPL = {
    "×": "*",
    "·": "*",
    "⋅": "*",
    "÷": "/",
    "−": "-",
    "–": "-",
    "—": "-",
    "‐": "-",
    "π": "pi",
    "√": "sqrt",
}


def normalize(expr: str) -> str:
    if not isinstance(expr, str):
        raise EvalError("PARSE", f"expression must be a string, got {type(expr).__name__}")
    s = expr.strip()
    if not s:
        raise EvalError("PARSE", "empty expression", "pass a math expression, e.g. '2 + 2'")
    if len(s) > MAX_LEN:
        raise EvalError("TOO_LARGE", f"expression too long ({len(s)} chars, limit {MAX_LEN})", "split it into smaller expressions")
    for k, v in _REPL.items():
        s = s.replace(k, v)
    s = s.replace("\u00a0", " ").replace("²", "**2").replace("³", "**3")
    s = s.replace("$", "")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # 1,000,000 -> 1000000
    s = re.sub(r"\bpercent\b", "%", s, flags=re.I)
    s = re.sub(r"\bof\b", "*", s, flags=re.I)
    s = s.replace("^", "**")
    return s


_NUM = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def tokenize(s: str):
    toks = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c.isdigit() or (c == "." and i + 1 < n and s[i + 1].isdigit()):
            m = _NUM.match(s, i)
            toks.append(("NUM", m.group(0), i))
            i = m.end()
            continue
        if c.isalpha() or c == "_":
            m = _NAME.match(s, i)
            toks.append(("NAME", m.group(0), i))
            i = m.end()
            continue
        if s.startswith("**", i):
            toks.append(("OP", "**", i))
            i += 2
            continue
        if c in "+-*/":
            toks.append(("OP", c, i))
            i += 1
            continue
        if c == "(":
            toks.append(("LP", c, i))
            i += 1
            continue
        if c == ")":
            toks.append(("RP", c, i))
            i += 1
            continue
        if c == ",":
            toks.append(("COMMA", c, i))
            i += 1
            continue
        if c == "%":
            toks.append(("PCT", c, i))
            i += 1
            continue
        if c == "!":
            toks.append(("BANG", c, i))
            i += 1
            continue
        raise EvalError("PARSE", f"unexpected character {c!r} at position {i}", "check for typos or unsupported symbols", (i, i + 1))
    toks.append(("EOF", "", n))
    return toks


class Parser:
    def __init__(self, s: str):
        self.s = s
        self.toks = tokenize(s)
        self.i = 0
        self.nodes = 0
        self.depth = 0

    def peek(self, k: int = 0):
        j = min(self.i + k, len(self.toks) - 1)
        return self.toks[j]

    def advance(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def err(self, tok, msg: str, hint: str = ""):
        span = (tok[2], tok[2] + max(1, len(tok[1]))) if tok[0] != "EOF" else (len(self.s), len(self.s))
        raise EvalError("PARSE", msg, hint, span)

    def node(self, n):
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise EvalError("TOO_LARGE", f"expression too complex (more than {MAX_NODES} nodes)", "split it into smaller expressions")
        return n

    def parse(self):
        if self.peek()[0] == "EOF":
            raise EvalError("PARSE", "empty expression", "pass a math expression, e.g. '2 + 2'")
        e = self.expr()
        if self.peek()[0] != "EOF":
            t = self.peek()
            self.err(t, f"unexpected token {t[1]!r}", "check for a missing operator or parenthesis")
        return e

    def expr(self):
        if self.depth > MAX_DEPTH:
            raise EvalError("TOO_LARGE", "expression nested too deeply", "remove some parentheses")
        e = self.term()
        while self.peek()[0] == "OP" and self.peek()[1] in "+-":
            op = self.advance()[1]
            r = self.term()
            e = self.node(("bin", op, e, r))
        return e

    def term(self):
        e = self.unary()
        while True:
            t = self.peek()
            if t[0] == "OP" and t[1] in "*/":
                op = self.advance()[1]
                r = self.unary()
                e = self.node(("bin", op, e, r))
                continue
            if t[0] in ("NAME", "LP"):
                r = self.unary()
                e = self.node(("bin", "*", e, r))
                continue
            if t[0] == "NUM" and self.peek(-1)[0] == "RP":
                r = self.unary()
                e = self.node(("bin", "*", e, r))
                continue
            break
        return e

    def unary(self):
        t = self.peek()
        if t[0] == "OP" and t[1] in "+-":
            self.advance()
            e = self.unary()
            return self.node(("un", t[1], e))
        return self.power()

    def power(self):
        base = self.postfix()
        if self.peek()[0] == "OP" and self.peek()[1] == "**":
            self.advance()
            exp = self.unary()
            return self.node(("bin", "**", base, exp))
        return base

    def postfix(self):
        e = self.primary()
        while self.peek()[0] in ("PCT", "BANG"):
            kind = self.advance()[0]
            e = self.node(("pct" if kind == "PCT" else "fact", e))
        return e

    def primary(self):
        t = self.peek()
        if t[0] == "NUM":
            self.advance()
            return self.node(("num", t[1]))
        if t[0] == "NAME":
            self.advance()
            if self.peek()[0] == "LP":
                self.advance()
                args = []
                if self.peek()[0] != "RP":
                    args.append(self.expr())
                    while self.peek()[0] == "COMMA":
                        self.advance()
                        args.append(self.expr())
                if self.peek()[0] != "RP":
                    self.err(self.peek(), "missing closing ')'", "close the function call")
                self.advance()
                return self.node(("call", t[1].lower(), args, t[2]))
            return self.node(("name", t[1].lower(), t[2]))
        if t[0] == "LP":
            self.advance()
            self.depth += 1
            e = self.expr()
            self.depth -= 1
            if self.peek()[0] != "RP":
                self.err(self.peek(), "missing closing ')'", "close the parenthesis")
            self.advance()
            return e
        self.err(t, f"unexpected token {t[1]!r}", "expected a number, function, or '('")


def parse(expr: str):
    return Parser(expr).parse()
