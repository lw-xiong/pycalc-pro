"""Evaluator and public Calc class for PyCalc Pro 3.0."""
from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import pycalc_numeric as nm
import pycalc_physics as _phys
import pycalc_units as _units
from pycalc_parse import MAX_LEN, normalize, parse
from pycalc_result import CalcError, CalcResult, EvalError

MAX_POW_BITS = 100_000
MAX_EXP = 100_000
FACT_MAX = 5000
COMB_MAX_N = 2000

_FUNCS = (
    "abs sqrt cbrt root exp ln log log10 log2 sin cos tan floor ceil round "
    "min max gcd lcm factorial fact comb perm mod sign hypot"
).split()
_CONSTS = ("pi", "e", "tau")
_UNIT_FUNCS = ["convert"]
_PHYS_NAMES = list(_phys.FUNCS)


def _err(code: str, msg: str, hint: str = "", span=None):
    raise EvalError(code, msg, hint, span)


def _is_exact(x) -> bool:
    return nm.is_exact(x)


def _num(v):
    """Convert runtime runtime value (int|Fraction|Decimal) to Fraction for exact ops."""
    return Fraction(v)


def _dec_ctx():
    ctx = localcontext()
    return ctx


def _op_dec(a, b, fn, opname: str):
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        try:
            v = fn(nm.frac_to_dec(a), nm.frac_to_dec(b))
        except ZeroDivisionError:
            _err("DIV_ZERO", f"division by zero in {opname}", "check the right-hand side")
    return nm.round_dec(v)


def _add(a, b):
    if _is_exact(a) and _is_exact(b):
        return nm.norm(_num(a) + _num(b)) if (isinstance(a, Fraction) or isinstance(b, Fraction)) else a + b
    return _op_dec(a, b, lambda x, y: x + y, "+")


def _sub(a, b):
    if _is_exact(a) and _is_exact(b):
        return nm.norm(_num(a) - _num(b)) if (isinstance(a, Fraction) or isinstance(b, Fraction)) else a - b
    return _op_dec(a, b, lambda x, y: x - y, "-")


def _mul(a, b):
    if _is_exact(a) and _is_exact(b):
        return a * b if (isinstance(a, int) and isinstance(b, int)) else nm.norm(_num(a) * _num(b))
    return _op_dec(a, b, lambda x, y: x * y, "*")


def _div(a, b):
    if _is_exact(b) and b == 0:
        _err("DIV_ZERO", "division by zero", "check the denominator")
    if _is_exact(a) and _is_exact(b):
        return nm.norm(_num(a) / _num(b))
    return _op_dec(a, b, lambda x, y: x / y, "/")


def _int_root(n: int, k: int) -> int:
    """Floor of the k-th root of a non-negative int."""
    if n < 2 or k == 1:
        return n
    if k >= n.bit_length():
        return 1
    x = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        y = ((k - 1) * x + n // pow(x, k - 1)) // k
        if y >= x:
            break
        x = y
    while pow(x + 1, k) <= n:
        x += 1
    while pow(x, k) > n:
        x -= 1
    return x


def _exact_root(f: Fraction, k: int):
    rn = _int_root(f.numerator, k)
    rd = _int_root(f.denominator, k)
    if pow(rn, k) == f.numerator and pow(rd, k) == f.denominator:
        return Fraction(rn, rd)
    return None


def _size_ok(base: Fraction, exp: Fraction) -> bool:
    bits = max(abs(base.numerator).bit_length(), base.denominator.bit_length(), 1)
    return bits * abs(exp.numerator) <= MAX_POW_BITS * exp.denominator


def _pow_approx(a, b):
    ad = nm.frac_to_dec(a)
    bd = nm.frac_to_dec(b)
    if ad < 0:
        _err("DOMAIN", "negative base raised to a non-integer power is not real", "check the sign of the base")
    if ad == 0:
        if bd < 0:
            _err("DIV_ZERO", "0 raised to a negative power", "check the exponent")
        return Decimal(0) if bd > 0 else Decimal(1)
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        try:
            v = ctx.power(ad, bd)
        except Exception:
            _err("TOO_LARGE", "result is too large to represent", "use logarithms or scientific notation")
    if not v.is_finite():
        _err("TOO_LARGE", "result is too large to represent", "use logarithms or scientific notation")
    return nm.round_dec(v)


def _pow(a, b):
    if _is_exact(a) and _is_exact(b):
        base = _num(a)
        exp = _num(b)
        if exp.denominator == 1:
            e = exp.numerator
            if abs(e) > MAX_EXP:
                _err("TOO_LARGE", f"exponent {e} exceeds the allowed limit", "keep exponents under 100000")
            if base == 0:
                if e < 0:
                    _err("DIV_ZERO", "0 raised to a negative power", "check the exponent")
                return 1 if e == 0 else 0
            if not _size_ok(base, exp):
                _err("TOO_LARGE", "exact result is too large", "use logarithms, or approximate")
            return nm.norm(base ** e)
        p, q = exp.numerator, exp.denominator
        if base == 0:
            if p < 0:
                _err("DIV_ZERO", "0 raised to a negative power", "check the exponent")
            return 0
        if base < 0:
            if q % 2 == 0:
                _err("DOMAIN", "negative number raised to a fractional power is not real", "check the base sign")
            root = _exact_root(-base, q)
            if root is None:
                _err("DOMAIN", "no exact real root for this power", "use floating/decimal evaluation")
            if not _size_ok(root, exp):
                _err("TOO_LARGE", "exact result is too large", "use logarithms, or approximate")
            mag = nm.norm(root ** p)
            return -mag if p % 2 else mag
        root = _exact_root(base, q)
        if root is not None and _size_ok(root, exp):
            return nm.norm(root ** p)
    return _pow_approx(a, b)


_BIN = {"+": _add, "-": _sub, "*": _mul, "/": _div, "**": _pow}


def _sin_exact(angle: Fraction):
    t = angle % 360
    table = {
        Fraction(0): Fraction(0), Fraction(30): Fraction(1, 2), Fraction(90): Fraction(1),
        Fraction(150): Fraction(1, 2), Fraction(180): Fraction(0), Fraction(210): Fraction(-1, 2),
        Fraction(270): Fraction(-1), Fraction(330): Fraction(-1, 2),
    }
    return table.get(t)


def _trig_ratio(name: str, deg):
    exact_angle = _is_exact(deg)
    if exact_angle:
        f = _num(deg)
        t = f % 360
        if name == "sin":
            v = _sin_exact(f)
            if v is not None:
                return nm.norm(v)
        elif name == "cos":
            v = _sin_exact(f + 90)
            if v is not None:
                return nm.norm(v)
        else:  # tan
            tan_table = {
                Fraction(0): Fraction(0), Fraction(45): Fraction(1), Fraction(135): Fraction(-1),
                Fraction(180): Fraction(0), Fraction(225): Fraction(1), Fraction(315): Fraction(-1),
            }
            if t in (90, 270):
                _err("DOMAIN", f"tan is undefined at {t} degrees", "use sin/cos or another angle")
            if t in tan_table:
                return nm.norm(tan_table[t])
            s = _sin_exact(f)
            c = _sin_exact(f + 90)
            if s is not None and c is not None and c != 0:
                return nm.norm(s / c)
        dd = nm.frac_to_dec(f)
    else:
        dd = nm.frac_to_dec(deg)
    s, c = nm.d_sin_cos_deg(dd)
    if name == "sin":
        return s
    if name == "cos":
        return c
    if c == 0:
        _err("DOMAIN", "tan is undefined at this angle", "use sin/cos or another angle")
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 10
        v = s / c
    return nm.round_dec(v)


def _int_arg(v, name: str, pos=None) -> int:
    if isinstance(v, Decimal):
        _err("DOMAIN", f"{name} expects an integer, got an inexact value", "pass an integer")
    f = _num(v) if isinstance(v, Fraction) else Fraction(v)
    if f.denominator != 1:
        _err("DOMAIN", f"{name} expects an integer, got {f}", "round the value first")
    return f.numerator


def _factorial(v) -> int:
    n = _int_arg(v, "factorial")
    if n < 0:
        _err("DOMAIN", "factorial of a negative number is undefined", "use a non-negative integer")
    if n > FACT_MAX:
        _err("TOO_LARGE", f"factorial argument {n} exceeds limit {FACT_MAX}", "use log-gamma or approximate")
    return math.factorial(n)


def _round_value(x, digits=0):
    d = _int_arg(digits, "round digits") if not isinstance(digits, int) else digits
    f = _num(x) if _is_exact(x) else None
    if f is not None:
        scale = Fraction(10) ** d
        scaled = f * scale
        sign = -1 if scaled < 0 else 1
        a = abs(scaled)
        n = a.numerator // a.denominator
        rem = a - n
        if rem >= Fraction(1, 2):
            n += 1
        return nm.norm(Fraction(sign * n, 1) / scale)
    with localcontext() as ctx:
        ctx.prec = nm.PREC
        q = Decimal(1).scaleb(-d)
        from decimal import ROUND_HALF_UP
        v = x.quantize(q, rounding=ROUND_HALF_UP)
    return nm.round_dec(v)


def _log_exact(v, base=None):
    """Return exact integer result if v is an integer power of base, else None."""
    if base is not None and not _is_exact(base):
        return None
    if not _is_exact(v):
        return None
    vf = _num(v)
    if vf <= 0:
        _err("DOMAIN", "logarithm of a non-positive number is undefined", "the argument must be > 0")
    if vf == 1:
        return 0
    b = Fraction(10) if base is None else _num(base)
    if b <= 0:
        _err("DOMAIN", "logarithm base must be positive", "use a base > 0 and != 1")
    if b == 1:
        _err("DOMAIN", "logarithm base 1 is undefined", "use a base != 1")
    for n in range(1, 65):
        cand = b ** n
        if cand == vf:
            return n
        if cand > vf and b > 1:
            break
    for n in range(1, 65):
        cand = b ** (-n)
        if cand == vf:
            return -n
        if cand < vf and b > 1:
            break
    return None


def _call(name: str, args, span=None):
    n = len(args)

    def arity(k_min: int, k_max=None):
        k_max = k_min if k_max is None else k_max
        if n < k_min or n > k_max:
            exp = str(k_min) if k_min == k_max else f"{k_min}..{k_max}"
            _err("PARSE", f"{name}() expects {exp} argument(s), got {n}", f"call {name}() with {exp} argument(s)", span)

    if name == "abs":
        arity(1)
        x = args[0]
        return nm.norm(abs(_num(x))) if _is_exact(x) else abs(x)
    if name == "sqrt":
        arity(1)
        return _root(args[0], 2)
    if name == "cbrt":
        arity(1)
        return _root(args[0], 3)
    if name == "root":
        arity(2)
        k = _int_arg(args[1], "root index")
        return _root(args[0], k)
    if name == "exp":
        arity(1)
        x = args[0]
        if _is_exact(x) and x == 0:
            return 1
        return nm.d_exp(nm.frac_to_dec(x))
    if name == "ln":
        arity(1)
        x = args[0]
        if _is_exact(x):
            f = _num(x)
            if f <= 0:
                _err("DOMAIN", "ln of a non-positive number is undefined", "the argument must be > 0")
            if f == 1:
                return 0
        elif x <= 0:
            _err("DOMAIN", "ln of a non-positive number is undefined", "the argument must be > 0")
        return nm.d_ln(nm.frac_to_dec(x))
    if name in ("log", "log10", "log2"):
        arity(1, 2) if name == "log" else arity(1)
        x = args[0]
        base = args[1] if name == "log" and n == 2 else (2 if name == "log2" else 10 if name == "log" else None)
        if not _is_exact(x) and x <= 0:
            _err("DOMAIN", "logarithm of a non-positive number is undefined", "the argument must be > 0")
        ex = _log_exact(x, base)
        if ex is not None:
            return ex
        xd = nm.frac_to_dec(x)
        if xd <= 0:
            _err("DOMAIN", "logarithm of a non-positive number is undefined", "the argument must be > 0")
        if base is None or (_is_exact(base) and base == 10):
            with localcontext() as ctx:
                ctx.prec = nm.PREC + 15
                return nm.round_dec(xd.log10())
        bd = nm.frac_to_dec(base)
        if bd <= 0 or bd == 1:
            _err("DOMAIN", "invalid logarithm base", "use a base > 0 and != 1")
        with localcontext() as ctx:
            ctx.prec = nm.PREC + 15
            return nm.round_dec(xd.ln() / bd.ln())
    if name in ("sin", "cos", "tan"):
        arity(1)
        return _trig_ratio(name, args[0])
    if name == "floor":
        arity(1)
        x = args[0]
        if _is_exact(x):
            return math.floor(_num(x))
        from decimal import ROUND_FLOOR
        return int(x.to_integral_value(rounding=ROUND_FLOOR))
    if name == "ceil":
        arity(1)
        x = args[0]
        if _is_exact(x):
            return math.ceil(_num(x))
        from decimal import ROUND_CEILING
        return int(x.to_integral_value(rounding=ROUND_CEILING))
    if name == "round":
        arity(1, 2)
        return _round_value(args[0], args[1] if n == 2 else 0)
    if name in ("min", "max"):
        arity(1, 100)
        vals = list(args)
        if all(isinstance(v, (int, Fraction, Decimal)) for v in vals):
            return min(vals) if name == "min" else max(vals)
        _err("DOMAIN", f"{name}() expects numbers", "pass numeric arguments", span)
    if name in ("gcd", "lcm"):
        arity(1, 100)
        ints = [_int_arg(v, name) for v in args]
        if name == "gcd":
            g = 0
            for v in ints:
                g = math.gcd(g, abs(v))
            return g
        res = 1
        for v in ints:
            if v == 0:
                _err("DIV_ZERO", "lcm with zero is undefined", "remove 0 from the arguments")
            res = abs(res * v) // math.gcd(res, abs(v))
            if res.bit_length() > MAX_POW_BITS:
                _err("TOO_LARGE", "lcm result too large", "use smaller inputs")
        return res
    if name in ("factorial", "fact"):
        arity(1)
        return _factorial(args[0])
    if name == "comb":
        arity(2)
        a = _int_arg(args[0], "comb")
        b = _int_arg(args[1], "comb")
        if a < 0 or b < 0 or b > a:
            _err("DOMAIN", "comb(n, k) needs 0 <= k <= n", "check the arguments")
        if a > COMB_MAX_N:
            _err("TOO_LARGE", f"comb n={a} exceeds limit {COMB_MAX_N}", "use smaller n")
        return math.comb(a, b)
    if name == "perm":
        arity(2)
        a = _int_arg(args[0], "perm")
        b = _int_arg(args[1], "perm")
        if a < 0 or b < 0 or b > a:
            _err("DOMAIN", "perm(n, k) needs 0 <= k <= n", "check the arguments")
        if a > COMB_MAX_N:
            _err("TOO_LARGE", f"perm n={a} exceeds limit {COMB_MAX_N}", "use smaller n")
        return math.perm(a, b)
    if name == "mod":
        arity(2)
        a, b = args
        if _is_exact(b) and b == 0:
            _err("DIV_ZERO", "modulo by zero", "check the divisor")
        if _is_exact(a) and _is_exact(b):
            af, bf = _num(a), _num(b)
            q = math.floor(af / bf)
            return nm.norm(af - q * bf)
        ad, bd = nm.frac_to_dec(a), nm.frac_to_dec(b)
        if bd == 0:
            _err("DIV_ZERO", "modulo by zero", "check the divisor")
        q = (ad / bd).to_integral_value(rounding="ROUND_FLOOR")
        return nm.round_dec(ad - q * bd)
    if name == "sign":
        arity(1)
        x = args[0]
        return 0 if x == 0 else (1 if x > 0 else -1)
    if name == "hypot":
        arity(2)
        a, b = args
        if all(_is_exact(v) for v in (a, b)):
            s = _num(a) ** 2 + _num(b) ** 2
            r = _exact_root(s, 2)
            if r is not None:
                return nm.norm(r)
        with localcontext() as ctx:
            ctx.prec = nm.PREC + 15
            return nm.round_dec((nm.frac_to_dec(a) ** 2 + nm.frac_to_dec(b) ** 2).sqrt())
    _err("UNKNOWN_NAME", f"unknown function '{name}'", "known functions: " + ", ".join(_FUNCS + _UNIT_FUNCS) + ", " + ", ".join(_PHYS_NAMES), span)


def _root(x, k: int):
    if k <= 0:
        _err("DOMAIN", "root index must be a positive integer", "use root(x, n) with n >= 2")
    if _is_exact(x):
        f = _num(x)
        if f < 0:
            if k % 2 == 0:
                _err("DOMAIN", "even root of a negative number is not real", "check the sign or use an odd root")
            r = _exact_root(-f, k)
            if r is not None:
                return nm.norm(-r)
            with localcontext() as ctx:
                ctx.prec = nm.PREC + 15
                v = (nm.frac_to_dec(-f)) ** (Decimal(1) / Decimal(k))
            return -nm.round_dec(v)
        r = _exact_root(f, k)
        if r is not None:
            return nm.norm(r)
        with localcontext() as ctx:
            ctx.prec = nm.PREC + 15
            v = (nm.frac_to_dec(f)) ** (Decimal(1) / Decimal(k))
        return nm.round_dec(v)
    if x < 0:
        if k % 2 == 0:
            _err("DOMAIN", "even root of a negative number is not real", "check the sign")
        return -nm.round_dec(nm.frac_to_dec(-x) ** (Decimal(1) / Decimal(k)))
    return nm.round_dec(nm.frac_to_dec(x) ** (Decimal(1) / Decimal(k)))




def _unit_node_to_str(node) -> str:
    kind = node[0]
    if kind == "name":
        return node[1]
    if kind == "num":
        return node[1]
    if kind == "un" and node[1] == "+":
        return _unit_node_to_str(node[2])
    if kind == "bin":
        op = node[1]
        if op in ("*", "/"):
            return f"{_unit_node_to_str(node[2])} {op} {_unit_node_to_str(node[3])}"
        if op == "**":
            return f"{_unit_node_to_str(node[2])}^{_unit_node_to_str(node[3])}"
    _err("PARSE", "unit argument must be a unit name or expression like km/h or m^2", "pass units without quotes, e.g. convert(5, km, m)")


def _has_pi(node) -> bool:
    """True if the expression mentions pi — trig treats such angles as radians."""
    kind = node[0]
    if kind == "name":
        return node[1] == "pi"
    if kind == "num":
        return False
    if kind == "un":
        return _has_pi(node[2])
    if kind == "pct" or kind == "fact":
        return _has_pi(node[1])
    if kind == "bin":
        return _has_pi(node[2]) or _has_pi(node[3])
    if kind == "call":
        return any(_has_pi(a) for a in node[2])
    return False


def _name_value(name: str, span=None):
    if name == "pi":
        return nm.dec_pi()
    if name == "e":
        return nm.dec_e()
    if name == "tau":
        with localcontext() as ctx:
            ctx.prec = nm.PREC + 5
            v = nm.dec_pi() * 2
        return nm.round_dec(v)
    _err("UNKNOWN_NAME", f"unknown name '{name}'", "known constants: " + ", ".join(_CONSTS) + "; known functions: " + ", ".join(_FUNCS + _UNIT_FUNCS) + ", " + ", ".join(_PHYS_NAMES), span)


def evaluate(node):
    kind = node[0]
    if kind == "num":
        lit = node[1]
        v = nm.decimal_from_literal(lit)
        if v is None:
            _err("PARSE", f"invalid number literal {lit!r}", "use digits, optional decimal point, optional e-notation")
        return v
    if kind == "name":
        return _name_value(node[1].lower(), None)
    if kind == "un":
        v = evaluate(node[2])
        return v if node[1] == "+" else (-v if not isinstance(v, Decimal) else -v)
    if kind == "pct":
        v = evaluate(node[1])
        return _div(v, 100)
    if kind == "fact":
        return _factorial(evaluate(node[1]))
    if kind == "bin":
        op = node[1]
        a = evaluate(node[2])
        if op == "**":
            # retain base exactness check via _pow
            pass
        b = evaluate(node[3])
        if op == "/" and _is_exact(b) and b == 0:
            _err("DIV_ZERO", "division by zero", "check the denominator")
        return _BIN[op](a, b)
    if kind == "call":
        name, args, span = node[1], node[2], node[3]
        lname = name.lower() if isinstance(name, str) else name
        if lname == "convert":
            if len(args) != 3:
                _err("PARSE", f"convert() expects 3 argument(s) (value, from_unit, to_unit), got {len(args)}", "e.g. convert(5, km, m)", span)
            val = evaluate(args[0])
            fu = _unit_node_to_str(args[1])
            tu = _unit_node_to_str(args[2])
            return _units.convert(val, fu, tu)
        if lname in _phys.FUNCS:
            fn, lo, hi = _phys._FUNCS[lname]
            if not (lo <= len(args) <= hi):
                _err("PARSE", f"{name}() expects {lo}{'' if lo == hi else '..' + str(hi)} argument(s), got {len(args)}", f"call {name}() with SI arguments", span)
            vals = [evaluate(a) for a in args]
            return fn(*vals)
        if lname in ("sin", "cos", "tan") and len(args) == 1 and _has_pi(args[0]):
            rad = evaluate(args[0])
            with localcontext() as ctx:
                ctx.prec = nm.PREC + 15
                deg = nm.frac_to_dec(rad) * Decimal(180) / nm.dec_pi()
            return _trig_ratio(lname, nm.round_dec(deg))
        vals = [evaluate(a) for a in args]
        return _call(lname, vals, span)
    _err("INTERNAL", f"unknown node {kind!r}")


class Calc:
    """Exact numeric evaluator; every call returns a CalcResult and never raises."""

    def eval(self, expression: str, steps: bool = False) -> CalcResult:
        expr_str = expression if isinstance(expression, str) else ""
        try:
            norm = normalize(expression)
            tree = parse(norm)
            val = evaluate(tree)
            s, approx, exact = nm.format_number(val)
            return CalcResult(ok=True, expr=norm, value=s, exact=exact, approx=approx)
        except EvalError as e:
            return CalcResult(ok=False, expr=expr_str, error=e.error)
        except RecursionError:
            return CalcResult(ok=False, expr=expr_str, error=CalcError("TOO_LARGE", "expression nested too deeply", "simplify the expression"))
        except Exception as e:  # defensive: never raise across the boundary
            return CalcResult(ok=False, expr=expr_str, error=CalcError("INTERNAL", f"internal error: {type(e).__name__}: {e}", "please report this expression"))

    def eval_many(self, expressions) -> list[CalcResult]:
        return [self.eval(e) for e in expressions]

    def verify(self, claim, expression: str, rel_tol: float = 1e-9):
        import pycalc_verify

        return pycalc_verify.verify(claim, expression, self, rel_tol=rel_tol)

    def __call__(self, expression: str) -> CalcResult:
        return self.eval(expression)
