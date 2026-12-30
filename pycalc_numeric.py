"""Exact numeric core: int/Fraction are exact, Decimal is explicitly approximate."""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from pycalc_result import EvalError

PREC = 50  # working digits for inexact values

PI_STR = "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899"
E_STR = "2.71828182845904523536028747135266249775724709369995957496696762772407663035354759"


def is_exact(x) -> bool:
    return isinstance(x, (int, Fraction)) and not isinstance(x, bool)


def norm(x):
    """Canonicalize exact values: whole Fractions become ints."""
    if isinstance(x, Fraction) and x.denominator == 1:
        return x.numerator
    return x


def frac_to_dec(x, prec: int = PREC) -> Decimal:
    if isinstance(x, Decimal):
        return x
    f = Fraction(x)
    with localcontext() as ctx:
        ctx.prec = prec + 15
        return Decimal(f.numerator) / Decimal(f.denominator)


def to_dec(x, prec: int = PREC) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec + 15
        v = frac_to_dec(x, prec)
    with localcontext() as ctx:
        ctx.prec = prec
        return +v


def round_dec(v: Decimal, prec: int = PREC) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        return +v


def dec_pi() -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 5
        v = Decimal(PI_STR)
    return round_dec(v)


def dec_e() -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 5
        v = Decimal(E_STR)
    return round_dec(v)


def format_number(x):
    """Return (value_str, approx_float_or_None, exact_bool)."""
    if is_exact(x):
        if isinstance(x, int):
            return str(x), None, True
        f = Fraction(x)
        d = f.denominator
        a = b = 0
        while d % 2 == 0:
            d //= 2
            a += 1
        while d % 5 == 0:
            d //= 5
            b += 1
        if d == 1:
            n = max(a, b)
            with localcontext() as ctx:
                ctx.prec = len(str(abs(f.numerator))) + n + 5
                s = Decimal(f.numerator) / Decimal(f.denominator)
            out = format(s, "f")
            if "." in out:
                out = out.rstrip("0").rstrip(".")
            return out, None, True
        # non-terminating rational: exact as a fraction, decimal as approx
        return f"{f.numerator}/{f.denominator}", float(f), True
    s = format(x, ".12g")
    if "e" not in s and "E" not in s and "." in s:
        s = s.rstrip("0").rstrip(".")
    return s, float(x), False


def decimal_from_literal(lit: str):
    """Exact rational value of a numeric literal like '0.1' or '1.2e-3'."""
    try:
        d = Decimal(lit)
    except Exception:
        return None
    if not d.is_finite():
        return None
    if abs(d.adjusted()) > 5000:
        raise EvalError("TOO_LARGE", f"number {lit} has an exponent outside ±5000", "keep exponents within ±5000")
    return norm(Fraction(d))


# --- decimal transcendental helpers (used only when an exact value is not possible) ---


def d_exp(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 15
        v = x.exp()
    return round_dec(v)


def d_ln(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 15
        v = x.ln()
    return round_dec(v)


def d_sqrt(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC + 15
        v = x.sqrt()
    return round_dec(v)


def d_sin_cos_deg(deg: Decimal):
    """Return (sin, cos) of an angle in degrees, Decimal precision."""
    with localcontext() as ctx:
        ctx.prec = PREC + 20
        pi = +Decimal(PI_STR)
        rad = deg * pi / Decimal(180)
        two_pi = 2 * pi
        n = int((rad / two_pi).to_integral_value(rounding="ROUND_HALF_EVEN"))
        x = rad - n * two_pi
        x2 = x * x
        eps = Decimal(10) ** (-(PREC + 8))
        sin_t = x
        sin_s = x
        cos_t = Decimal(1)
        cos_s = Decimal(1)
        k = 1
        while True:
            sin_t = -sin_t * x2 / ((2 * k) * (2 * k + 1))
            cos_t = -cos_t * x2 / ((2 * k - 1) * (2 * k))
            sin_s += sin_t
            cos_s += cos_t
            if abs(sin_t) < eps and abs(cos_t) < eps:
                break
            k += 1
            if k > 1000:
                break
    return round_dec(sin_s), round_dec(cos_s)
