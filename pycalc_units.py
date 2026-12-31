"""Unit conversion with exact SI factors (builtin) + temperature affine handling.

No runtime dependency: pint remains an optional extra for exotic units.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

import pycalc_numeric as nm
from pycalc_result import EvalError

# Dimension vector order: L, M, T, Temp, I, N, Info, Angle
D_NAMES = ("length", "mass", "time", "temperature", "current", "amount", "information", "angle")


def dim(**kw):
    v = [0] * 8
    idx = {"L": 0, "M": 1, "T": 2, "Temp": 3, "I": 4, "N": 5, "Info": 6, "A": 7}
    for k, val in kw.items():
        v[idx[k]] = val
    return tuple(v)


def _rec(t, name=None):
    names = {
        dim(): "dimensionless", dim(L=1): "length", dim(M=1): "mass", dim(T=1): "time",
        dim(Temp=1): "temperature", dim(I=1): "current", dim(L=2): "area", dim(L=3): "volume",
        dim(L=1, T=-1): "speed", dim(L=1, T=-2): "acceleration", dim(M=1, L=1, T=-1): "momentum",
        dim(M=1, L=1, T=-2): "force", dim(M=1, L=2, T=-2): "energy", dim(M=1, L=2, T=-3): "power",
        dim(M=1, L=-1, T=-2): "pressure", dim(T=-1): "frequency", dim(L=1, M=1, T=-3, I=-1): "voltage",
        dim(L=2, M=1, T=-3, I=-2): "resistance", dim(T=1, I=1): "charge",
    }
    return names.get(t, name or "derived")


# unit name -> (dimension, factor to SI base unit)  (all Fraction = exact by SI definitions)
_L = dim(L=1)
_M = dim(M=1)
_T = dim(T=1)
_UNITS = {
    # length
    "m": (_L, Fraction(1)), "km": (_L, Fraction(1000)), "cm": (_L, Fraction(1, 100)),
    "mm": (_L, Fraction(1, 1000)), "um": (_L, Fraction(1, 10**6)), "nm": (_L, Fraction(1, 10**9)),
    "mi": (_L, Fraction(1609344, 1000)), "mile": (_L, Fraction(1609344, 1000)),
    "yd": (_L, Fraction(9144, 10000)), "ft": (_L, Fraction(3048, 10000)),
    "in": (_L, Fraction(254, 10000)), "inch": (_L, Fraction(254, 10000)),
    "nmi": (_L, Fraction(1852)), "au": (_L, Fraction(149597870700)),
    "ly": (_L, Fraction(9460730472580800)),
    # mass
    "g": (_M, Fraction(1, 1000)), "kg": (_M, Fraction(1)), "mg": (_M, Fraction(1, 10**6)),
    "lb": (_M, Fraction(45359237, 10**8)), "oz": (_M, Fraction(45359237, 16 * 10**8)),
    "t": (_M, Fraction(1000)), "tonne": (_M, Fraction(1000)),
    "st": (_M, Fraction(45359237 * 14, 10**8)),
    # time
    "s": (_T, Fraction(1)), "sec": (_T, Fraction(1)), "ms": (_T, Fraction(1, 1000)),
    "us": (_T, Fraction(1, 10**6)), "min": (_T, Fraction(60)), "h": (_T, Fraction(3600)),
    "hr": (_T, Fraction(3600)), "day": (_T, Fraction(86400)), "d": (_T, Fraction(86400)),
    "week": (_T, Fraction(604800)), "yr": (_T, Fraction(31557600)), "year": (_T, Fraction(31557600)),
    # volume
    "m3": (dim(L=3), Fraction(1)), "cm3": (dim(L=3), Fraction(1, 10**6)),
    "L": (dim(L=3), Fraction(1, 1000)), "l": (dim(L=3), Fraction(1, 1000)),
    "liter": (dim(L=3), Fraction(1, 1000)), "litre": (dim(L=3), Fraction(1, 1000)),
    "mL": (dim(L=3), Fraction(1, 10**6)), "ml": (dim(L=3), Fraction(1, 10**6)),
    "gal": (dim(L=3), Fraction(3785411784, 10**12)),  # US liquid gallon
    # derived mechanics / electricity
    "N": (dim(M=1, L=1, T=-2), Fraction(1)), "J": (dim(M=1, L=2, T=-2), Fraction(1)),
    "W": (dim(M=1, L=2, T=-3), Fraction(1)), "Pa": (dim(M=1, L=-1, T=-2), Fraction(1)),
    "Hz": (dim(T=-1), Fraction(1)), "coulomb": (dim(T=1, I=1), Fraction(1)),
    "V": (dim(M=1, L=2, T=-3, I=-1), Fraction(1)),
    "ohm": (dim(L=2, M=1, T=-3, I=-2), Fraction(1)),
    "A": (dim(I=1), Fraction(1)), "mol": (dim(N=1), Fraction(1)),
    # energy variants
    "cal": (dim(M=1, L=2, T=-2), Fraction(4184, 1000)),
    "kcal": (dim(M=1, L=2, T=-2), Fraction(4184)),
    "eV": (dim(M=1, L=2, T=-2), Fraction(1602176634, 10**28)),
    "Wh": (dim(M=1, L=2, T=-2), Fraction(3600)),
    "kWh": (dim(M=1, L=2, T=-2), Fraction(3600000)),
    # power/pressure variants
    "kW": (dim(M=1, L=2, T=-3), Fraction(1000)), "MW": (dim(M=1, L=2, T=-3), Fraction(10**6)),
    "hp": (dim(M=1, L=2, T=-3), Fraction(74569987158227022, 10**14)),
    "kpa": (dim(M=1, L=-1, T=-2), Fraction(1000)), "kPa": (dim(M=1, L=-1, T=-2), Fraction(1000)),
    "MPa": (dim(M=1, L=-1, T=-2), Fraction(10**6)),
    "bar": (dim(M=1, L=-1, T=-2), Fraction(100000)),
    "atm": (dim(M=1, L=-1, T=-2), Fraction(101325)),
    "psi": (dim(M=1, L=-1, T=-2), Fraction(6894757293168361, 10**12)),
    # information (decimal + binary)
    "bit": (dim(Info=1), Fraction(1)), "byte": (dim(Info=1), Fraction(8)),
    "B": (dim(Info=1), Fraction(8)),
    "KB": (dim(Info=1), Fraction(8000)), "MB": (dim(Info=1), Fraction(8 * 10**6)),
    "GB": (dim(Info=1), Fraction(8 * 10**9)), "TB": (dim(Info=1), Fraction(8 * 10**12)),
    "KiB": (dim(Info=1), Fraction(8 * 1024)), "MiB": (dim(Info=1), Fraction(8 * 1024**2)),
    "GiB": (dim(Info=1), Fraction(8 * 1024**3)),
    # angle (radian base; degree is handled specially because pi is not rational)
    "rad": (dim(A=1), Fraction(1)), "deg": (dim(A=1), Fraction(1)),
    # temperature names handled in convert()
    "K": (dim(Temp=1), Fraction(1)),
}

_TEMP_ALIASES = {
    "c": "C", "celsius": "C", "°c": "C", "degc": "C", "℃": "C",
    "f": "F", "fahrenheit": "F", "°f": "F", "degf": "F", "℉": "F",
    "k": "K", "kelvin": "K",
}


def _tokenize_unit(u: str):
    toks = []
    i = 0
    u = u.strip()
    while i < len(u):
        c = u[i]
        if c.isspace():
            i += 1
            continue
        if u.startswith("**", i):
            toks.append("^")
            i += 2
            continue
        if c in "*/":
            toks.append(c)
            i += 1
            continue
        if c == "^":
            toks.append("^")
            i += 1
            continue
        if c.isdigit():
            j = i
            while j < len(u) and (u[j].isdigit() or u[j] == "."):
                j += 1
            toks.append(("NUM", u[i:j]))
            i = j
            continue
        if c.isalpha() or c in "_°%":
            j = i
            while j < len(u) and (u[j].isalpha() or u[j] in "_°"):
                j += 1
            toks.append(("NAME", u[i:j]))
            i = j
            continue
        raise EvalError("UNIT", f"invalid unit syntax near {u[i:]!r}", "use expressions like 'km/h' or 'm/s^2'")
    return toks


def parse_unit(u: str):
    """Parse a unit expression; returns (dim_tuple, factor_to_SI)."""
    if not isinstance(u, str) or not u.strip():
        raise EvalError("UNIT", "unit must be a non-empty string", "e.g. 'km', 'm/s'")
    toks = _tokenize_unit(u)
    pos = 0
    result_dim = dim()
    result_factor = Fraction(1)

    def mul_in(d, f, sign):
        nonlocal result_dim, result_factor
        result_dim = tuple(result_dim[k] + sign * d[k] for k in range(8))
        result_factor = result_factor * (f if sign == 1 else 1 / f)

    sign = 1
    while pos < len(toks):
        t = toks[pos]
        if t in ("*", "/"):
            sign = -1 if t == "/" else 1
            pos += 1
            continue
        if isinstance(t, tuple) and t[0] == "NUM":
            try:
                sc = Fraction(t[1])
            except Exception:
                raise EvalError("UNIT", f"invalid numeric factor in unit {u!r}", "omit numeric factors or use integers")
            result_factor = result_factor * (sc if sign == 1 else 1 / sc)
            sign = 1
            pos += 1
            continue
        if not (isinstance(t, tuple) and t[0] == "NAME"):
            raise EvalError("UNIT", f"unexpected token in unit {u!r}", "use a unit like 'kg' or 'm/s'")
        name = t[1]
        if name not in _UNITS:
            raise EvalError("UNIT", f"unknown unit '{name}'", "supported: " + ", ".join(sorted(_UNITS)[:20]) + ", ...")
        d, f = _UNITS[name]
        pos += 1
        exp = 1
        if pos < len(toks) and toks[pos] == "^":
            pos += 1
            if pos >= len(toks) or not (isinstance(toks[pos], tuple) and toks[pos][0] == "NUM"):
                raise EvalError("UNIT", "expected integer exponent after '^' in unit", "e.g. 'm^2'")
            exp_s = toks[pos][1]
            if "." in exp_s:
                raise EvalError("UNIT", "unit exponents must be integers", "e.g. 'm^2'")
            exp = int(exp_s)
            pos += 1
        d2 = tuple(x * exp for x in d)
        f2 = f ** exp if exp >= 0 else Fraction(1, 1) / (f ** (-exp))
        mul_in(d2, f2, sign)
        sign = 1
    return result_dim, result_factor


def _is_temp_unit(u: str) -> str | None:
    if not isinstance(u, str):
        return None
    return _TEMP_ALIASES.get(u.strip().lower())


def _temp_to_kelvin(v, scale: str):
    # exact affine maps with Fractions
    if scale == "K":
        return v
    if scale == "C":
        return v + Fraction(27315, 100)
    if scale == "F":
        return (v - 32) * Fraction(5, 9) + Fraction(27315, 100)
    raise EvalError("UNIT", f"unknown temperature unit {scale!r}", "use C, F, or K")


def _kelvin_to(v_k, scale: str):
    if scale == "K":
        return v_k
    if scale == "C":
        return v_k - Fraction(27315, 100)
    if scale == "F":
        return (v_k - Fraction(27315, 100)) * Fraction(9, 5) + 32
    raise EvalError("UNIT", f"unknown temperature unit {scale!r}", "use C, F, or K")


def _to_frac(x):
    if isinstance(x, Fraction):
        return x
    return Fraction(x)


def convert(value, from_unit: str, to_unit: str):
    """Convert a numeric value between compatible units."""
    fs = _is_temp_unit(from_unit)
    ts = _is_temp_unit(to_unit)
    # temperature is affine: only valid between temperature units
    if fs and ts:
        if nm.is_exact(value):
            vk = _temp_to_kelvin(_to_frac(value), fs)
            out = _kelvin_to(vk, ts)
            return nm.norm(out)
        if isinstance(value, Decimal):
            with localcontext() as ctx:
                ctx.prec = nm.PREC + 15
                fd = nm.frac_to_dec(_temp_to_kelvin(Fraction(1), fs))
                # (v - (0 offset)) scale: use Fraction conversion of value approx
                vf = nm.frac_to_dec(value)
            # affine with Decimal: K = v * scale + offset
            scale = Fraction(1) if fs == "K" else (Fraction(1) if fs == "C" else Fraction(5, 9))
            off = Fraction(0) if fs == "K" else (Fraction(27315, 100) if fs == "C" else Fraction(27315, 100) - Fraction(32) * Fraction(5, 9))
            with localcontext() as ctx:
                ctx.prec = nm.PREC + 15
                vk = vf * nm.frac_to_dec(scale) + nm.frac_to_dec(off)
            return _kelvin_dec(vk, ts)
        raise EvalError("UNIT", "temperature conversions need a numeric value", "pass a number")
    if fs or ts:
        raise EvalError("UNIT", "cannot convert a temperature to a non-temperature unit", "temperature units are C, F, K")

    fu, tu = from_unit.strip(), to_unit.strip()
    # angles: degree conversion uses pi, so it cannot go through rational factors
    if fu in ("deg", "rad") or tu in ("deg", "rad"):
        if not (fu in ("deg", "rad") and tu in ("deg", "rad")):
            raise EvalError("UNIT", "angle conversions are only supported between deg and rad", "use deg or rad")
        if fu == tu:
            return nm.norm(Fraction(value)) if nm.is_exact(value) else value
        vd = nm.frac_to_dec(value)
        with localcontext() as ctx:
            ctx.prec = nm.PREC + 15
            v = vd * nm.dec_pi() / Decimal(180) if fu == "deg" else vd * Decimal(180) / nm.dec_pi()
        return nm.round_dec(v)
    d_from, f_from = parse_unit(from_unit)
    d_to, f_to = parse_unit(to_unit)
    if d_from != d_to:
        raise EvalError("UNIT", f"cannot convert {_rec(d_from)} ({from_unit}) to {_rec(d_to)} ({to_unit})",
                        f"use units of the same dimension, e.g. {_rec(d_from)} units")
    if nm.is_exact(value):
        return nm.norm(_to_frac(value) * f_from / f_to)
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = nm.frac_to_dec(value) * nm.frac_to_dec(f_from) / nm.frac_to_dec(f_to)
    return nm.round_dec(v)


def _kelvin_dec(vk: Decimal, scale: str):
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        if scale == "K":
            v = vk
        elif scale == "C":
            v = vk - Decimal("273.15")
        else:
            v = (vk - Decimal("273.15")) * Decimal(9) / Decimal(5) + 32
    return nm.round_dec(v)


def same_dimension(a: str, b: str) -> bool:
    try:
        if _is_temp_unit(a) and _is_temp_unit(b):
            return True
        return parse_unit(a)[0] == parse_unit(b)[0]
    except EvalError:
        return False
