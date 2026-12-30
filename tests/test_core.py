"""Phase 1 gate tests: exact numeric core, tolerant parser, typed errors, bounds."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from fractions import Fraction

import pytest

from pycalc_ops import Calc

c = Calc()


def ok(expr):
    r = c.eval(expr)
    assert r.ok, f"{expr!r} failed: {r.to_dict()}"
    return r


def err(expr, code=None):
    r = c.eval(expr)
    assert not r.ok, f"{expr!r} unexpectedly ok: {r.to_dict()}"
    assert r.error is not None and r.error.message
    if code:
        assert r.error.code == code, f"{expr!r} expected {code}, got {r.to_dict()}"
    return r


# --- exact arithmetic & formatting -------------------------------------------------


@pytest.mark.parametrize(
    "expr,value,exact",
    [
        ("2 + 3 * 4", "14", True),
        ("0.1 + 0.2", "0.3", True),
        ("1/3", "1/3", True),
        ("(1/3) * 3", "1", True),
        ("1/8", "0.125", True),
        ("2^10", "1024", True),
        ("2**100", "1267650600228229401496703205376", True),
        ("2**-3", "0.125", True),
        ("-4**2", "-16", True),
        ("2**3**2", "512", True),
        ("(-2)**3", "-8", True),
        ("20% of 50", "10", True),
        ("1e-3", "0.001", True),
        ("20% * 50", "10", True),
        ("50%", "0.5", True),
        ("5!", "120", True),
        ("2(3+4)", "14", True),
        ("(1+2)(3+4)", "21", True),
        ("2 × 3", "6", True),
        ("8 ÷ 2", "4", True),
        ("10 − 4", "6", True),
        ("1,000 + 1", "1001", True),
        ("sqrt(16)", "4", True),
        ("sqrt(4/9)", "2/3", True),
        ("8 ** (1/3)", "2", True),
        ("(-8) ** (1/3)", "-2", True),
        ("abs(-7)", "7", True),
        ("floor(3.7)", "3", True),
        ("ceil(3.2)", "4", True),
        ("round(2.5)", "3", True),
        ("round(2.345, 2)", "2.35", True),
        ("round(-2.5)", "-3", True),
        ("gcd(12, 18, 30)", "6", True),
        ("lcm(4, 6)", "12", True),
        ("comb(5, 2)", "10", True),
        ("perm(5, 2)", "20", True),
        ("mod(10, 3)", "1", True),
        ("mod(-1, 3)", "2", True),
        ("min(3, 1, 2)", "1", True),
        ("max(3, 1, 2)", "3", True),
        ("sign(-4)", "-1", True),
        ("hypot(3, 4)", "5", True),
        ("log10(1000)", "3", True),
        ("log2(8)", "3", True),
        ("log(100)", "2", True),
        ("log(27, 3)", "3", True),
        ("ln(1)", "0", True),
        ("exp(0)", "1", True),
        ("sin(90)", "1", True),
        ("sin(30)", "0.5", True),
        ("cos(60)", "0.5", True),
        ("tan(45)", "1", True),
        ("sin(0)", "0", True),
    ],
)
def test_exact_values(expr, value, exact):
    r = ok(expr)
    assert r.value == value, r.to_dict()
    assert r.exact is exact


@pytest.mark.parametrize(
    "expr,approx",
    [
        ("sqrt(2)", 1.41421356237),
        ("sqrt(2)**2", 2.0),
        ("pi", 3.14159265359),
        ("e", 2.71828182846),
        ("sin(pi/2)", 1.0),
        ("cos(pi)", -1.0),
        ("ln(2)", 0.69314718056),
    ],
)
def test_approx_values(expr, approx):
    r = ok(expr)
    assert r.approx == pytest.approx(approx, rel=1e-9), r.to_dict()


def test_non_terminating_rational_keeps_fraction_and_approx():
    r = ok("1/3")
    assert r.value == "1/3" and r.exact is True
    assert r.approx == pytest.approx(1 / 3)


def test_inexact_is_flagged():
    r = ok("sqrt(2)")
    assert r.exact is False
    assert r.approx == pytest.approx(2 ** 0.5)


# --- errors -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr,code",
    [
        ("1/0", "DIV_ZERO"),
        ("1/(2-2)", "DIV_ZERO"),
        ("sqrt(-1)", "DOMAIN"),
        ("ln(0)", "DOMAIN"),
        ("log(-5)", "DOMAIN"),
        ("tan(90)", "DOMAIN"),
        ("(-1)**0.5", "DOMAIN"),
        ("factorial(-3)", "DOMAIN"),
        ("factorial(1.5)", "DOMAIN"),
        ("2 +", "PARSE"),
        ("(1 + 2", "PARSE"),
        ("2 3", "PARSE"),
        ("2 @ 3", "PARSE"),
        ("", "PARSE"),
        ("foo(2)", "UNKNOWN_NAME"),
        ("x + 1", "UNKNOWN_NAME"),
        ("sqrt()", "PARSE"),
        ("sqrt(1, 2)", "PARSE"),
        ("9**9**9", "TOO_LARGE"),
        ("factorial(100000)", "TOO_LARGE"),
        ("1e999999", "TOO_LARGE"),
        ("mod(1, 0)", "DIV_ZERO"),
    ],
)
def test_errors_are_typed_with_messages(expr, code):
    r = err(expr, code)
    assert r.error.hint or r.error.code in ("DIV_ZERO", "DOMAIN")
    assert r.value is None
    assert r.error.code != "INTERNAL", r.to_dict()


def test_error_has_hint_for_unknown_function_and_span_is_present_for_parse():
    r = err("sqrtt(4)", "UNKNOWN_NAME")
    assert "sqrt" in r.error.hint
    r = err("2 + * 3", "PARSE")
    assert r.error.span is not None


def test_never_raises_on_garbage():
    rng = random.Random(42)
    alphabet = "0123456789+-*/()^%!.,eE pi sqrt sincosabcπ×÷−√²"
    for _ in range(1500):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        r = c.eval(s)
        assert isinstance(r.to_dict(), dict)
        if r.ok:
            assert r.error is None
        else:
            assert r.error is not None and r.error.code != "INTERNAL", (s, r.to_dict())


def test_adversarial_inputs_bounded():
    err("9**9**9", "TOO_LARGE")
    err("(" * 150 + "1" + ")" * 150, "TOO_LARGE")
    err("1" + "+1" * 600, "TOO_LARGE")
    err("2**100000", "TOO_LARGE")
    err("factorial(100000)", "TOO_LARGE")
    err("1e999999", "TOO_LARGE")


def test_non_string_and_empty():
    err("", "PARSE")
    r = c.eval(123)  # type: ignore[arg-type]
    assert not r.ok and r.error.code == "PARSE"
    r = c.eval(None)  # type: ignore[arg-type]
    assert not r.ok


# --- property / differential -------------------------------------------------------


def test_differential_random_rational_arithmetic():
    rng = random.Random(7)
    ops = ["+", "-", "*", "/"]
    for _ in range(500):
        a = Fraction(rng.randint(-1000, 1000), rng.randint(1, 100))
        b = Fraction(rng.randint(-1000, 1000), rng.randint(1, 100))
        op = rng.choice(ops)
        if op == "/" and b == 0:
            continue
        expr = f"({a.numerator}/{a.denominator}) {op} ({b.numerator}/{b.denominator})"
        expected = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
        r = ok(expr)
        got = Fraction(r.value)
        assert got == expected, (expr, r.value, expected)
        assert r.exact is True


def test_differential_matches_float_math():
    import math

    cases = [
        ("sqrt(2)", math.sqrt(2)),
        ("exp(1)", math.e),
        ("ln(10)", math.log(10)),
        ("sin(37)", math.sin(math.radians(37))),
        ("cos(123)", math.cos(math.radians(123))),
        ("tan(20)", math.tan(math.radians(20))),
        ("sin(pi/3)", math.sin(math.pi / 3)),
    ]
    for expr, want in cases:
        r = ok(expr)
        assert r.approx == pytest.approx(want, rel=1e-10), (expr, r.to_dict())


# --- API contract ------------------------------------------------------------------


def test_to_dict_is_json_safe():
    r = ok("2 + 2")
    d = r.to_dict()
    assert json.loads(json.dumps(d))["value"] == "4"
    assert d["ok"] is True and d["exact"] is True
    e = err("1/0", "DIV_ZERO").to_dict()
    assert json.loads(json.dumps(e))["error"]["code"] == "DIV_ZERO"


def test_eval_many():
    rs = c.eval_many(["1+1", "2+2", "oops("])
    assert [r.ok for r in rs] == [True, True, False]


def test_cli_smoke():
    out = subprocess.run([sys.executable, "pycalc_cli.py", "2 + 3 * 4"], capture_output=True, text=True, cwd=".")
    assert out.returncode == 0 and out.stdout.strip() == "14"
    out = subprocess.run([sys.executable, "pycalc_cli.py", "--json", "1/0"], capture_output=True, text=True, cwd=".")
    assert out.returncode == 1
    assert json.loads(out.stdout)["error"]["code"] == "DIV_ZERO"
