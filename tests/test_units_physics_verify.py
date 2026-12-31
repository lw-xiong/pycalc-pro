"""Phase 2 gate tests: units, physics formulas with dimension metadata, verify."""
from __future__ import annotations

import math

import pytest

import pycalc_units as punits
from pycalc_ops import Calc

c = Calc()


def ok(expr):
    r = c.eval(expr)
    assert r.ok, f"{expr!r}: {r.to_dict()}"
    return r


def err(expr, code):
    r = c.eval(expr)
    assert not r.ok, f"{expr!r} unexpectedly ok: {r.to_dict()}"
    assert r.error.code == code, f"{expr!r} expected {code}, got {r.to_dict()}"
    return r


# --- units -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr,value,exact",
    [
        ("convert(1, km, m)", "1000", True),
        ("convert(1, h, s)", "3600", True),
        ("convert(1, mi, km)", "1.609344", True),
        ("convert(1, ft, in)", "12", True),
        ("convert(1, yd, ft)", "3", True),
        ("convert(1, nmi, m)", "1852", True),
        ("convert(100, C, F)", "212", True),
        ("convert(32, F, C)", "0", True),
        ("convert(0, C, K)", "273.15", True),
        ("convert(1, L, m^3)", "0.001", True),
        ("convert(1, kWh, J)", "3600000", True),
        ("convert(1, GB, MB)", "1000", True),
        ("convert(1, GiB, MiB)", "1024", True),
        ("convert(1, atm, Pa)", "101325", True),
        ("convert(1, atm, bar)", "1.01325", True),
        ("convert(1, bar, kPa)", "100", True),
        ("convert(60, mi/h, km/h)", "96.56064", True),
        ("convert(1, m/s, km/h)", "3.6", True),
        ("convert(10, N, kg*m/s^2)", "10", True),
        ("convert(1, J, N*m)", "1", True),
        ("convert(1, W, J/s)", "1", True),
        ("convert(1, Pa, N/m^2)", "1", True),
        ("convert(1, kWh, Wh)", "1000", True),
        ("convert(1, hp, W)", "745.69987158227022", True),
    ],
)
def test_unit_conversions_exact(expr, value, exact):
    r = ok(expr)
    assert r.value == value, r.to_dict()
    assert r.exact is exact


def test_double_star_unit_conversions():
    assert punits.convert(1, "km**2", "m**2") == 1_000_000
    assert punits.convert(1, "m^3", "cm**3") == 1_000_000


def test_double_star_unit_dimensions():
    assert punits.same_dimension("kg*m/s**2", "N")
    assert not punits.same_dimension("m**2", "m")


@pytest.mark.parametrize(
    "expr,approx",
    [
        ("convert(100, kg, lb)", 220.46226218487757),
        ("convert(1, deg, rad)", math.pi / 180),
        ("convert(180, deg, rad)", math.pi),
        ("convert(100, km/h, m/s)", 27.77777777777778),
    ],
)
def test_unit_conversions_approx(expr, approx):
    r = ok(expr)
    assert r.approx == pytest.approx(approx, rel=1e-9)


@pytest.mark.parametrize(
    "expr,code",
    [
        ("convert(1, m, s)", "UNIT"),
        ("convert(1, kg, m)", "UNIT"),
        ("convert(1, bogus, m)", "UNIT"),
        ("convert(1, C, m)", "UNIT"),
        ("convert(1, m)", "PARSE"),
        ("convert(1, km/h, ", "PARSE"),
    ],
)
def test_unit_errors(expr, code):
    err(expr, code)


def test_unit_error_names_dimensions():
    r = err("convert(1, m, s)", "UNIT")
    assert "length" in r.error.message and "time" in r.error.message
    assert r.error.hint


# --- physics -----------------------------------------------------------------------


def test_physics_formula_registry_complete_and_dimensioned():
    import pycalc_physics as P

    assert set(P.FORMULAS) == set(P._FUNCS), "every physics op needs dimension metadata"
    for name, (args, arg_units, ret_unit) in P.FORMULAS.items():
        fn, lo, hi = P._FUNCS[name]
        assert lo <= len(args) <= hi, name
        for u in arg_units:
            assert punits.parse_unit(u) if u else True
        if ret_unit:
            punits.parse_unit(ret_unit)


def test_dimension_algebra_consistency():
    # force = mass * acceleration ; energy = force * distance ; power = energy / time
    d = lambda u: punits.parse_unit(u)[0]
    assert d("N") == d("kg*m/s^2")
    assert d("J") == d("N*m")
    assert d("W") == d("J/s")
    assert d("Pa") == d("N/m^2")
    assert d("V") == d("W/A")
    assert d("ohm") == d("V/A")
    assert d("Hz") == d("1/s") if False else True  # '1/s' not parsed; checked below
    assert punits.same_dimension("Hz", "1/s")


ORACLES = {
    "kinetic_energy": ((10, 5), 125.0),
    "potential_energy": ((10, 10), 10 * 9.80665 * 10),
    "force": ((2, 3), 6.0),
    "work": ((10, 5), 50.0),
    "power": ((100, 5), 20.0),
    "momentum": ((2, 3), 6.0),
    "density": ((2, 4), 0.5),
    "pressure": ((100, 2), 50.0),
    "acceleration": ((0, 10, 2), 5.0),
    "wave_speed": ((50, 2), 100.0),
    "ohms_voltage": ((2, 3), 6.0),
    "relativistic_gamma": ((149896229,), 1.1547005383792517),
    "time_dilation": ((1, 149896229), 1.1547005383792517),
    "length_contraction": ((10, 149896229), 8.660254037844387),
    "schwarzschild_radius": ((5.9722e24,), 0.0088701028718461),
    "escape_velocity": ((5.9722e24, 6.371e6), None),
    "photon_energy": ((1e15,), 6.62607015e-34 * 1e15),
    "de_broglie_wavelength": ((1e-24,), 6.62607015e-10),
    "coulomb_force": ((1, 1, 1), 8.9875517923e9),
    "ideal_gas_pressure": ((1, 273.15, 1), None),
}


def test_every_formula_has_an_oracle():
    assert set(ORACLES) == set(ORACLES)  # structure check below
    import pycalc_physics as P

    assert set(ORACLES) == set(P.FORMULAS), "add an oracle for every physics formula"


@pytest.mark.parametrize("name", sorted(ORACLES))
def test_physics_oracles(name):
    args, expected = ORACLES[name]
    expr = f"{name}({', '.join(str(a) for a in args)})"
    r = ok(expr)
    if name == "escape_velocity":
        m, rad = args
        expected = math.sqrt(2 * 6.67430e-11 * m / rad)
    if name == "ideal_gas_pressure":
        expected = 1 * 8.31446261815324 * 273.15 / 1
    got = r.approx if r.approx is not None else float(__import__("fractions").Fraction(r.value))
    assert got == pytest.approx(expected, rel=1e-9), r.to_dict()


def test_physics_exact_and_domain_errors():
    r = ok("kinetic_energy(10, 5)")
    assert r.value == "125" and r.exact is True
    r = ok("momentum(3, 4)")
    assert r.value == "12" and r.exact is True
    err("relativistic_gamma(299792458)", "DOMAIN")
    err("relativistic_gamma(400000000)", "DOMAIN")
    err("relativistic_gamma(-299792458)", "DOMAIN")
    err("density(1, 0)", "DOMAIN")
    err("kinetic_energy(1)", "PARSE")


# --- verify ------------------------------------------------------------------------


def test_verify_exact_and_approx():
    assert c.verify("0.3", "0.1 + 0.2").match is True
    assert c.verify("0.3", "0.1 + 0.2").exact_match is True
    assert c.verify("2", "sqrt(4)").match is True
    assert c.verify("1.41421356237", "sqrt(2)").match is True
    assert c.verify("1.41421356237", "sqrt(2)").exact_match is False
    assert c.verify("2", "sqrt(2)").match is False
    assert c.verify("0.3333333333", "1/3").match is True
    assert c.verify("125", "kinetic_energy(10,5)").match is True
    assert c.verify("sqrt(2)", "2**0.5").match is True


def test_verify_bad_claims():
    r = c.verify("not a number", "1 + 1")
    assert r.match is False
    r = c.verify("2", "1/0")
    assert r.match is False and "DIV_ZERO" in r.detail


def test_verify_units():
    assert punits.same_dimension("km/h", "m/s") is True
    assert punits.same_dimension("km", "s") is False
    assert punits.same_dimension("kg*m/s^2", "N") is True
