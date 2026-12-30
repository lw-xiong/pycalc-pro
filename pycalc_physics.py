"""Curated physics formulas with dimension metadata and oracle tests.

Every formula is SI-in / SI-out, keeps exact rational arithmetic when the
inputs and constants are exact, and declares its argument/return dimensions.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

import pycalc_numeric as nm
from pycalc_result import EvalError

# exact SI-defined constants
C_LIGHT = 299792458  # m/s exact
H_PLANCK = Fraction(Decimal("6.62607015e-34"))  # J s exact
K_BOLTZ = Fraction(Decimal("1.380649e-23"))  # J/K exact
N_AVOGADRO = Fraction(Decimal("6.02214076e23"))  # 1/mol exact
R_GAS = K_BOLTZ * N_AVOGADRO  # J/(mol K)
G_STANDARD = Fraction(Decimal("9.80665"))  # m/s^2 exact (standard gravity)
K_COULOMB = Fraction(Decimal("8.9875517923e9"))  # N m^2 / C^2 (CODATA exact to shown digits)
G_NEWTON = Decimal("6.67430e-11")  # m^3 kg^-1 s^-2 (measured, approximate)


def _div0(what="denominator"):
    raise EvalError("DOMAIN", f"{what} must be non-zero", "check the inputs")


def _need(args, n):
    if len(args) != n:
        raise EvalError("PARSE", f"expected {n} argument(s), got {len(args)}")


def _sqrt_dec(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = x.sqrt()
    return nm.round_dec(v)


def _div_dec(a, b: Decimal):
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = a / b
    return nm.round_dec(v)


def _all_exact(args):
    return all(nm.is_exact(a) for a in args)


def _fr(v):
    return Fraction(v)


def _dec(v):
    return nm.frac_to_dec(v)


def kinetic_energy(mass, velocity):
    if _all_exact((mass, velocity)):
        m, v = _fr(mass), _fr(velocity)
        return nm.norm(Fraction(1, 2) * m * v * v)
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        m, v = _dec(mass), _dec(velocity)
        v2 = m * v * v / 2
    return nm.round_dec(v2)


def potential_energy(mass, height, gravity=G_STANDARD):
    if _all_exact((mass, height, gravity)):
        return nm.norm(_fr(mass) * _fr(height) * _fr(gravity))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(mass) * _dec(height) * _dec(gravity)
    return nm.round_dec(v)


def force(mass, acceleration):
    if _all_exact((mass, acceleration)):
        return nm.norm(_fr(mass) * _fr(acceleration))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(mass) * _dec(acceleration)
    return nm.round_dec(v)


def work(force_value, distance):
    if _all_exact((force_value, distance)):
        return nm.norm(_fr(force_value) * _fr(distance))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(force_value) * _dec(distance)
    return nm.round_dec(v)


def power(work_value, time):
    if nm.is_exact(time) and time == 0:
        _div0("time")
    if _all_exact((work_value, time)):
        return nm.norm(_fr(work_value) / _fr(time))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(work_value) / _dec(time)
    return nm.round_dec(v)


def momentum(mass, velocity):
    if _all_exact((mass, velocity)):
        return nm.norm(_fr(mass) * _fr(velocity))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(mass) * _dec(velocity)
    return nm.round_dec(v)


def density(mass, volume):
    if nm.is_exact(volume) and volume == 0:
        _div0("volume")
    if _all_exact((mass, volume)):
        return nm.norm(_fr(mass) / _fr(volume))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(mass) / _dec(volume)
    return nm.round_dec(v)


def pressure(force_value, area):
    if nm.is_exact(area) and area == 0:
        _div0("area")
    if _all_exact((force_value, area)):
        return nm.norm(_fr(force_value) / _fr(area))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(force_value) / _dec(area)
    return nm.round_dec(v)


def acceleration(initial_velocity, final_velocity, time):
    if nm.is_exact(time) and time == 0:
        _div0("time")
    if _all_exact((initial_velocity, final_velocity, time)):
        return nm.norm((_fr(final_velocity) - _fr(initial_velocity)) / _fr(time))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = (_dec(final_velocity) - _dec(initial_velocity)) / _dec(time)
    return nm.round_dec(v)


def wave_speed(frequency, wavelength):
    if _all_exact((frequency, wavelength)):
        return nm.norm(_fr(frequency) * _fr(wavelength))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(frequency) * _dec(wavelength)
    return nm.round_dec(v)


def ohms_voltage(current, resistance):
    if _all_exact((current, resistance)):
        return nm.norm(_fr(current) * _fr(resistance))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(current) * _dec(resistance)
    return nm.round_dec(v)


def _gamma_dec(velocity):
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        vd = _dec(velocity)
        c = Decimal(C_LIGHT)
        ratio = vd / c
        if abs(ratio) >= 1:
            raise EvalError("DOMAIN", "velocity must be less than the speed of light", "|v| < 299792458 m/s")
        gamma = Decimal(1) / (Decimal(1) - ratio * ratio).sqrt()
    return nm.round_dec(gamma)


def relativistic_gamma(velocity):
    if nm.is_exact(velocity) and velocity == 0:
        return 1
    if nm.is_exact(velocity) and abs(_fr(velocity)) >= C_LIGHT:
        raise EvalError("DOMAIN", "velocity must be less than the speed of light", "|v| < 299792458 m/s")
    return _gamma_dec(velocity)


def time_dilation(proper_time, velocity):
    g = relativistic_gamma(velocity)
    if g == 1:
        return proper_time
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(proper_time) * (_dec(g) if isinstance(g, Decimal) else Decimal(g))
    return nm.round_dec(v)


def length_contraction(length, velocity):
    g = relativistic_gamma(velocity)
    if g == 1:
        return length
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(length) / (_dec(g) if isinstance(g, Decimal) else Decimal(g))
    return nm.round_dec(v)


def schwarzschild_radius(mass):
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = Decimal(2) * G_NEWTON * _dec(mass) / (Decimal(C_LIGHT) ** 2)
    return nm.round_dec(v)


def escape_velocity(mass, radius):
    if nm.is_exact(radius) and radius == 0:
        _div0("radius")
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = (Decimal(2) * G_NEWTON * _dec(mass) / _dec(radius)).sqrt()
    return nm.round_dec(v)


def photon_energy(frequency):
    if _all_exact((frequency,)):
        return nm.norm(H_PLANCK * _fr(frequency))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(H_PLANCK) * _dec(frequency)
    return nm.round_dec(v)


def de_broglie_wavelength(momentum_value):
    if nm.is_exact(momentum_value) and momentum_value == 0:
        _div0("momentum")
    if _all_exact((momentum_value,)):
        return nm.norm(H_PLANCK / _fr(momentum_value))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(H_PLANCK) / _dec(momentum_value)
    return nm.round_dec(v)


def coulomb_force(q1, q2, r):
    if nm.is_exact(r) and r == 0:
        _div0("distance")
    if _all_exact((q1, q2, r)):
        return nm.norm(K_COULOMB * _fr(q1) * _fr(q2) / (_fr(r) ** 2))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(K_COULOMB) * _dec(q1) * _dec(q2) / (_dec(r) ** 2)
    return nm.round_dec(v)


def ideal_gas_pressure(moles, temperature, volume):
    if nm.is_exact(volume) and volume == 0:
        _div0("volume")
    if _all_exact((moles, temperature, volume)):
        return nm.norm(_fr(moles) * R_GAS * _fr(temperature) / _fr(volume))
    with localcontext() as ctx:
        ctx.prec = nm.PREC + 15
        v = _dec(moles) * _dec(R_GAS) * _dec(temperature) / _dec(volume)
    return nm.round_dec(v)


_FUNCS = {
    "kinetic_energy": (kinetic_energy, 2, 2),
    "potential_energy": (potential_energy, 2, 3),
    "force": (force, 2, 2),
    "work": (work, 2, 2),
    "power": (power, 2, 2),
    "momentum": (momentum, 2, 2),
    "density": (density, 2, 2),
    "pressure": (pressure, 2, 2),
    "acceleration": (acceleration, 3, 3),
    "wave_speed": (wave_speed, 2, 2),
    "ohms_voltage": (ohms_voltage, 2, 2),
    "relativistic_gamma": (relativistic_gamma, 1, 1),
    "time_dilation": (time_dilation, 2, 2),
    "length_contraction": (length_contraction, 2, 2),
    "schwarzschild_radius": (schwarzschild_radius, 1, 1),
    "escape_velocity": (escape_velocity, 2, 2),
    "photon_energy": (photon_energy, 1, 1),
    "de_broglie_wavelength": (de_broglie_wavelength, 1, 1),
    "coulomb_force": (coulomb_force, 3, 3),
    "ideal_gas_pressure": (ideal_gas_pressure, 3, 3),
}

FUNCS = _FUNCS

# metadata: signature (names, unit strings), return unit — validated by tests against pycalc_units
FORMULAS = {
    "kinetic_energy": (["mass", "velocity"], ["kg", "m/s"], "J"),
    "potential_energy": (["mass", "height", "gravity"], ["kg", "m", "m/s^2"], "J"),
    "force": (["mass", "acceleration"], ["kg", "m/s^2"], "N"),
    "work": (["force", "distance"], ["N", "m"], "J"),
    "power": (["work", "time"], ["J", "s"], "W"),
    "momentum": (["mass", "velocity"], ["kg", "m/s"], "kg*m/s"),
    "density": (["mass", "volume"], ["kg", "m^3"], "kg/m^3"),
    "pressure": (["force", "area"], ["N", "m^2"], "Pa"),
    "acceleration": (["v0", "v1", "time"], ["m/s", "m/s", "s"], "m/s^2"),
    "wave_speed": (["frequency", "wavelength"], ["Hz", "m"], "m/s"),
    "ohms_voltage": (["current", "resistance"], ["A", "ohm"], "V"),
    "relativistic_gamma": (["velocity"], ["m/s"], ""),
    "time_dilation": (["proper_time", "velocity"], ["s", "m/s"], "s"),
    "length_contraction": (["length", "velocity"], ["m", "m/s"], "m"),
    "schwarzschild_radius": (["mass"], ["kg"], "m"),
    "escape_velocity": (["mass", "radius"], ["kg", "m"], "m/s"),
    "photon_energy": (["frequency"], ["Hz"], "J"),
    "de_broglie_wavelength": (["momentum"], ["kg*m/s"], "m"),
    "coulomb_force": (["q1", "q2", "distance"], ["coulomb", "coulomb", "m"], "N"),
    "ideal_gas_pressure": (["moles", "temperature", "volume"], ["mol", "K", "m^3"], "Pa"),
}


def call(name: str, args):
    fn, lo, hi = _FUNCS[name]
    if not (lo <= len(args) <= hi):
        raise EvalError("PARSE", f"{name}() expects {lo}{'' if lo == hi else '..' + str(hi)} argument(s), got {len(args)}",
                        f"call {name}() with the documented SI arguments")
    return fn(*args)
