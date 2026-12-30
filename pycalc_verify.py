"""Claim verification: check a model's asserted value against recomputation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pycalc_numeric as nm
import pycalc_units as punits
from pycalc_result import EvalError


@dataclass
class CheckResult:
    match: bool
    claim: str
    computed: str
    exact_match: bool
    exact_computed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "match": self.match,
            "claim": self.claim,
            "computed": self.computed,
            "exact_match": self.exact_match,
            "exact_computed": self.exact_computed,
            **({"detail": self.detail} if self.detail else {}),
        }


def _as_fraction(s: str):
    s = s.strip().replace(",", "")
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            return Fraction(a.strip()) / Fraction(b.strip())
        return Fraction(Decimal(s))
    except Exception:
        return None


def verify(claim, expr: str, calc, rel_tol: float = 1e-9) -> CheckResult:
    """Compare a claimed number/expression against the recomputed value of expr."""
    res = calc.eval(expr)
    claim_s = str(claim).strip()
    if not res.ok:
        return CheckResult(False, claim_s, str(res.value), False, False, f"expression error: {res.error.code}: {res.error.message}")
    computed_s = res.value or ""
    comp_frac = _as_fraction(computed_s)
    claim_frac = _as_fraction(claim_s)
    if claim_frac is not None and comp_frac is not None:
        if claim_frac == comp_frac:
            if res.exact:
                return CheckResult(True, claim_s, computed_s, True, True, "exact rational equality")
            return CheckResult(True, claim_s, computed_s, False, False, "matches rounded inexact value")
        # numeric closeness fallback
        try:
            cf = float(claim_frac)
            gf = float(comp_frac)
        except Exception:
            return CheckResult(False, claim_s, computed_s, False, res.exact, "mismatch")
        close = math.isclose(cf, gf, rel_tol=rel_tol, abs_tol=1e-12)
        return CheckResult(close, claim_s, computed_s, False, res.exact,
                           "approx match" if close else "value differs")
    # claim may itself be an expression ("sqrt(2)") — evaluate it
    cres = calc.eval(claim_s)
    if cres.ok:
        cf, gf = _as_fraction(cres.value or ""), comp_frac
        if cf is not None and gf is not None and cf == gf:
            return CheckResult(True, claim_s, computed_s, True, res.exact, "exact rational equality")
        try:
            close = math.isclose(float(cres.approx if cres.approx is not None else float(cf)),
                                 float(res.approx if res.approx is not None else float(gf)),
                                 rel_tol=rel_tol, abs_tol=1e-12)
        except Exception:
            close = False
        return CheckResult(close, claim_s, computed_s, False, res.exact,
                           "approx match" if close else "value differs")
    return CheckResult(False, claim_s, computed_s, False, res.exact, "claim is not a number")


def verify_unit(unit: str, expected: str) -> bool:
    return punits.same_dimension(unit, expected)
