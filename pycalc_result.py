"""Result and error objects returned by pycalc-pro.

Every public call returns a :class:`CalcResult`; failures never raise across the
API boundary and never masquerade as strings that look like numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CalcError:
    code: str
    message: str
    hint: str = ""
    span: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        if self.span is not None:
            d["span"] = [self.span, self.span + 1] if isinstance(self.span, int) else list(self.span)
        return d


class EvalError(Exception):
    """Internal control flow for parse/eval failures; converted to CalcResult."""

    def __init__(self, code: str, message: str, hint: str = "", span: tuple[int, int] | None = None):
        super().__init__(message)
        self.error = CalcError(code, message, hint, span)


@dataclass
class CalcResult:
    ok: bool
    expr: str = ""
    value: str | None = None
    exact: bool = False
    approx: float | None = None
    unit: str | None = None
    steps: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: CalcError | None = None

    def __str__(self) -> str:
        if self.ok:
            return self.value if self.value is not None else ""
        return f"error[{self.error.code}]: {self.error.message}" if self.error else "error"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ok": self.ok,
            "expr": self.expr,
            "value": self.value,
            "exact": self.exact,
        }
        if self.approx is not None:
            d["approx"] = self.approx
        if self.unit is not None:
            d["unit"] = self.unit
        if self.steps:
            d["steps"] = self.steps
        if self.warnings:
            d["warnings"] = self.warnings
        if self.error is not None:
            d["error"] = self.error.to_dict()
        return d
