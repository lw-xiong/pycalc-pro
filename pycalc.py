"""PyCalc Pro public facade: `import pycalc; pycalc.Calc().eval("2 + 2")`."""
from __future__ import annotations

__version__ = "3.0.0.dev0"

from pycalc_ops import Calc
from pycalc_result import CalcError, CalcResult

__all__ = ["Calc", "CalcResult", "CalcError", "__version__"]


class PyCalcAI:
    """Deprecated 2.x compatibility alias for Calc."""

    def __new__(cls, *args, **kwargs):
        import warnings

        warnings.warn("PyCalcAI is deprecated; use Calc", DeprecationWarning, stacklevel=2)
        return Calc()
