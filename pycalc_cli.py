"""`pycalc` command line: evaluate one expression or print JSON."""
from __future__ import annotations

import json
import sys

from pycalc_ops import Calc


def _print(result, as_json: bool) -> int:
    if as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False))
    elif result.ok:
        print(result.value)
    else:
        print(json.dumps(result.to_dict(), ensure_ascii=False))
    return 0 if result.ok else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = False
    if argv and argv[0] == "--json":
        as_json = True
        argv = argv[1:]
    calc = Calc()
    if argv:
        return _print(calc.eval(" ".join(argv)), as_json)
    if sys.stdin.isatty():
        print("usage: pycalc [--json] \"<expression>\"", file=sys.stderr)
        return 2
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    if not lines:
        return 2
    code = 0
    for ln in lines:
        code |= _print(calc.eval(ln), as_json)
    return code


if __name__ == "__main__":
    sys.exit(main())
