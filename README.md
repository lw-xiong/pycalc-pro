# PyCalc Pro

[![CI](https://img.shields.io/github/actions/workflow/status/lw-xiong/pycalc-pro/ci.yml?style=for-the-badge)](https://github.com/lw-xiong/pycalc-pro/actions/workflows/ci.yml)
[![Status](https://img.shields.io/badge/status-3.0.0%20rewrite%20in%20progress-orange?style=for-the-badge)](docs/ROADMAP.md)
[![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)

> **Status: 3.0.0 rehaul in progress.** See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the audit,
> plan, and gates.
>
> - `pip install pycalc-pro` (PyPI `2.0.2`) is **broken** (it installs top-level `core`/`interface`
>   and `import pycalc_pro` fails). Do not use it. No fixed release has been published yet.
> - The `2.x` code on `main` is frozen at tag `v2-legacy`; it works from source but ships no
>   C++ or GPU code despite older claims.
> - This README will be rewritten when 3.0.0 lands.

## What 3.0.0 is

An exact numeric coprocessor for small language models (≤8B): forgiving math parsing, exact
rational/Decimal results, typed repairable errors, bounded output, stdlib-only core, and a
published small-model benchmark.

## 3.0 dev usage

```python
import pycalc

c = pycalc.Calc()
r = c.eval("0.1 + 0.2")
print(r.value, r.exact)   # 0.3 True
print(c.eval("1/3").to_dict())
print(c.eval("1/0").to_dict())  # typed DIV_ZERO error with hint
```

```bash
pycalc "2 + 3 * 4"        # 14
pycalc --json "1/0"       # JSON CalcResult with error
```

## Old 2.x usage (frozen, source install only)

```bash
git clone https://github.com/lw-xiong/pycalc-pro.git
cd pycalc-pro && git checkout v2-legacy
pip install -e .
python -c 'from pycalc_pro import PyCalcAI; print(PyCalcAI().compute("2 + 3 * 4"))'
```

## License

MIT. See `LICENSE`.
