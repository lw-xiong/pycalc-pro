# PyCalc Pro

[![CI](https://img.shields.io/github/actions/workflow/status/lw-xiong/pycalc-pro/ci.yml?style=for-the-badge)](https://github.com/lw-xiong/pycalc-pro/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pycalc-pro?style=for-the-badge&color=e06c4f)](https://pypi.org/project/pycalc-pro/)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-2b2b2b?style=for-the-badge&logo=python)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)](LICENSE)

**Exact numeric coprocessor for small language models (0.5B–8B).** One tool call, exact rational
arithmetic instead of mental math, forgiving math syntax, typed errors the model can actually fix,
zero dependencies, ~30 ms import.

## Install

```bash
pip install git+https://github.com/lw-xiong/pycalc-pro.git   # 3.0.0 from main
```

> **PyPI note:** `pycalc-pro` on PyPI is still the broken `2.0.2` (`import pycalc_pro` fails); that
> code is frozen at tag `v2-legacy`. 3.0.0 is tagged `v3.0.0` with a trusted-publishing workflow,
> but the PyPI publisher entry for this repo has not been configured yet. Install from git until
> `pip install pycalc-pro` resolves to 3.0.0.

## Quick start

```python
import pycalc

c = pycalc.Calc()
r = c.eval("0.1 + 0.2")
print(r.value, r.exact)          # 0.3 True
print(c.eval("1/3").to_dict())   # {'ok': True, 'value': '1/3', 'exact': True, 'approx': 0.333...}
print(c.eval("2^10").value)      # 1024
print(c.eval("20% of 50").value) # 10
print(c.eval("sin(pi/2)").value) # 1
print(c.verify("125", "kinetic_energy(10, 5)").match)  # True
print(c.eval("1/0").to_dict())
# {'ok': False, ..., 'error': {'code': 'DIV_ZERO', 'message': 'division by zero', 'hint': 'check the denominator'}}
```

CLI:

```bash
pycalc "2 + 3 * 4"            # 14
pycalc "convert(100, C, F)"   # 212
pycalc --json "1/0"           # JSON CalcResult, exit code 1
```

## Use it as an LLM tool

One tool, one schema, three wire formats — OpenAI/Anthropic function calling, MCP, and a plain-text
fallback for models without tool-calling templates:

```python
import pycalc_protocol as proto

tools = proto.openai_tools()            # single `calc` function
result = proto.handle({"op": "eval", "expression": "17 * 23"})
# {'ok': True, 'value': '391'}
```

Ops: `eval`, `convert`, `physics`, `verify`, `batch`, `help`.

MCP server (stdio, stdlib-only):

```json
{ "mcpServers": { "pycalc": { "command": "pycalc-mcp" } } }
```

Plain-text protocol for tiny models:

```text
<<calc: 15% of 240>>   ->   <<calc result: 36>>
```

## Does it help small models?

Paired runs on 100 deterministic tasks (arithmetic, decimals/percent, units, physics, word problems),
temperature 0, local `llama-server` on a 4 GB GPU:

| Model | Base accuracy | + pycalc-pro | Valid tool calls |
| :--- | :--- | :--- | :--- |
| Qwen2.5-0.5B-Instruct Q4_K_M | 34% | **63%** (+29 pp) | 62% |
| Qwen2.5-1.5B-Instruct Q4_K_M | 60% | **88%** (+28 pp) | 89% |
| Huihui-Qwen3.5-2B Q5_K_M | 51% | **90%** (+39 pp) | 92% |
| Spark-X2.5-4B Q4_K_S | 48% | **93%** (+45 pp) | 87% |

Full tables, CIs, per-category breakdown, failure notes, and reproduce commands: [`bench/RESULTS.md`](bench/RESULTS.md).
Scope: 4 models, one task set, greedy decoding — read it as a signal, not a generalization claim.
A tool cannot fix a model that won't call it: the 0.5B model still gets 0/15 on unit conversions.

## What is inside

- **Exact values first:** ints and `Fraction` are exact; `Decimal` (50 digits) appears only when an
  answer is irrational (e.g. `sqrt(2)`, `pi`), and every result carries `exact: true/false`.
- **For LLMs:** accepts `^`, `× ÷ −`, `20% of 50`, implicit multiplication, thousands separators,
  unicode superscripts; degrees for trig, radians when the argument contains `pi`.
- **Typed errors with hints:** `PARSE`, `DOMAIN`, `DIV_ZERO`, `UNIT`, `TOO_LARGE`, `UNKNOWN_NAME`,
  each with a message, a `hint` for one-retry repair, and a span where available.
- **Bounded:** expression length, node count, exponent/factorial/bit limits; never raises across
  the API and never hangs (`9**9**9`, `factorial(100000)`, 100 KB garbage all return errors).
- **Units & physics:** exact SI unit conversions with compound units (`km/h`, `m/s^2`, `kWh`, `GiB`)
  and 20 SI physics formulas with dimension metadata; optional `[units]` (pint) / `[symbolic]` (sympy)
  extras are not required by the core.
- **Footprint:** stdlib-only core, flat modules (`pycalc*.py`), import ~30–50 ms, scalar eval ~0.02 ms p95.

## Status

3.0.0. Development history, audit of the old 2.x code, roadmap phases and gate results:
[`docs/ROADMAP.md`](docs/ROADMAP.md). Prior art and differentiation: [`docs/PRIOR_ART.md`](docs/PRIOR_ART.md).

License: MIT (© Alexander Davin Kristanto). See `LICENSE`.
