<div align="center">

<img src="docs/assets/banner.png" width="100%" alt="PyCalc Pro banner: exact math for small models, with a terminal showing calc returning exact values">

</div>

https://github.com/user-attachments/assets/a5d24b6f-0321-4390-bd60-927fd0e7063d

<div align="center">

**Exact math for small language models — one tool call, exact values, zero dependencies.**

[Download the 13-second demo (MP4)](docs/assets/hero-film.mp4?raw=true)

[![Version](https://img.shields.io/badge/version-v3.0.0-e06c4f?style=flat-square)](https://github.com/lw-xiong/pycalc-pro/releases)
[![PyPI](https://img.shields.io/pypi/v/pycalc-pro?style=flat-square&color=e06c4f)](https://pypi.org/project/pycalc-pro/)
[![MIT license](https://img.shields.io/badge/license-MIT-e06c4f?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![CI](https://github.com/lw-xiong/pycalc-pro/actions/workflows/ci.yml/badge.svg)](https://github.com/lw-xiong/pycalc-pro/actions/workflows/ci.yml)
[![Downloads](https://img.shields.io/pypi/dm/pycalc-pro?style=flat-square&color=e06c4f)](https://pypi.org/project/pycalc-pro/)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat-square)](.github/CONTRIBUTING.md)

[Install](#quick-start) · [Use as a tool](#three-ways-to-use-it) · [Benchmark](#does-it-help-small-models) · [Compare](#compared-with-other-tools) · [Limits](#limits) · [Roadmap](docs/ROADMAP.md) · [Docs](docs/PRIOR_ART.md)

</div>

**PyCalc Pro** is an exact numeric coprocessor for small language models (0.5B–8B). It is a stdlib-only Python package with four faces — library, CLI, stdio MCP server, and plain-text protocol — that give a model one deterministic `calc` tool. It accepts LLM-shaped math (`^`, `20% of 50`, `100 km/h`, `convert(100, C, F)`), returns exact rational/Decimal values with an `exact` flag, and returns typed errors with hints so a small model can repair a rejected call in one retry.

## Before and after

```python
import pycalc

c = pycalc.Calc()
c.eval("0.1 + 0.2").value        # "0.3"      exact (not 0.30000000000000004)
c.eval("770562 * 3241").value    # "2497391442"
c.eval("20% of 50").value        # "10"
c.eval("sin(pi/2)").value        # "1"
c.eval("convert(100, C, F)").value    # "212"
c.eval("kinetic_energy(10, 5)").value   # "125"
c.verify("125", "0.5 * 10 * 5**2")      # CheckResult(match=True, exact_match=True)
c.eval("1/0").to_dict()
# {'ok': False, ..., 'error': {'code': 'DIV_ZERO', 'message': 'division by zero', 'hint': 'check the denominator'}}
```

What a small model does with the same questions:

```text
Qwen3.5-2B, no tools       arithmetic 5/25   decimals 14/20   units 9/15    physics 10/14
Qwen3.5-2B + calc tool     arithmetic 25/25  decimals 20/20   units 10/15   physics 12/14
```

The arithmetic failure is tokenization and mental accounting, not reasoning: the tool returns the value, the model only has to relay it.

## Three ways to use it

| Surface | Entry point | Ops / behaviour |
| --- | --- | --- |
| **Python library** | `pycalc.Calc().eval(expr)` | `CalcResult{ok, value, exact, approx, error}`; `verify(claim, expr)` |
| **CLI** | `pycalc "2 + 3 * 4"`, `pycalc --json "1/0"` | Prints value or JSON `CalcResult`; exit 1 on error; stdin lines supported |
| **MCP server** | `pycalc-mcp` (stdio) | One tool `calc`: `eval`, `convert`, `physics`, `verify`, `batch`, `help` |
| **Tool protocol** | `pycalc_protocol.openai_tools()` / `anthropic_tools()` | Same schema for OpenAI, Anthropic and MCP; plain-text fallback `<<calc: expr>>` |

The `calc` tool takes a small JSON object and returns a small JSON object:

```json
{ "op": "eval",      "expression": "770562 * 3241" }
{ "op": "convert",   "value": 100, "from_unit": "km/h", "to_unit": "m/s" }
{ "op": "physics",   "name": "kinetic_energy", "args": [10, 5] }
{ "op": "verify",    "claim": "391", "expression": "17 * 23" }
```

```json
{ "ok": true, "value": "2497391442" }
{ "ok": true, "value": "250/9", "approx": 27.77777777777778, "exact": true }
```

When a call is wrong, the error is built for the model to fix itself:

```json
{ "ok": false, "error": { "code": "UNIT", "message": "cannot convert length (m) to time (s)", "hint": "use units of the same dimension, e.g. length units" } }
```

## Quick start

```sh
pip install pycalc-pro

# library
python -c "import pycalc; print(pycalc.Calc().eval('0.1 + 0.2').value)"   # 0.3

# CLI
pycalc "2 + 3 * 4"           # 14
pycalc --json "1/0"          # {"ok": false, ... "code": "DIV_ZERO", ...}, exit 1

# MCP server for Claude Desktop / Cursor / any MCP client
pycalc-mcp --help
```

```json
{ "mcpServers": { "pycalc": { "command": "pycalc-mcp" } } }
```

For models without tool calling, the text protocol:

```text
<<calc: 15% of 240>>   ->   <<calc result: 36>>
```

`pip install pycalc-pro` used to pull a broken `2.0.2` (`import pycalc_pro` failed). That code is frozen at tag `v2-legacy`; 3.0.0 is the rewrite.

## Does it help small models?

Four open models, greedy decoding (`temperature 0`), served by `llama-server` on a 4 GB GTX 1650 Ti. 100 deterministic tasks (seed 20261230): 25 multi-digit arithmetic, 20 decimal/percent, 15 units, 14 physics, 26 word problems. Paired arms: base (no tools) vs base + one `calc` tool (max 1 retry).

| Model | Base acc | + pycalc acc | Delta [95% CI] | Valid tool calls |
| :--- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct Q4_K_M | 34% | **63%** | +29 pp [+15, +43] | 62% |
| Qwen2.5-1.5B-Instruct Q4_K_M | 60% | **88%** | +28 pp [+16, +40] | 89% |
| Huihui-Qwen3.5-2B Q5_K_M | 51% | **90%** | +39 pp [+27, +51] | 92% |
| Spark-X2.5-4B Q4_K_S | 48% | **93%** | +45 pp [+34, +56] | 87% |

Every model gains on this set, and the gain is arithmetic: the tool arm reaches 24–25/25 on multi-digit arithmetic for every model. The misses are instructions the model has to issue correctly — a tool cannot fix a model that will not call it (0.5B valid calls 62%, 0/15 on units). Full per-category table, retries, token counts, failure notes and exact commands: [`bench/RESULTS.md`](bench/RESULTS.md).

Reproduce with any local GGUF model through `llama-server`:

```sh
python3 bench/make_tasks.py
python3 bench/run.py --arm base --out bench/results/base.jsonl
python3 bench/run.py --arm tool --url http://127.0.0.1:18080 --out bench/results/tool.jsonl
python3 bench/run.py --summarize bench/results/base.jsonl bench/results/tool.jsonl
```

## What is inside

| File | Role |
| --- | --- |
| `pycalc.py` | Public facade: `Calc`, `CalcResult`, `CalcError` |
| `pycalc_result.py` | Result / typed error objects (`ok`, `value`, `exact`, `approx`, `error{code,message,hint,span}`) |
| `pycalc_numeric.py` | Exact `int` / `Fraction` values; 50-digit `Decimal` only when a value is irrational |
| `pycalc_parse.py` | Tolerant tokenizer + recursive-descent parser; no `eval` |
| `pycalc_ops.py` | Evaluator, builtin functions, bounds, `Calc.verify` |
| `pycalc_units.py` | Exact SI unit table + compound unit parser; affine temperatures; deg/rad |
| `pycalc_physics.py` | 20 SI formulas with dimension metadata and oracle tests |
| `pycalc_protocol.py` | One tool schema: OpenAI, Anthropic, MCP + text protocol + `handle()` |
| `pycalc_mcp.py` | Stdlib stdio MCP server |
| `pycalc_cli.py` | `pycalc` and `pycalc --json` entry point |
| `bench/` | Task generator, paired evaluator, per-item results and `RESULTS.md` |
| `docs/ROADMAP.md`, `docs/PRIOR_ART.md` | Audit of the old 2.x code, gated roadmap, competitor landscape |

Contracts that hold on every call:

- **Exactness:** ints and `Fraction` are exact; non-terminating rationals stay `n/d` with a float `approx` beside them; `exact: false` marks irrational results (`sqrt(2)`, `pi`).
- **Errors, not exceptions:** `Calc.eval` never raises and never returns a string in place of a number. Codes: `PARSE`, `DOMAIN`, `DIV_ZERO`, `UNIT`, `TOO_LARGE`, `UNKNOWN_NAME`.
- **Bounds:** expression length 2000, 500 AST nodes, depth 80, exponent limit 100000, factorial 5000; `9**9**9`, `factorial(100000)` and junk input return errors instead of hanging.
- **Syntax:** `^`, `× ÷ −`, `20% of 50`, implicit multiplication (`2(3+4)`), thousands separators, unicode superscripts; trig uses degrees, or radians when the argument contains `pi`.
- **Footprint:** no runtime dependencies, flat modules, import ~30–50 ms, scalar eval ~0.02 ms p95.

## Compared with other tools

| Tool | Exact rationals | Units / physics | Small-model tooling | Published small-model eval |
| --- | --- | --- | --- | --- |
| **PyCalc Pro** | ints + `Fraction`, Decimal for irrationals | SI units + 20 physics formulas with dimensions | `calc` schema for OpenAI/Anthropic/MCP/text, hint errors, bounds | yes — 4 models, 100 paired tasks, CIs |
| [calc-mcp-server](https://pypi.org/project/calc-mcp-server) | exact ints, 12-digit float formatting | no | single MCP calculator tool | none |
| [jiheng-mcp](https://pypi.org/project/jiheng-mcp) | fractions + symbolic (SymPy) | units, finance, dates | MCP with steps, teaching errors | none |
| [mcp-abacus](https://pypi.org/project/mcp-abacus) | rational + fixed-point + float64 modes | no | MCP calculator with precision verdicts | none |
| [mcp-server-mathematica](https://github.com/VitexSoftware/mcp-server-mathematica) | via SymPy | units via pint | broad SymPy MCP toolset | none |
| [math-mcp](https://github.com/AbderY/math-mcp) | via SymPy | no | sandboxed math + symbolic MCP tools | none |

Landscape notes and literature (PAL's calculator-only ablation, token-boundary arithmetic): [`docs/PRIOR_ART.md`](docs/PRIOR_ART.md).

## Limits

- **Benchmark scope is small.** Four models, one 100-task set, one seed, greedy decoding, a single RTX 1650 Ti. It is a signal, not a generalization claim. 0.5B valid calls are 62%; 1.5B and 4B are 87–89%, below the 90% repair budget gate set in the roadmap.
- **The hard error is setup, not arithmetic.** If the model writes the wrong expression, an exact calculator returns the exact wrong answer. `verify` and the error hints help; they do not make a model reason.
- **No CAS.** No complex arithmetic, no symbolic algebra/calculus by default (`[symbolic]` is an optional extra not wired into the core), no matrices.
- **Physics and units are curated, not exhaustive.** 20 SI formulas and a few dozen unit families; exotic units and far domains are out of scope.
- **Trig has a documented heuristic.** Degrees by default; an argument containing `pi` is treated as radians (`sin(pi/2) == 1`). `sin(0.5)` is degrees.
- **Python 3.10+ only.** Flat top-level modules named `pycalc*.py` (not a package folder) so `import pycalc`, `import pycalc_protocol` and the console scripts work without nesting.

## Check it

```sh
python3 -m pytest tests/ -q       # 164 tests: exactness, differential vs Fraction/math,
                                 # fuzz (1,500 junk inputs), bounds, units/physics oracles, MCP
python3 scripts/check_readme.py   # every benchmark number and local link in this README
```

`scripts/check_readme.py` recomputes each model's accuracy and valid-call rate from `bench/results/*.jsonl` and fails if this README disagrees, or if the version or any linked file is missing. CI runs the tests on every push and pull request.

## Contributing

Bug reports, extra unit families, physics formulas with an oracle and reference, parser edge cases, and small-model eval results are welcome. Read [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md); new ops land with a test, physics entries land with dimensions (`FORMULAS`) and an oracle, and every number in the README must pass `scripts/check_readme.py`.

## FAQ

**Is PyCalc Pro a CAS or a math library for humans?** Neither. It is a tool surface built for small models to call: forgiving syntax, exact results, explicit error contracts for self-repair. SymPy is a test-time oracle and an optional extra, not a dependency.

**Why not just let the model use Python?** A 1–8B model that can run Python still has to write a correct program and read the result. PyCalc Pro gives it one schema, one call, no code execution, milliseconds of latency, and deterministic bounds.

**Does it really help, or is this a benchmark artifact?** The paired delta is positive on all four tested models with CIs excluding zero, and per-item JSONL is committed so it can be recomputed. The scope limits above say how far that goes.

**Why are units weak in the 0.5B row?** Because the model calls `eval` with conversion phrases or skips the tool; the engine itself returns typed `UNIT` errors and exact conversions when called correctly.

**Is it safe to feed LLM output to it?** Yes. Expressions are tokenized and parsed with a hand-written recursive-descent parser; there is no `eval`, no attribute access, no imports, no loops, and hard bounds on size and computation.

## Credits

- [PAL: Program-aided Language Models](https://arxiv.org/abs/2211.10435) (Gao et al.) for the execution-aided prompting baseline that motivated measuring instead of assuming.
- The arithmetic-tokenization studies (Singh & Strouse 2024; token-boundary carry errors in small models) for naming the failure this targets.
- The exact-calculator projects listed under [Compared with other tools](#compared-with-other-tools) for showing where the bar is.

## License

MIT © Alexander Davin Kristanto. See [`LICENSE`](LICENSE).
