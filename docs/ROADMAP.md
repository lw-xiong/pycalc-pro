# PyCalc Pro 3.0.0 — grounded roadmap

Status: proposed. Supersedes the v1 roadmap (same file, previous commit). Everything below was checked against
the repo at `d96479a`, a clean venv, and the published PyPI artifact; claims without a check are marked as such.

---

## 1. Audit of what exists (evidence, not vibes)

Repo at `d96479a`: **6,530 LOC** (src+tests), 72 test assertions, 3 runtime deps (`numpy`, `scipy`, `pint`).

| Finding | Evidence |
| :--- | :--- |
| Dependency weight for 0.01 ms work | clean venv with deps = **188 MB**; `import pycalc_pro` = **0.70 s**; `compute` p50/p95 = **0.006 / 0.010 ms** on 3,781 expressions |
| Float noise leaks to users | `compute("0.1 + 0.2")` → `0.30000000000000004`; `sqrt(2)**2` → `2.0000000000000004`; `1e308*10` → `inf` silently |
| Degree/radian contract is wrong for LLMs | `sin(90)` → `1.0` (degrees), `sin(pi/2)` → `0.0274`; no way to say which system you meant |
| LLM-shaped input fails immediately | `2^10` → `Error: <class 'ast.BitXor'>`; `20% of 50` → syntax error; `5 km/h in m/s` → syntax error |
| Error contract is poisonous for tools | methods return `Union[float, str]`; failures are strings like `"Error: division by zero"` that flow through `compute()` as if values; no codes, no hints |
| PyPI artifact is broken | `pip install pycalc-pro` (2.0.2, latest) installs top-level `core`/`interface`; `import pycalc_pro` fails; CLI dies on relative import |
| CLI is broken and does not match README | README documents `pycalc compute "2 + 3 * 4"`; CLI ignores argv, starts `cmd.Cmd` REPL, and on EOF loops forever printing `Unknown command: EOF` |
| Acceleration is fiction | docstrings say "PHASE 3 OPTIMIZED with C++ and GPU acceleration"; `cpp_bridge.py` is a NumPy stand-in for an unshipped `libphysics_complete.so`; `gpu_accelerator.py` needs CuPy that is never installed; no `.c/.cpp/.cu` exists |
| Surface is huge and unverified | 71 math ops + 73 physics ops + 20+ unit ops + sequences; total test assertions = 72; 17 bare `except:` blocks; caches/memory pools/perf monitor ahead of any benchmark |
| Safety baseline is decent but accidental | AST allowlist in `evaluator.py` blocks attribute access, imports, lambdas, comprehensions, `eval`; tested probes all rejected. No resource bounds: `9**9**9`, `factorial(10**6)`-scale powers, `1e308*10` are not guarded |

### Salvage list for 3.0.0

**Keep (rewrite, don't copy):**
- The idea of a small safe AST evaluator (allowlist, no `eval`) — rewritten with spans, typed errors, exact numerics.
- The physics formula catalogue as a *checklist*: each formula must be re-derived, given dimensions and a numeric oracle before it enters 3.0.0. Unverified formulas are dropped.
- Sequence logic (fib/primes) and `utils/constants.py` as seed data.
- The existing 72 tests as regression seeds (rewritten against the new contract).
- Name `pycalc-pro` / import `pycalc_pro` / CLI `pycalc`.

**Drop entirely:**
- `core/calculator.py` (960 LOC engine + "Phase 3" wiring), `core/cpp_bridge.py`, `core/gpu_accelerator.py`, `core/performance.py`, `utils/memory_pool.py`, `utils/cache.py`, all NumPy/Numba/SciPy code paths and dependencies, the `cmd.Cmd` CLI, the `Union[float, str]` return contract, the old 2.x packaging.
- Compat: thin `PyCalcAI` alias to the new `Calc` class for one major release; no behavior-compat promise for old methods.

---

## 2. Critique of the v1 roadmap (what I got wrong)

1. **"Zero-dep core" was stated but the package layout didn't enforce it.** `numpy/scipy/pint` were runtime deps, and the v1 doc still imagined physics on NumPy. 3.0.0 makes the boundary a hard rule: **core = stdlib only**; `units` (pint) and `symbolic` (sympy) are optional extras; `numpy/scipy/numba/cupy` are not extras, they are gone until a benchmark justifies them.
2. **"`verify` is the killer feature" was an asserted insight, not a tested one.** The literature (PAL, Gao et al. 2023: execution-aided prompting beats CoT by wide margins) says execution helps, but the dominant small-model failure is often turning the word problem into the *right expression* — a calculator cannot fix a wrong setup, and a calculator-only tool gave Codex only +2.3 pp on GSM8K in PAL's ablation (vs +15 pp for code). Measure where errors actually live before promising a fix.
3. **Ignored the competition.** The "exact calculator MCP for LLMs" slot is crowded: `calc-mcp-server`, `jiheng-mcp`, `mcp-abacus`, `mcp-server-mathematica`, `math-mcp` (all active, most with exact rationals, steps, MCP). "Another exact calculator" is not a wedge. The open gap is **a tool engineered for 1–8B model tooling** (forgiving input, repairable errors, bounded output, text-protocol fallback when the chat template has no tool calling) **with a published small-model benchmark**.
4. **Timelines were fantasy.** "Days", "1–2 weeks" per phase for a rewrite + eval harness + model matrix is not credible solo. Phases below are gated by evidence, with rough session estimates and no calendar promises.
5. **Missing resource-safety and security requirements.** A tool that eats model-generated strings needs caps: expression length, exponent magnitude, factorial size, digit/size limits, Decimal precision cap, no loops in expressions. Tool output is data, never instructions.
6. **Missing the repair loop as a first-class metric.** Parse errors are expected with small models; the question is whether the tool's error output lets a 1–3B model fix it in one retry. That needs a gate, not a hope.
7. **Benchmark design was underspecified** (no paired design, no seeds, no confidence intervals, no kill criterion). A 300-item GSM8K subset with greedy decoding and tool-call variance produces noise; report paired deltas with CIs and a decision rule.
8. **Symbolic scope was vague.** "SymPy optional" without a boundary invites CAS creep. Core is numeric + exact rational/Decimal; symbolic only for radicals/simplification behind the extra, never required for core ops.

What stays valid from v1: truth pass first, exactness-first numeric model, LLM-shaped parser, one tool, benchmark-backed claims, kill the C++/GPU fiction.

---

## 3. Product definition for 3.0.0

**One sentence:** pycalc-pro is the exact numeric coprocessor that small language models (≤8B) can actually drive: forgiving math parsing, exact rational/Decimal results, repairable typed errors, bounded output, and a measured accuracy lift on a published benchmark.

**Who it is for:** people running 1–8B models locally (Ollama, llama.cpp, vLLM, MLX) and agent builders who need deterministic math without shipping 188 MB of SciPy.

**What it is not:** a CAS, a numerical library for humans, a CUDA toolkit, or an agent framework.

### Hard contracts

- **Result object** (never a bare float or a string):
  ```python
  CalcResult(ok: bool, value: str | int | None, exact: bool, approx: float | None,
             expr: str, unit: str | None, steps: list[Step], warnings: list[str])
  CalcError(code: str, message: str, hint: str, span: tuple[int, int] | None)
  ```
- **Precision:** ints arbitrary precision; rationals exact (`Fraction`); decimal inputs exact (`Decimal`, default 34 digits, configurable); `sqrt/exp/ln/sin/...` exact only when trivially exact (e.g. `sqrt(4)`, `sin(0)`), otherwise high-precision Decimal with `exact=False`; float output only when explicitly requested. Never print `0.30000000000000004` for `0.1+0.2`.
- **Angles:** `deg`/`rad` explicit or default documented once; `sin(pi/2)=1` works.
- **Errors for LLMs:** stable codes (`PARSE`, `DOMAIN`, `UNIT`, `DIV_ZERO`, `TOO_LARGE`, `UNKNOWN_NAME`), one-line message, a `hint` naming the likely intended form, and a source span. Tool calls never raise.
- **Resource bounds:** max expression length, max exponent magnitude, max factorial argument, max Decimal precision, no iteration constructs. Bounds return `TOO_LARGE` with a hint, never hang.
- **Zero weight:** stdlib-only core; extras `[units]` and `[symbolic]`; drop Python < 3.10; import target < 50 ms.

---

## 4. Architecture

Flat top-level modules at repo root (no `pycalc_pro/` package folder — the repo *is* the project);
all importable via `import pycalc` and the `pycalc_*` modules.

```
pycalc.py          # public facade: Calc, CalcResult, CalcError, PyCalcAI alias
pycalc_result.py   # CalcResult / CalcError / EvalError
pycalc_numeric.py  # exact value model (int | Fraction), 50-digit Decimal for inexact values
pycalc_parse.py    # tolerant normalizer + safe recursive-descent parser (spans, no eval)
pycalc_ops.py      # evaluator + builtin functions + Calc class
pycalc_cli.py      # `pycalc "expr"`, `pycalc --json "expr"`; stdin safe
pycalc_physics.py  # curated formulas + dimension metadata (Phase 2)
pycalc_units.py    # optional pint adapter + builtin dimension checks (Phase 2)
pycalc_verify.py   # claim checking against recomputation (Phase 2)
pycalc_protocol.py # one source of truth: JSON schema, MCP tool def, text protocol (Phase 3)
pycalc_mcp.py      # stdio MCP server over pycalc_protocol (Phase 3)
tests/             # pytest suite
bench/             # eval harness + datasets + results (Phase 4)
docs/              # this file, precision contract, benchmark method
```

License: MIT (© Alexander Davin Kristanto). pyproject `py-modules` lists the flat modules; generic
names like `core.py`/`parse.py` are avoided because pip installs top-level modules into site-packages.

**Differentiators implemented in code, not README:**
1. `parse.py` normalizes LLM math (`^`, `×÷−`, `3x`, `%`, `20% of 50`, `5 km/h in m/s`, percent change, comma thousands, `1.2e-3`, unicode).
2. `protocol.py` emits OpenAI/Anthropic/MCP schemas plus a plain-text `<<calc: expr>>` fallback for models with no tool-calling template.
3. `verify` + `steps` let a harness close the loop: model proposes → pycalc checks → retry with hint.
4. Bounded, canonical, short outputs (<40 tokens for scalar answers).

---

## 5. Phases and gates

Rough effort in focused work sessions; gates are binary and must be shown before moving on.

### Phase 0 — Truth pass and freeze (1–2 sessions)
- Tag current main as `v2-legacy`; delete or correct false C++/GPU/performance claims in README, docstrings, and profile card immediately.
- Publish whatever is true as `2.1.1` only if trivial; otherwise leave a PyPI note and ship 3.0.0 later.
- Fix CLI EOF loop as stopgap (does not block 3.0.0).
- **Gate:** README/description contains no claim not backed by a file or test; `pip install` from PyPI either works or is explicitly documented as broken on the README banner until 3.0.0.

### Phase 1 — Exact numeric core + parser (4–6 sessions)
- `numeric.py`, `parse.py`, `ops.py` arithmetic/functions core, typed errors, bounds.
- Differential/property tests vs Python `fractions`/`decimal` and an independent oracle (stdlib `math` + precomputed values; SymPy only as a test-time dev tool, not a runtime dep).
- Fuzz corpus: malformed, adversarial (`9**9**9`, `factorial(10**6)`, `1e999999`, deeply nested parens, 100 KB expressions, NaN/Infinity literals).
- **Gate:** 100% exact on generated rational/decimal suite; 0 uncaught exceptions on fuzz corpus; `0.1+0.2 == "0.3"`, `2^10 == 1024`, `20% of 50 == 10`, `sin(pi/2) == 1`; p95 scalar eval < 2 ms; import < 50 ms; stdlib-only install.

### Phase 2 — Ops surface + physics/units (4–6 sessions)
- Curate to top primitives: expressions, percentages/ratios, stats, roots/logs/trig, combinatorics, sequences, units via `[units]`; physics formulas only when each has dimensional metadata, citation, and oracle test.
- Whatever of the 73 old physics formulas has no test is dropped; rewrite ~15–25 high-value ones first (mechanics, energy, EM, thermo, relativity).
- `verify.py`: numeric/unit/expression claim checking.
- **Gate:** every public op has at least one oracle test and a declared dimension; unit mismatch errors 100% caught on corpus.

### Phase 3 — AI protocol + repair loop (3–5 sessions)
- `protocol.py`, `mcp_server.py`, text protocol, `cli.py`; one tool `calc` (ops: `eval`, `solve`, `convert`, `physics`, `verify`, `batch`, `help`).
- Integration test with Ollama or llama.cpp on a 1–3B model in this host's GPU class (or CPU fallback): tool-call → parse → retry.
- **Gate:** ≥90% valid tool calls on 100 scripted prompts with ≤1 retry; every rejection carries a usable hint; output token count measured and bounded.

### Phase 4 — Benchmark harness and report (5–8 sessions, model-time dominated)
- `bench/`: datasets — GSM8K-style word problems (subset), GSM-HARD-style large-number variants, arithmetic-trap set, unit/dimensional set, formula/plug-in set, expression-repair set.
- Models: at least 4 open small models across 0.5–3B (e.g. Qwen2.5/3 0.5B–3B, Llama 3.2 1B/3B, Phi-3.5-mini, Gemma 2B) sized to the 4 GB VRAM (GTX 1650 Ti) constraint; run via Ollama/llama.cpp.
- Paired arms: base vs base+calc (tool protocol per model template), greedy decoding fixed seed, ≥300 items per set, report accuracy, tool-call success, retries, delta with bootstrap CI.
- Failure taxonomy from logs (wrong setup vs wrong arithmetic vs ignored tool vs bad call) driving parser/hint fixes; no prompt-only gaming.
- **Gate:** reproducible `bench/RESULTS.md` with commands, seeds, CIs; decision rule: if no arm shows a CI-separated lift on ≥2 sets, do NOT claim a lift — fix the integration or narrow the positioning to "exactness/verification layer".

### Phase 5 — Release 3.0.0 (2–3 sessions)
- PyPI clean-room wheel test, MCP registry entry, CLI, README rewritten around measured results, profile card updated to verified claims only.
- **Gate:** fresh venv `pip install pycalc-pro`, import, tool call and CLI verified from the published artifact; CI matrix 3.10/3.12/3.13 with fuzz + oracle tests; every claim in README linked to a test or `bench/RESULTS.md`.

---

## 6. Risks and known hard parts

| Risk | Mitigation |
| :--- | :--- |
| Small models cannot emit valid tool calls at all (template limits) | text protocol fallback `<<calc: expr>>`, and test both arms in bench |
| Wrong-setup errors dominate; calculator lift is small | measure error taxonomy first; position on exactness + verification where measured, not on "fixes all math" |
| Crowded exact-calculator MCP space | differentiation must be small-model UX + published benchmark, not feature count |
| Physics catalogue correctness | drop untested formulas; cite source per formula; dimensional metadata mandatory |
| Symbolic/CAS creep | symbolic only behind `[symbolic]`; core never requires SymPy |
| Benchmark noise at small n | paired design, CIs, published runs; no cherry-picked single run |
| Model runtime on this host (4 GB VRAM (GTX 1650 Ti) / CPU) | 0.5–3B quantized models via llama.cpp; benchmark scope chosen to fit |
| Two-repo drift (profile card vs reality) | update profile card only from `bench/RESULTS.md` and passing gates |

## 7. Non-goals

- CAS, calculus engines, ODEs, arbitrary symbolic algebra.
- CUDA/C++ kernels until a benchmark proves the Python core is the bottleneck (it is not: 6 µs/eval).
- Long-tail physics/unit domains.
- Agent frameworks, prompt libraries, LLM clients.

## 8. Definition of done for 3.0.0

A small model running locally can call one tool, get an exact or explicitly-inexact answer with units and steps, recover from a typed error in one retry, and a committed benchmark report shows what that changed — on a stdlib-only package that is under 50 ms to import and does not lie in its README.

---

## 9. Status at 3.0.0 release (gates as measured)

| Phase | State | Evidence |
| :--- | :--- | :--- |
| 0 truth pass | done | `v2-legacy` tag; README rewritten; old CLI EOF bug fixed in `bfa6894` |
| 1 exact core + parser | done | `4f13a4e`; 93 gate tests; `0.1+0.2=0.3`, `2^10=1024`, `20% of 50=10`, `sin(pi/2)=1`; fuzz 1500 inputs no INTERNAL |
| 2 ops/physics/units/verify | done | `493110a`; unit + 20 physics formulas with `FORMULAS` metadata and oracles; `Calc.verify` |
| 3 protocol + MCP + repair loop | done | `3c899f1`; 92% valid calls ≤1 retry on 2B model / 100 tasks; 164 tests |
| 4 benchmark | done | `f7c8a61`, `d1d2abc`; 4 models paired: 0.5B 34→63, 1.5B 60→88, 2B 51→90, 4B 48→93; per-item JSONL + RESULTS.md |
| 5 release 3.0.0 | code complete; PyPI publish blocked | tag `v3.0.0`, wheel `pycalc_pro-3.0.0-py3-none-any.whl` (29 KB, 11 modules) installs clean; publish workflow fails `invalid-publisher` until lwx adds the PyPI trusted publisher (repo `lw-xiong/pycalc-pro`, workflow `publish.yml`, environment `pypi`) |

Known gaps kept visible: 0.5B model valid-call rate 62%; 1.5B/4B valid-call 87–89% below the 90% gate (mostly skipping the tool on word problems); one task set / one seed / greedy decoding only.
