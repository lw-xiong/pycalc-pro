# pycalc-pro roadmap: the exactness coprocessor for small LLMs

## The problem we are solving

Small LLMs (1–8B) are bad at math for five measurable reasons, not because they "can't reason":

1. **Tokenization destroys place value.** `1234` becomes `["1","234"]` or `["123","4"]`; digit-level arithmetic over these tokens is unreliable.
2. **They compute in latent space with no exactness.** Float-ish guesses, silent rounding (0.1 + 0.2), impossible magnitudes (2^64 off by 10^12), confident wrong answers.
3. **They never verify.** A wrong number costs the same tokens as a right one; there is no second pass.
4. **Error compounds across steps.** A word problem is 4–8 dependent operations; one bad digit poisons the answer.
5. **They are sloppy about units, domains, and syntax.** Mixing kg and km/h, deg/rad, `^` vs `**`, unicode minus, percentages, scientific notation.

**Positioning:** pycalc-pro is not another math library. It is the reliable numeric coprocessor you give a small model so it stops doing arithmetic itself: exact in, verified out, callable in one tool call, zero-dependency by default.

**Design laws**

- Exact by construction: `Fraction`/`Decimal`/symbolic first, float only at print time.
- Verify, don't trust: every result carries the canonical expression, exact value, steps, and a dimension check.
- Forgiving input, strict output: accept LLM-shaped math (`^`, `3x`, `20%`, `5 km/h`, unicode minus), emit one stable JSON shape.
- Zero-weight core: stdlib-only. Numba/CuPy/SymPy are optional extras, never requirements.
- Claims are measured: no README number ships without a script that reproduces it.

---

## Phase 0 — Truth pass (days, not weeks)

Goal: every public claim is true before adding anything.

- [ ] Delete or implement the C++/GPU claims. No `.cpp/.cu` exists; drop "C++ extension" and "GPU tiers" from code, docstrings, README, and the profile card until real.
- [ ] Publish `2.1.0` to PyPI from current main (the published `2.0.2` is broken: imports `core`/`interface` top-level, `import pycalc_pro` fails).
- [ ] Fix the CLI: honor argv subcommands as documented, exit cleanly on EOF (current REPL loops forever printing `Unknown command: EOF`).
- [ ] Delete dead acceleration layers from the core path (`cpp_bridge.py` phantom code) — or move behind a verified optional extra.
- [ ] CI badge truth: test matrix green on 3.10/3.12/3.13, `pip install pycalc-pro` smoke test from a clean wheel.
- [ ] Gate: fresh venv, `pip install pycalc-pro`, `python -c "from pycalc_pro import PyCalcAI"` and one CLI call pass on PyPI artifact (not editable install).

## Phase 1 — Exactness core (1–2 weeks)

Goal: the engine cannot silently produce a wrong number.

- [ ] `value.py`: one result type `CalcResult{ok, exact, approx, expr, unit, steps, notes}`. Arithmetic in `Fraction`/`Decimal` with configurable precision; irrational/symbolic via optional SymPy, else high-precision Decimal.
- [ ] `parse.py`: tolerant normalizer + safe AST parser. Handles `^`, implicit multiplication `3x`, `%`, `×÷−`, thousands separators, sci notation `1.2e-3`, units (`5 kg`, `9.81 m/s^2`), degrees vs radians with explicit policy, and returns `ParseError{hint, position}` written for an LLM to retry correctly.
- [ ] Dimensional analysis: every physics op checks dimensions via pint (or a small built-in dimension table) and reports `unit` plus mismatch errors that name the expected dimension.
- [ ] `verify.py`: `check(claim, context)` — given a model's asserted number/unit/formula, return pass/fail + exact value. This is the killer feature for self-correction loops.
- [ ] Killing old float paths: calculator math ops return exact when inputs are rational; float formatting uses significant figures and never hides rounding (`approx` field carries float when it differs).
- [ ] Property + differential tests: Hypothesis-generated expressions vs SymPy/Fraction; 10k random expressions, zero mismatches; fuzz `parse`/`compute` with garbage, zero uncaught exceptions.
- [ ] Gate: 100% exact on generated rational arithmetic suite; 0 crashes on fuzz corpus; every op tested against an independent oracle.

## Phase 2 — The small-LLM interface (2 weeks)

Goal: a 1B model can use it reliably in one call.

- [ ] One tool: `calc(request)` with a tiny stable JSON schema (MCP + OpenAI/Anthropic tool definitions generated from one source). Ops: `eval`, `solve`, `convert`, `physics`, `verify`, `batch`. Unknown op → error listing valid ops.
- [ ] Token-efficient responses: answer first, then exact/approx/steps only if asked (`detail: "number" | "steps"`). Target < 40 output tokens for scalar mode.
- [ ] Batch + chain: multiple expressions in one call; `steps` returns intermediate values with labeled variables so the model can reuse them (`x1`, `x2`).
- [ ] `solve`: linear equations, systems, quadratic, units conversion, percentage/proportion, sequence and stats helpers — the top-20 primitives from real word-problem failure logs, not the long tail.
- [ ] MCP server + recipes: llama.cpp / Ollama / LM Studio / vLLM tool-calling snippets; system-prompt line: "Use calc for every numeric step; never compute mentally."
- [ ] Gate: schema valid under OpenAI/MCP validators; end-to-end tool call works with Ollama or llama.cpp locally on a 1–3B model.

## Phase 3 — Make the model use it (2–3 weeks)

Goal: measurable lift on real small models.

- [ ] `bench/`: eval harness. Task sets: GSM8K-style word problems (300-item subset), unit/dimensional problems, exact arithmetic traps (0.1+0.2, big ints, percentages), physics formula problems, expression repair. Models: Qwen2.5/3 0.5–3B, Llama 3.2 1B/3B, Phi-3.5-mini, Gemma 2B.
- [ ] Run two arms per model: base vs base + calc tool (same prompts/temperature; tool-call retry on structured error up to 1 retry).
- [ ] Failure log analytics: categorize every remaining failure (wrong tool call, ignored result, bad setup, parser reject) and fix the top cause in `parse.py` / tool docs, not by prompting around it.
- [ ] Numbers recorded in `bench/RESULTS.md` with exact commands and seeds.
- [ ] Gate: published table of base vs +calc accuracy and tool-call reliability; at least one model shows clear lift and none regress on plain arithmetic.

## Phase 4 — Ship the claim (1 week)

- [ ] PyPI release `2.2.0` (zero-dep core; extras `[symbolic]`, `[numba]`, `[gpu]` only if real), CLI, MCP server, tool JSON.
- [ ] README rewritten around the benchmark table and a 5-line integration example; the hook becomes the measured lift, not adjectives.
- [ ] Profile card copy updated to the verified claim only.
- [ ] Reproducibility: `make bench` from clean clone; CI publishes wheel + runs the install smoke test; release notes carry benchmark numbers.

---

## Success criteria (what "does what it claims" means)

| Claim | Metric |
| :--- | :--- |
| Exact arithmetic | 100% of generated rational/Decimal suite exact; `approx` differs only when documented |
| Robust parsing | ≥ 95% of real LLM-shaped math strings parse first try; every rejection returns a fixable `hint` |
| Units/physics | Dimension mismatch caught 100% of the time on test corpus |
| Verification | `verify` catches injected wrong numbers in ≥ 99% of cases |
| Small-LLM lift | Measurable accuracy gain on the bench for 1–3B models; tool-call success > 90% with ≤ 1 retry |
| Footprint | stdlib-only install, import < 100 ms, scalar eval < 5 ms p95 |
| Honesty | Every README/profile number generated by a committed script |

## Non-goals

- Not a CAS or a competitor to SymPy/Wolfram.
- No CUDA/C++ until there is a benchmark that proves the fallback insufficient.
- No long-tail domain math; only the primitives small models actually miss.
