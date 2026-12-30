PyCalc Pro 3.0.0 is a full rewrite: an exact numeric coprocessor for small language models (0.5B–8B), shipped as a Python library, CLI, stdio MCP server, and tool protocol — with zero runtime dependencies.

## Highlights

- **One `calc` tool** in OpenAI, Anthropic and MCP schemas: `eval`, `convert`, `physics`, `verify`, `batch`, `help`. Text fallback for models without tool calling: `<<calc: expr>>` → `<<calc result: …>>`.
- **Exact values, not good guesses.** Ints and rationals stay exact (`0.1 + 0.2` → `0.3`, `770562 * 3241` → `2497391442`); non-terminating rationals stay `n/d` with a float `approx`; `exact: false` marks irrational results.
- **Errors built for self-repair.** Typed codes (`PARSE`, `DOMAIN`, `DIV_ZERO`, `UNIT`, `TOO_LARGE`, `UNKNOWN_NAME`) with messages, spans and hints — plus hard bounds so junk input never hangs.
- **Units and physics.** Exact SI unit conversions with affine temperatures, plus 20 SI formulas with dimension metadata and oracle tests.
- **Measured, not assumed.** Paired base vs `+calc` benchmark on four open GGUF models, 100 deterministic tasks each, greedy decoding via `llama-server`:

| Model | Base acc | + pycalc acc | Delta | Valid tool calls |
| :--- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct Q4_K_M | 34% | **63%** | +29 pp | 62% |
| Qwen2.5-1.5B-Instruct Q4_K_M | 60% | **88%** | +28 pp | 89% |
| Huihui-Qwen3.5-2B Q5_K_M | 51% | **90%** | +39 pp | 92% |
| Spark-X2.5-4B Q4_K_S | 48% | **93%** | +45 pp | 87% |

- **164 tests** covering exact arithmetic, differential checks against `Fraction`/`math`, 1,500-input fuzzing, bounds, unit/physics oracles, protocol and MCP; plus `scripts/check_readme.py` verifying every README number against the committed JSONL.
- **README** with hero banner, inline 13-second demo video, architecture table, and comparison with existing exact-calculator MCP servers (`docs/PRIOR_ART.md`).

## Install

```sh
pip install pycalc-pro

# library
python -c "import pycalc; print(pycalc.Calc().eval('0.1 + 0.2').value)"   # 0.3

# CLI
pycalc "2 + 3 * 4"           # 14

# stdio MCP server
pycalc-mcp
```

## Honest limits

- Benchmark scope is four models, one 100-task set, one seed, one GPU. It is a signal, not a generalization claim.
- 0.5B instruction-following is the ceiling there (62% valid calls, 0/15 on units); the tool cannot fix a model that will not call it.
- No CAS: no complex numbers, symbolic algebra or matrices; physics/units are curated subsets.

## Upgrade from 2.x

The old `pycalc-pro` 2.0.2 package failed on import (`import pycalc_pro` was broken). That code is frozen at tag `v2-legacy`; 3.0.0 is a fresh implementation with flat top-level modules (`pycalc*.py`).

## Links

- [README](https://github.com/lw-xiong/pycalc-pro#readme)
- [PyPI](https://pypi.org/project/pycalc-pro/)
- [Benchmark results](https://github.com/lw-xiong/pycalc-pro/blob/main/bench/RESULTS.md)
- [Prior art](https://github.com/lw-xiong/pycalc-pro/blob/main/docs/PRIOR_ART.md)
- [Roadmap](https://github.com/lw-xiong/pycalc-pro/blob/main/docs/ROADMAP.md)

**License:** MIT © Alexander Davin Kristanto. Full changelog: https://github.com/lw-xiong/pycalc-pro/commits/v3.0.0
