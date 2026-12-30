# Prior art (checked 2026-12-30)

Question: is pycalc-pro 3.0.0 contributing something or duplicating existing OSS?

## Existing exact calculators for LLMs / agents

| Project | What it already does | What we are NOT |
| :--- | :--- | :--- |
| [`calc-mcp-server`](https://pypi.org/project/calc-mcp-server) | MCP tool `calculate`, AST allowlist, exact ints, 12-sig-digit float formatting, `^`, unicode ops | No fractions/Decimal exactness, one tool only, no repair loop, no benchmark |
| [`jiheng-mcp`](https://pypi.org/project/jiheng-mcp) | MCP exact rationals/radicals/symbolic, steps, teaching errors, units/finance/dates | Broader than us; targets agents generally, no small-model tooling benchmark |
| [`mcp-abacus`](https://pypi.org/project/mcp-abacus) | fixed-point / float / rational / complex modes, precision verdict per answer | One MCP server, no forgiving LLM-syntax layer, no small-model eval |
| [`mcp-server-mathematica`](https://github.com/VitexSoftware/mcp-server-mathematica) | SymPy-backed evaluate/simplify/solve/integrate/matrix/units | Heavy dependency stack (SymPy), no small-model focus |
| [`math-mcp`](https://github.com/AbderY/math-mcp) | SymPy + numeric eval MCP tools | Library-shaped tool surface for capable models; not designed for 1–8B failures |

## Literature grounding

- **PAL (Gao et al., 2023)**: program-aided execution beats CoT on GSM8K (72.0 vs 65.6 with Codex), but a *calculator-only* ablation gave only +2.3 pp (Codex) / +1.7 pp (PaLM-540B) — arithmetic execution alone is not the whole problem; setup errors dominate. Our benchmark must report where errors live.
- **Token-boundary arithmetic errors in small LMs**: chunked digit tokenization hurts carry-heavy multi-digit ops (OLMo-2-1B: add_3x3 24.2% vs Qwen2.5-0.5B 89.1% in one study); rounding/formatting exactness matters because small models cannot self-correct reliably.

## The remaining gap pycalc-pro 3.0.0 targets

1. **Small-model-first interface** (≤8B): forgiving parser for LLM-shaped math, typed errors with hints designed for one-retry repair, bounded short outputs, text-protocol fallback when the chat template has no tool calling.
2. **Published small-model benchmark** (paired base vs +calc, CIs, failure taxonomy) — none of the tools above publish this.
3. **Stdlib-only flat core** (no NumPy/SciPy/SymPy/SymPy-MCP stack) so it drops into local 1–3B setups in milliseconds.

If the Phase 4 benchmark fails to show a measured lift, we do not claim one; the value is then exactness + verification only, and the roadmap says so.
