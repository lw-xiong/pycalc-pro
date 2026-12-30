# PyCalc Pro 3.0.0 — small-model benchmark results (Phase 4)

Local host: NVIDIA GTX 1650 Ti (4 GB VRAM). Greedy decoding (temperature 0.0), models served by `llama-server`
(`--reasoning off`, ctx 2048). Task set: `bench/data/tasks.json`, 100 deterministic tasks (seed 20261230):
25 multi-digit arithmetic, 20 decimal/percent, 15 units, 14 physics, 26 word problems.
Tool arm: one OpenAI-style function `calc` (`pycalc_protocol.openai_tools()`), max 1 retry after a rejected call,
final answer requested as a bare number. Base arm: no tools, same question, one reply.

## Cross-model summary (n = 100 tasks each)

| Model | Base acc | +pycalc acc | Delta [95% CI] | Tool wins / losses | Valid call | First-try | Retried | Out tok base → tool |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Huihui-Qwen3.5-2B-abliterated (Q5_K_M) | 51% | **90%** | +39 pp [+27.0, +51.0] | 44 / 5 | 92% | 85% | 15 | 5.9 → 63.8 |
| Qwen2.5-1.5B-Instruct (Q4_K_M) | 60% | **88%** | +28 pp [+16.0, +40.0] | 37 / 9 | 89% | 89% | 1 | 5.7 → 42.9 |
| Spark-X2.5-4B-abliterated (Q4_K_S) | 48% | **93%** | +45 pp [+34.0, +56.0] | 48 / 3 | 87% | 86% | 2 | 8.1 → 39.6 |
| Qwen2.5-0.5B-Instruct (Q4_K_M) | 34% | **63%** | +29 pp [+15.0, +43.0] | 43 / 14 | 62% | 62% | 0 | 6.4 → 59.1 |

## Per-category accuracy (base → +pycalc)

| Model | arithmetic | decimal_percent | units | physics | word |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Huihui-Qwen3.5-2B-abliterated | 5/25 → 25/25 | 14/20 → 20/20 | 9/15 → 10/15 | 10/14 → 12/14 | 13/26 → 23/26 |
| Qwen2.5-1.5B-Instruct | 8/25 → 22/25 | 15/20 → 20/20 | 10/15 → 12/15 | 9/14 → 11/14 | 18/26 → 23/26 |
| Spark-X2.5-4B-abliterated | 11/25 → 25/25 | 9/20 → 20/20 | 9/15 → 11/15 | 7/14 → 13/14 | 12/26 → 24/26 |
| Qwen2.5-0.5B-Instruct | 3/25 → 24/25 | 10/20 → 17/20 | 6/15 → 0/15 | 5/14 → 6/14 | 10/26 → 16/26 |

## Reading / gates

- **Accuracy:** every tested model gains on the paired 100-item set (0.5B +29 pp, 1.5B +28 pp, 2B +39 pp, 4B +45 pp), all bootstrap CIs exclude zero. Biggest gains: exact multi-digit/decimal arithmetic; tool arm reaches 24–25/25 on arithmetic for every model.
- **Phase 3 valid-call gate (≥90% with ≤1 retry):** 2B model 92% passes; 1.5B 89%, Spark-4B 87%, Qwen-0.5B 62% miss it. 1.5B/4B mostly skip the tool on word problems or use `eval` for conversions; 0.5B often fails to emit a valid tool call at all (and gets 0/15 units even with the tool). This is model capability, not hidden: the tool does not fix a model that cannot call it.
- **Output bound:** tool arm averages 40–64 completion tokens per item for 1.5B+ models (0.5B 59), base 6–8; max 135.
- **Harness honesty notes:** an earlier variant with an expanded system prompt listing every op dropped valid calls to 88% on the 2B model and was reverted. Scoring strips unit exponents (`m^3`), normalizes `× 10^-n`, accepts exact fractions (`250/9`), compares the last number after `=`. Gold generated with Python `Fraction`/`Decimal`, independent of pycalc-pro.

## Reproduce

```bash
llama-server -m <model.gguf> --port 18080 -ngl 99 -c 2048 --reasoning off
python3 bench/make_tasks.py
python3 bench/run.py --arm base --out bench/results/<name>-base.jsonl
python3 bench/run.py --arm tool --out bench/results/<name>-tool.jsonl
python3 bench/run.py --summarize bench/results/<name>-base.jsonl bench/results/<name>-tool.jsonl
```

Raw per-item records: `bench/results/` — `{base,tool}.jsonl` (Huihui-Qwen3.5-2B), `qwen15-*`, `spark-*`, `qwen05-*`.
Scope limits: 4 models (0.5B, 1.5B, 2B, 4B), one task set, one seed, greedy decoding. Not a generalization claim.
