# PyCalc Pro 3.0.0 — small-model benchmark results (Phase 4)

Local host: NVIDIA GTX 1650 Ti (4 GB VRAM). Decoding temperature 0.0 (greedy), served by `llama-server`
(`--reasoning off`, ctx 2048). Task set: `bench/data/tasks.json`, 100 deterministic tasks (seed 20261230):
25 multi-digit arithmetic, 20 decimal/percent, 15 units, 14 physics, 26 word problems.
Tool arm: one OpenAI-style function `calc` (`pycalc_protocol.openai_tools()`), max 1 retry after a rejected call,
final answer requested as a bare number. Base arm: no tools, same question, one reply.

## Cross-model summary (n = 100 tasks each)

| Model | Base acc | +pycalc acc | Delta [95% CI] | Tool wins / losses | Valid call | First-try | Retried | Out tok base → tool |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Huihui-Qwen3.5-2B-abliterated (Q5_K_M) | 51% | **90%** | +39 pp [+27.0, +51.0] | 44 / 5 | 92% | 85% | 15 | 5.9 → 63.8 |
| Qwen2.5-1.5B-Instruct (Q4_K_M) | 60% | **88%** | +28 pp [+16.0, +40.0] | 37 / 9 | 89% | 89% | 1 | 5.7 → 42.9 |
| Spark-X2.5-4B-abliterated (Q4_K_S, 2.26 GiB) | 48% | **93%** | +45 pp [+34.0, +56.0] | 48 / 3 | 87% | 86% | 2 | 8.1 → 39.6 |

## Per-category accuracy (base → +pycalc)

| Model | arithmetic | decimal_percent | units | physics | word |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Huihui-Qwen3.5-2B-abliterated | 5/25 → 25/25 | 14/20 → 20/20 | 9/15 → 10/15 | 10/14 → 12/14 | 13/26 → 23/26 |
| Qwen2.5-1.5B-Instruct | 8/25 → 22/25 | 15/20 → 20/20 | 10/15 → 12/15 | 9/14 → 11/14 | 18/26 → 23/26 |
| Spark-X2.5-4B-abliterated | 11/25 → 25/25 | 9/20 → 20/20 | 9/15 → 11/15 | 7/14 → 13/14 | 12/26 → 24/26 |

## Reading / gates

- **Accuracy lift:** every tested model gains on a paired 100-item set; tool wins 22–45 items per model, base wins 1–5 (bootstrap CIs exclude 0). Main source: exact multi-digit/decimal arithmetic (base models collapse there, tool arm reaches 25/25 or 20/25).
- **Phase 3 valid-call gate (≥90% with ≤1 retry):** 2B model 92% passes; Qwen2.5-1.5B 89% and Spark-4B 87% miss it. Spark-4B's misses are mostly the model *skipping the tool* on word problems and answering correctly on its own (word valid 15/26, acc 24/26). That is a model behavior issue, not a protocol failure, and is listed as an open interface issue rather than hidden.
- **Output bound:** tool arm averages 40–64 completion tokens per item (base 6–8); max 135.
- **Harness honesty notes:** one earlier variant with an expanded system prompt listing every op dropped valid calls to 88% on the 2B model and was reverted. Scoring strips unit exponents (`m^3`), normalizes `× 10^-n`, accepts exact fractions (`250/9`) and checks last number after `=`; gold generated with Python `Fraction`/`Decimal`, independent of pycalc-pro.

## Reproduce

```bash
llama-server -m <model.gguf> --port 18080 -ngl 99 -c 2048 --reasoning off
python3 bench/make_tasks.py
python3 bench/run.py --arm base --out bench/results/<name>-base.jsonl
python3 bench/run.py --arm tool --out bench/results/<name>-tool.jsonl
python3 bench/run.py --summarize bench/results/<name>-base.jsonl bench/results/<name>-tool.jsonl
```

Raw per-item records: `bench/results/{base,tool}.jsonl` (Huihui-Qwen3.5-2B), `qwen15-{base,tool}.jsonl`, `spark-{base,tool}.jsonl`.

Scope limits: 3 models (2B, 1.5B, 4B), one task set, one seed, greedy decoding, no confidence intervals on per-category cells. Not a generalization claim.
