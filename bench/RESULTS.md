# PyCalc Pro 3.0.0 — small-model benchmark results (Phase 4 gate)

Run: 2026-12-30, local host (NVIDIA GTX 1650 Ti, 4 GB VRAM).
Model: `Huihui-Qwen3.5-2B-abliterated.Q5_K_M.gguf` (2B, Q5_K_M) served by `llama-server` (`--reasoning off`, `-ngl 99`, ctx 2048).
Harness: `bench/run.py` on `bench/data/tasks.json` (100 deterministic tasks: 25 arithmetic, 20 decimal/percent, 15 units, 14 physics, 26 word problems).
Decoding: temperature 0.0 (greedy). Tool arm exposes one function `calc` via OpenAI-compatible `tools` (`pycalc_protocol.openai_tools()`), up to 1 retry after a rejected call; base arm has no tools and answers in one message.

## Headline (n = 100)

| Arm | Accuracy | Avg completion tokens | Valid tool call | First-try valid | Items retried |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Base (no tools) | **51%** | 5.9 | — | — | — |
| Base + pycalc-pro `calc` tool | **90%** | 63.8 | 92% (92/100) | 85% | 15 |

Paired accuracy delta: **+39 pp** (bootstrap 95% CI +27.0 to +51.0 pp, 5000 resamples). Discordant pairs: tool wins 44, base wins 5.

## Per category

| Category | n | Base acc | Tool acc | Valid tool call |
| :--- | :--- | :--- | :--- | :--- |
| arithmetic | 25 | 5/25 | 25/25 | 25/25 |
| decimal_percent | 20 | 14/20 | 20/20 | 20/20 |
| units | 15 | 9/15 | 10/15 | 11/15 |
| physics | 14 | 10/14 | 12/14 | 12/14 |
| word | 26 | 13/26 | 23/26 | 24/26 |

## Phase 3 gate check

- Valid tool calls with ≤1 retry: **92%** (gate ≥90%) — PASS.
- Every rejection returned a typed error + hint from `pycalc_protocol.handle()`; 15 items used the retry budget.
- Output bounded: tool arm average 63.8 completion tokens, max 135 (score prompt asks for only the final number; `max_tokens=192`).
- Integration notes: a longer system prompt listing every op was tried and measured first (valid_call 88%, acc 84%) and reverted; arithmetic/percent/word tasks pass through `op=eval`, units still fail mainly when the model insists on `eval` with a conversion phrase (4/5 unit misses are invalid calls or wrong op, not engine errors).

## Harness scoring notes

- Final answer extraction takes the last numeric value after the last `=`; strips unit exponents (`m^3`) and converts `× 10^-n` to e-notation; exact fraction answers (`250/9`) are compared as floats with rel_tol 1e-5.
- Deterministic task generator seed 20261230 (`bench/make_tasks.py`). Raw per-item records: `bench/results/base.jsonl`, `bench/results/tool.jsonl`.
- Reproduce: start `llama-server -m <model> --port 18080 -ngl 99 -c 2048 --reasoning off`, then `python3 bench/run.py --arm base` and `--arm tool`.

## Honest reading

On this 100-item set a 2B model goes from about half correct to 90% with the tool, driven almost entirely by exactness on big-integer and decimal arithmetic (5/25 → 25/25 and 14/20 → 20/20). Units and physics remain the weak spots because the model mis-picks the op; the calculator itself is not wrong when called correctly. This is a Dev-set signal, not a generalization claim: one model, one seed, 100 items.
