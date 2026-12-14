# Evaluation protocol

Written 2026-12-13 05:50 (local time, file time 05:50:36), before any model was fitted or any LLM call was made. That time is the file's own timestamp and my statement. The public git history starts at publication, so it cannot prove the order. Changes after that time are listed at the bottom.

## Question

Can a division route support tickets to the right team with a cheap classic model, or does it need an LLM? Decided on accuracy, cost and latency.

## Data

- BANKING77 (PolyAI, CC BY 4.0). 10,003 training queries, 3,080 test queries, 77 intents. The official split is used as it comes. The test set has 40 queries per intent.
- Routing is to teams, not intents. The 77 intents are mapped by hand to 9 queues. The mapping is in `eval/queue_mapping.json` and explained in `eval/QUEUE_MAPPING.md`. It was written from the intent names alone, before any model output was seen. It was frozen on 2026-12-13 and changed once on 2026-12-14 (v2), see the end of this file.
- Primary metric: **queue accuracy**. Also reported: queue macro-F1 (primary companion), intent accuracy (secondary, only for systems that predict intents).

## Test sets

- **Full test:** all 3,080 test queries. Classic systems only.
- **Sample-400:** a seeded sample of 400 test queries, stratified by intent (5 per intent, plus 1 extra for 15 randomly chosen intents). Seed 20261213. Every system is scored on it, so the comparison is like for like.
- The test set is never used for fitting, for choosing hyperparameters, for choosing few-shot examples or for writing prompts.

## Systems

| id | System | Fitted on |
|---|---|---|
| keyword_rules | Hand-written keyword rules per queue (`triage/rules.py`), written from the queue descriptions and a look at the training set only | none |
| tfidf_lr | TF-IDF (word 1-2 grams) + logistic regression over the 77 intents, queue probability = sum of its intents' probabilities | train |
| minilm_lr | `all-MiniLM-L6-v2` sentence embeddings + logistic regression, same queue aggregation | train |
| llm_zeroshot_sonnet | Claude Sonnet, queue descriptions only, no examples | none |
| llm_fewshot_haiku | Claude Haiku, queue descriptions plus 4 training examples per queue (36 total, seeded draw from train) | none |
| hybrid | A classic model first. Tickets whose top-queue probability is below a threshold go to an LLM, the rest keep the classic answer | train |

- Logistic regression regularisation C is chosen by 5-fold cross-validation on the training set only, from {1, 3, 10, 30, 100}.
- Hybrid thresholds are fixed now: 0.3, 0.5, 0.7, 0.9. The full curve (every threshold) is also drawn. Hybrid answers are replayed from the LLM answers already collected on sample-400, so the hybrid adds no LLM calls.
- The LLM returns a queue only. It is not asked for an intent, so intent accuracy is "not measured" for the LLM systems and the keyword rules.

## Metrics

- Queue accuracy and queue macro-F1 with 95% bootstrap confidence intervals (2,000 resamples, percentile). Paired bootstrap for differences between systems on the same rows.
- Confusion matrix for the system chosen in the recommendation.
- Cost per 10,000 tickets. LLM: mean cost per call times 10,000, as reported by the Claude Code CLI at API list price. A second figure removes the fixed CLI overhead (measured from a near-empty call per model). Classic: measured CPU seconds per ticket times an assumed $0.10 per vCPU-hour (an assumption, stated as one).
- Latency: p50 and p95 per ticket, one ticket at a time. Classic is measured in-process on this PC. LLM is wall time of one CLI call, so it includes CLI start-up and is higher than a direct API call would be. Up to 3 LLM calls ran in parallel.
- Hybrid: share of tickets sent to the LLM against accuracy.
- Learning curve: logistic regression (TF-IDF and MiniLM) trained on 1, 5, 10, 20, 50 and all examples per intent, 5 random draws each, tested on the full test set. Compared with LLM zero-shot, which needs no labels.

## Rules for reruns

- Every run is written to `results/` with a timestamp and is never overwritten.
- The LLM responses are cached on disk, so a rerun costs nothing.
- Spending cap: USD 4 API-equivalent in total.

## Changes after this was written

- 2026-12-13, before the final LLM runs: the first LLM attempt (a 20-ticket pilot per model, then about 360 Sonnet calls) passed the multi-line system prompt as a command-line argument, which can be mangled on Windows. Those runs were stopped. Their cache and pilot files are kept in `.cache/llm_discarded_multiline_system_prompt/` and `results/_discarded_multiline_system_prompt/` and none of their numbers are used. The final runs pass the system prompt through `--system-prompt-file` and the ticket through stdin, and were all made fresh. The discarded attempt cost about USD 1.02 and counts against the cap.
- The planned "cost excluding CLI overhead" figure was dropped. The near-empty overhead call was served from the CLI's prompt cache, so it understated the overhead. LLM cost is reported as measured, which is usually above a direct API call because it includes about 650 tokens of CLI overhead per call.
- The sample-400 hybrid thresholds and all prompts were used exactly as fixed above. No prompt was changed after seeing results.

### 2026-12-14 changes (made after seeing results, so read them as post-hoc)

- **Queue mapping v2.** An error audit of the Sonnet run found that `apple_pay_or_google_pay` (mapped to `card_usage_issues`) caused 6 of its 33 errors. The training messages for that intent are mostly about topping up (see `eval/QUEUE_MAPPING.md`), so the intent moved to `top_ups`. Every system was re-scored against v2. The 2026-12-13 results files are untouched and carry v1 scores. The queue descriptions the LLMs read were not edited, so the Sonnet answers (cached replies, queue names only) stay valid and Sonnet was not re-run. Classic models, the learning curve and the Haiku few-shot run were re-run because their inputs depend on the mapping.
- **Three extra systems**, added because the first design tested the LLM only in its weakest set-up: Haiku zero-shot (same prompt as Sonnet, isolates model size from prompt type), Haiku with the 5 nearest labelled training tickets in each prompt (retrieval few-shot, the set-up a team with labels would build), and MiniLM + LR trained on the 9 queue labels only (no 77-intent supervision). No prompt was changed after seeing results. Sonnet with retrieval few-shot was not run because it would have cost about USD 1.2 and the cap for the fixes was USD 1.5.
- **Cost basis.** The CLI cost includes CLI overhead and is usually above a direct API call. `results/cost_basis_*.json` re-prices each run from its token counts at API list prices, with and without prompt caching. The headline cost ratio is stated as a range from it.
- **Model ids.** Resolved model ids were not recorded on 2026-12-13. They are recorded from now on, and `results/model_ids_20261214.json` shows what the aliases `sonnet` and `haiku` resolved to on 2026-12-14 (`claude-sonnet-5-5`, `claude-haiku-5-5`). Whether they resolved the same on 2026-12-13 is likely but not recorded.
- The API backend priced Haiku at Sonnet rates. Fixed, with a test. No published result used the API backend.
- Latency of the v2 Haiku runs was measured while other jobs shared this PC, so it is higher than the 2026-12-13 runs and not comparable. Those latencies are marked with an asterisk in the tables. The Sonnet latency is from the 2026-12-13 run.
