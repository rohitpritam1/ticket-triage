# Do we need an LLM to route support tickets?

**On this benchmark, a small embedding model with logistic regression, trained on all 10,003 training tickets with their 77 intent labels, routes 97.0% of tickets to the right queue. Trained on the 9 queue labels only it gets 94.3%, level with Sonnet. An LLM with no examples (Sonnet) gets 93.3%, at roughly 2,000 to 12,000 times the cost per ticket depending on how it is called, and about two orders of magnitude slower (2.9 s per call through the CLI, which includes start-up, against 6.3 ms in process). An LLM that is shown labelled tickets (Haiku with the 5 most similar) catches up to 96.8%, at roughly 140 to 750 times the cost.**

**Personal demonstration project.** Public data only.

## The decision

A head of support wants incoming tickets sent to the right team. The choice is between a classic model trained on past tickets and an LLM that reads each ticket. The LLM needs no labelled data but costs money and time on every ticket. This project measures accuracy, cost and latency side by side, and writes the answer a division lead needs in one page: [docs/RECOMMENDATION.md](docs/RECOMMENDATION.md).

## Recommendation

- **Ship** the embedding model with logistic regression (MiniLM + LR) and a confidence threshold. Right queue on 97.0% of the 400-ticket sample and 96.9% of all 3,080 test tickets.
- **Cost:** about $0.0024 per 10,000 tickets in CPU time (an assumed $0.10 per vCPU-hour). Sonnet with no examples costs $29.44 per 10,000 as measured through the CLI, and an estimated $4.78 to $18.13 on a direct API call (`results/cost_basis_20261214_061209.json`). At 1,000,000 tickets a month that is about $480 to $1,800 (estimate) or $2,900 (as measured).
- **Use the LLM only when you have no labels.** Sonnet zero-shot is the answer for the first days. With intent-level labels, about 10 per intent (770 in total) puts MiniLM + LR level with it, and 20 per intent puts it ahead. If you only have queue labels, MiniLM + LR is level with Sonnet even with all 10,003 tickets (94.3%), and there is no learning curve for that case, so how many labels it needs is not known.
- **Revisit** if the queue list changes, if real tickets turn out much longer or messier than these, or if you cannot host an embedding model. In that case an LLM with retrieved labelled examples is the fallback (96.8% in this test), though finding the similar tickets still needs an embedding step. A Sonnet version of that set-up was not tested.

## Data

- BANKING77 (PolyAI, CC BY 4.0): online banking customer queries, 77 intents. Official split: 10,003 train, 3,080 test (40 per intent). Downloaded from the dataset authors' GitHub repository by `triage/data.py`, which checks a SHA-256 of each file.
- A row is one customer message and its intent.
- Routing goes to teams, so the 77 intents are mapped by hand to 9 queues (for example `security_fraud`, `top_ups`, `transfers`). The mapping is in [eval/QUEUE_MAPPING.md](eval/QUEUE_MAPPING.md). It is version v2: one intent was moved on 2026-12-14 after an error audit (see below).

## Approach

Protocol first: [eval/PROTOCOL.md](eval/PROTOCOL.md) fixed the split, the 400-ticket sample, the first five systems and the hybrid thresholds before any model ran. The file carries its own timestamp. The public git history starts at publication, so it does not prove the order. A section at the end lists the changes made afterwards, including three added systems.

- **Primary metric:** queue accuracy, with queue macro-F1 next to it. Intent accuracy is secondary and only exists for systems that predict intents.
- **Test sets:** the full 3,080 test tickets (classic systems) and one seeded sample of 400, stratified by intent, which every system is scored on. The LLMs ran only on the 400, to control cost.
- **Systems:** keyword rules (what a team writes first), TF-IDF + logistic regression, MiniLM sentence embeddings + logistic regression (both fitted on the 77 intents), the same MiniLM model fitted on the 9 queue labels only, Sonnet zero-shot with queue descriptions, Haiku zero-shot, Haiku few-shot (4 random training examples per queue), Haiku with the 5 most similar labelled training tickets in each prompt, and a hybrid that asks the LLM only when the classic model is unsure.
- **Why not fine-tune a transformer or tune prompts:** the question is whether the cheap thing is enough. Logistic regression on frozen embeddings is the honest "classic" option a small team would ship.

## Results

All numbers are from `results/summary_20261214_061300.json` (queue mapping v2). Intervals are 95% bootstrap intervals.

| System | Queue accuracy, 400 tickets | Queue macro-F1, 400 | Queue accuracy, all 3,080 | Intent accuracy, 400 | Cost per 10,000 tickets | p50 latency |
|---|---|---|---|---|---|---|
| Keyword rules (baseline) | 60.8% (55.8-65.5) | 0.625 | 59.4% (57.7-61.1) | n/a | about $0 | 0.06 ms |
| TF-IDF + LR | 96.8% (95.0-98.2) | 0.968 | 95.2% (94.5-96.0) | 89.8% | $0.0002 | 0.3 ms |
| MiniLM + LR | 97.0% (95.2-98.5) | 0.971 | 96.9% (96.2-97.4) | 93.3% | $0.0024 | 6.3 ms |
| MiniLM + LR, queue labels only | 94.3% (92.0-96.5) | 0.941 | 94.4% (93.6-95.2) | n/a | $0.0026 | 7.2 ms |
| LLM zero-shot (Sonnet) | 93.3% (90.8-95.5) | 0.936 | not run | n/a | $29.44 | 2.9 s |
| LLM zero-shot (Haiku) | 85.5% (82.0-89.0) | 0.855 | not run | n/a | $1.50 | 4.3 s* |
| LLM few-shot, 4 random per queue (Haiku) | 86.0% (82.5-89.2) | 0.861 | not run | n/a | $1.58 | 4.9 s* |
| LLM + 5 nearest labelled tickets (Haiku) | 96.8% (95.0-98.2) | 0.969 | not run | n/a | $1.83 | 3.7 s* |

LLM cost is as measured through the Claude Code CLI (it includes CLI overhead, see below). \*The Haiku v2 runs shared this PC with other jobs, so their latency is higher than a quiet run and not comparable with the Sonnet figure.

- Paired on the same 400 tickets, Sonnet zero-shot is 3.8 points below MiniLM + LR (95% interval 1.5 to 6.0) and 1.0 point below MiniLM trained on queue labels only (interval from 4.0 points below to 1.8 above, so not separable).
- Haiku with 5 nearest labelled tickets is level with MiniLM + LR (difference -0.3 points, interval -1.8 to 1.2) and 2.5 points above MiniLM trained on queue labels only (interval 0.5 to 4.5).
- Haiku with and without 4 random examples is the same within noise (86.0% against 85.5%). Examples help when they are the right ones.
- Classic models score the same on the 400 as on the full test set, within their intervals, so the sample is representative.
- **Learning curve** (`docs/learning_curve.png`, full test set, 5 random draws per point, C fixed from full-data cross-validation): MiniLM + LR with 5 labelled examples per intent reaches 90.8%, below zero-shot Sonnet. With 10 per intent it reaches 93.4%, level with it, and with 20 per intent 94.6%, above it. TF-IDF needs about 50 per intent (93.1%). The curve is scored on 3,080 tickets and the Sonnet line on 400, so read the crossing as approximate. With no labels at all, the LLM is the only option.
- **Hybrid** (`docs/hybrid_tradeoff.png`): sending the 2.3% least certain tickets to Sonnet gives 97.5% (96.0-99.0), within noise of MiniLM alone. Sending more makes it worse (9.8% sent: 96.0%, 20.8% sent: 95.3%, all: 93.3%). The table is in the recommendation.

![Accuracy against cost](docs/accuracy_vs_cost.png)
![Confusion matrix](docs/confusion_matrix.png)
![Hybrid trade-off](docs/hybrid_tradeoff.png)
![Learning curve](docs/learning_curve.png)

### How much more does the LLM cost?

The first version of this page said "about 14,000 times". That figure divides the CLI-measured cost by the CPU cost, and the CLI adds about 640 tokens of fixed overhead to every call and bills its cache writes at the 1-hour rate. `triage/cost_basis.py` re-prices each run from its recorded token counts at API list prices (`results/cost_basis_20261214_061209.json`). The split between system prompt and ticket tokens is an estimate.

| System | As measured (CLI) | Direct API, no caching (est.) | Direct API, system prompt cached (est.) | Times MiniLM + LR's cost, as measured / no cache / cached |
|---|---|---|---|---|
| Sonnet zero-shot | $29.44 | $18.13 | $4.78 | 12,100 / 7,400 / 2,000 |
| Haiku zero-shot | $1.50 | $0.87 | $0.20 | 620 / 360 / 82 |
| Haiku few-shot, 4 random per queue | $1.58 | $2.10 | $0.27 | 650 / 860 / 111 |
| Haiku + 5 nearest labelled tickets | $1.83 | $1.02 | $0.35 | 750 / 420 / 143 |

All per 10,000 tickets. The MiniLM figure ($0.0024) is measured CPU time at an assumed $0.10 per vCPU-hour, so every ratio rests on that assumption. The honest range for Sonnet is about 2,000 to 12,000 times.

### Error audit and a mapping defect

An audit of Sonnet's errors against the message text found that the hand-made queue mapping, not the model, caused some of them (`results/error_analysis_20261214_061210.json`).

- `apple_pay_or_google_pay` had been mapped to `card_usage_issues` from the intent name. 111 of its 126 training messages are about topping up ("How can I top up with Apple Pay?"). It caused 6 of Sonnet's 33 errors on the 400. It now maps to `top_ups` (v2), and every system is re-scored. Sonnet went from 91.8% to 93.3%. The change is documented with a dated note in `eval/QUEUE_MAPPING.md` and `eval/PROTOCOL.md`. It was made after seeing results, so it is post-hoc.
- The 27 remaining Sonnet errors, read by one reader (me): 2 are the model's clear mistakes, 2 are dataset messages that do not match their label, and 23 are boundary cases where a real desk could use either queue (for example a message that asks what a transfer costs, labelled as a top-up fee but routed by Sonnet to fees). That is a judgement, not a measurement. The 93.3% headline counts all 27 as errors.
- The same check was not run on every other intent, so other boundary cases may remain. The queue descriptions the LLMs read were not edited, so they still mention Apple Pay under card usage. The LLM was nudged towards the old label, which makes the re-scored LLM numbers slightly low, not high.

## What I would do in production

- **Ship** MiniLM + LR with a confidence threshold. Low-confidence tickets go to a human triager (or the LLM) and their answers become new labels.
- **Monitor** weekly: queue mix, share of low-confidence tickets, and accuracy on a small random sample that a person relabels. Alert on drift in the queue mix, in the share of low-confidence tickets, or in the relabel accuracy.
- **Retrain** monthly or when the relabel sample shows a drop. Training takes minutes on a laptop.
- **Failure modes:** new product lines the training data never saw (confidence drops, tickets fall to the triager), queue changes (the mapping is a file, and a change means relabelling and retraining), messy real tickets longer than these.
- **Owners:** the support operations lead owns the queue definitions, the data science team owns the model and the monitoring.
- **Not costed here:** a misrouted ticket, and the hours to label 800 tickets. Both are needed for a real business case. The accuracy gap between Sonnet zero-shot and MiniLM + LR (3.8 points) would be 38,000 extra misroutes per million tickets, at an unknown cost each.

## Honest limits

- One dataset: short, clean, English banking messages. Real tickets are messier, so expect lower numbers.
- The queue mapping is my judgement, was corrected once after the first results, and may have other boundary cases. A model trained on it learns my boundaries, and a zero-shot LLM has to guess them. That favours the classic models.
- **The LLM was tested mostly in weak set-ups.** The classic models were fitted on 10,003 tickets with 77-way intent labels, which is finer than the 9 queues. The zero-shot LLMs got no examples. The fairer set-ups were run for Haiku only (4 random examples, and 5 retrieved examples). Sonnet with retrieved examples was not run (about $1.2, over the budget for the fixes), and it would probably score at least as well as Haiku with them. So the LLM side of the comparison is understated. MiniLM trained on queue labels only is the fair classic comparison for a desk that has queue labels and no intent labels: 94.3%, level with Sonnet zero-shot.
- One prompt per LLM, not tuned. A better prompt could narrow the gap.
- The LLMs were scored on 400 tickets only. The intervals are wider than for the classic models on 3,080.
- LLM cost and latency come from the Claude Code CLI. Cost includes about 650 tokens of CLI overhead per call, so it is usually above a direct API call (the uncached Haiku few-shot estimate is the exception). The direct-API figures are estimates built from token counts, with an estimated split of system and ticket tokens.
- The hybrid gain at threshold 0.5 is not statistically separable from MiniLM alone.
- Sonnet zero-shot was run once, under mapping v1, and re-scored under v2 from its saved answers. The Haiku few-shot run was repeated under v2 because its examples depend on the mapping, so its number moved from 85.5% to 86.0% partly from a new draw of examples.
- A first LLM attempt passed the system prompt on the command line in a way that can be mangled on Windows. It was discarded and everything was rerun with a prompt file (see the end of `eval/PROTOCOL.md`).

## How to run

Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests
```

macOS or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
```

Then, on either system:

```
python -m triage.analyze                       # rebuilds the summary and charts from the saved results, no LLM calls, no key needed
python -m triage.run --backend api             # full run, needs ANTHROPIC_API_KEY in the environment
python -m triage.run --backend claude-cli      # full run through the Claude Code command line tool, no key
python -m triage.cost_basis                    # re-prices the LLM runs at API list prices
python -m triage.error_analysis                # error audit and the v1/v2 comparison
```

`python -m triage.run` fits the classic models, runs the learning curve, runs every LLM system and writes the summary and charts. Every step writes a new timestamped file in `results/`. LLM answers are cached in `.cache/llm`, which is not committed, so a fresh clone calls the LLM again. The committed `results/llm_*.json` files hold every answer, so `triage.analyze` needs no calls. The cache key includes the backend, so a cache from one backend does not serve the other. The `api` backend has unit tests for its price table but was not run end to end here (no key on the machine that made the results).

**Models.** Sonnet zero-shot: `claude-sonnet-5-5`. Haiku runs: `claude-haiku-5-5`. The runs used the CLI aliases `sonnet` and `haiku`. The resolved ids are recorded in the 2026-12-14 results files, and in `results/model_ids_20261214.json` for the 2026-12-13 Sonnet run (the alias was checked on the 14th, not on the day of the run).

Python 3.11.9. Runtime on this PC (CPU only): about 7 minutes for the classic models, about 7 minutes for the learning curve, and about 20 to 35 minutes for each LLM system. The Sonnet run used up to 3 calls in parallel, which `triage.run_llm` does not set by default.
API-equivalent cost of all runs behind the published numbers: Sonnet zero-shot $1.18 (run 2026-12-13), Haiku few-shot $0.06 (rerun under v2), Haiku zero-shot $0.06 and Haiku retrieval $0.07, about $1.37 in total. The 2026-12-14 additions cost about $0.20. The discarded first attempt cost about $1.02 more. The cap for the fixes was $1.5.

Data: BANKING77, Casanueva et al. 2020, CC BY 4.0.
