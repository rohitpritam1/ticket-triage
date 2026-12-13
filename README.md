# Do we need an LLM to route support tickets?

**On this benchmark, a small embedding model with logistic regression routes 97.0% of tickets to the right queue. The best LLM setup gets 91.8%, costs about 14,000 times more per ticket and is over 400 times slower.**

**Personal demonstration project.** Public data only.

## The decision

A head of support wants incoming tickets sent to the right team. The choice is between a classic model trained on past tickets and an LLM that reads each ticket. The LLM needs no labelled data but costs money and time on every ticket. This project measures accuracy, cost and latency side by side, and writes the answer a division lead needs in one page: [docs/RECOMMENDATION.md](docs/RECOMMENDATION.md).

## Data

- BANKING77 (PolyAI, CC BY 4.0): online banking customer queries, 77 intents. Official split: 10,003 train, 3,080 test (40 per intent). Downloaded from the dataset authors' GitHub repository by `triage/data.py`.
- A row is one customer message and its intent.
- Routing goes to teams, so the 77 intents are mapped by hand to 9 queues (for example `security_fraud`, `top_ups`, `transfers`). The mapping is in [eval/QUEUE_MAPPING.md](eval/QUEUE_MAPPING.md).

## Approach

Protocol first: [eval/PROTOCOL.md](eval/PROTOCOL.md) fixed the split, the 400-ticket sample, the systems and the hybrid thresholds before any model ran.

- **Primary metric:** queue accuracy, with queue macro-F1 next to it. Intent accuracy is secondary and only exists for systems that predict intents.
- **Test sets:** the full 3,080 test tickets (classic systems) and one seeded sample of 400, stratified by intent, which every system is scored on. The LLMs ran only on the 400, to control cost.
- **Systems:** keyword rules (what a team writes first), TF-IDF + logistic regression, MiniLM sentence embeddings + logistic regression, Sonnet zero-shot with queue descriptions, Haiku few-shot (4 training examples per queue), and a hybrid that asks the LLM only when the classic model is unsure.
- **Why not fine-tune a transformer or tune prompts:** the question is whether the cheap thing is enough. Logistic regression on frozen embeddings is the honest "classic" option a small team would ship.

## Results

All numbers are from `results/summary_20261213_062008.json`. Intervals are 95% bootstrap intervals.

| System | Queue accuracy, 400 tickets | Queue macro-F1, 400 | Queue accuracy, all 3,080 | Intent accuracy, 400 | Cost per 10,000 tickets | p50 latency |
|---|---|---|---|---|---|---|
| Keyword rules (baseline) | 61.0% (56.2-65.8) | 0.627 | 59.9% (58.2-61.8) | n/a | about $0 | 0.1 ms |
| TF-IDF + LR | 96.5% (94.5-98.3) | 0.966 | 95.2% (94.4-95.9) | 89.8% | $0.0003 | 0.4 ms |
| MiniLM + LR | 97.0% (95.3-98.5) | 0.971 | 96.9% (96.2-97.4) | 93.3% | $0.0021 | 6.9 ms |
| LLM few-shot (Haiku) | 85.5% (81.8-88.8) | 0.856 | not run | n/a | $1.60 | 2.8 s |
| LLM zero-shot (Sonnet) | 91.8% (89.0-94.3) | 0.923 | not run | n/a | $29.44 | 2.9 s |

- Paired on the same 400 tickets, Sonnet is 5.3 points below MiniLM (95% interval 2.8 to 8.0).
- Classic models score the same on the 400 as on the full test set, within their intervals, so the sample is representative.
- **Learning curve** (`docs/learning_curve.png`): with 5 labelled examples per intent MiniLM + LR reaches 90.5%, close to the zero-shot LLM, and with 10 per intent 93.2%, above it. TF-IDF needs about 50 per intent to pass the LLM (93.0%). With no labels at all, the LLM is the only option.
- **Hybrid** (`docs/hybrid_tradeoff.png`): sending the 2.2% least certain tickets to Sonnet gives 97.5% (96.0-99.0), within noise of MiniLM alone. Sending more makes it worse. The table is in the recommendation.

![Accuracy against cost](docs/accuracy_vs_cost.png)
![Confusion matrix](docs/confusion_matrix.png)
![Hybrid trade-off](docs/hybrid_tradeoff.png)
![Learning curve](docs/learning_curve.png)

Cost and latency notes: LLM runs went through the Claude Code CLI. Cost is the API-list-price equivalent it reports and includes about 650 tokens of CLI overhead per call, so it is an upper bound for a direct API call. LLM latency is wall time of one CLI call (up to 3 ran in parallel). Classic cost assumes $0.10 per vCPU-hour, which is an assumption.

## What I would do in production

- **Ship** MiniLM + LR with a confidence threshold. Low-confidence tickets go to a human triager (or the LLM) and their answers become new labels.
- **Monitor** weekly: queue mix, share of low-confidence tickets, and accuracy on a small random sample that a person relabels. Alert on drift in either.
- **Retrain** monthly or when the relabel sample shows a drop. Training takes minutes on a laptop.
- **Failure modes:** new product lines the training data never saw (confidence drops, tickets fall to the triager), queue changes (the mapping is a file, and a change means relabelling and retraining), messy real tickets longer than these.
- **Owners:** the support operations lead owns the queue definitions, the data science team owns the model and the monitoring.

## Honest limits

- One dataset: short, clean, English banking messages. Real tickets are messier, so expect lower numbers.
- The queue mapping is my judgement. A model trained on it learns my boundaries, and a zero-shot LLM has to guess them. That favours the classic models.
- One prompt per LLM, not tuned. A better prompt could narrow the gap. I did not test it.
- The LLMs were scored on 400 tickets only. The intervals are wider than for the classic models on 3,080.
- The hybrid gain at threshold 0.5 is not statistically separable from MiniLM alone.
- A first LLM attempt passed the system prompt on the command line in a way that can be mangled on Windows. It was discarded and everything was rerun with a prompt file (see the end of `eval/PROTOCOL.md`).

## How to run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m triage.run --backend api          # needs ANTHROPIC_API_KEY in the environment
python -m triage.run --backend claude-cli   # uses the Claude Code command line tool, no key
python -m pytest tests
```

`python -m triage.run` fits the classic models, runs the learning curve, runs both LLM systems and writes the summary and charts. Every step writes a new timestamped file in `results/` and LLM answers are cached in `.cache/llm`, so reruns are free.

Runtime on this PC (CPU only): about 7 minutes for the classic models, about 7 minutes for each LLM system, a few minutes for the learning curve.
API-equivalent cost of the final runs: $1.24 (Sonnet $1.18, Haiku $0.06). The discarded first attempt cost about $1.02 more. The cap was $4.

Data: BANKING77, Casanueva et al. 2020, CC BY 4.0.
