# Recommendation: do we need an LLM to route support tickets?

**Short answer: no, not as the main router. Once you have a few hundred labelled tickets, a small embedding model with logistic regression routes more accurately than the LLM, about 14,000 times cheaper, and over 400 times faster. Use the LLM only for the day you have no labels, and as a second opinion on a few percent of uncertain tickets.**

Test: BANKING77 (official test split), 9 routing queues. All numbers are queue accuracy with 95% intervals, from `results/summary_*.json`. LLM numbers were run through the Claude Code CLI, cost is the API-list-price equivalent it reports, so a direct API call would cost somewhat less.

| System | Accuracy, 400 tickets | Accuracy, all 3,080 | Cost per 10,000 tickets | p50 latency |
|---|---|---|---|---|
| Keyword rules | 61.0% (56.2-65.8) | 59.9% (58.2-61.8) | about $0 | 0.1 ms |
| TF-IDF + LR | 96.5% (94.5-98.3) | 95.2% (94.4-95.9) | $0.0003 | 0.4 ms |
| **MiniLM embeddings + LR** | **97.0% (95.3-98.5)** | **96.9% (96.2-97.4)** | $0.0021 | 6.9 ms |
| LLM few-shot (Haiku) | 85.5% (81.8-88.8) | not run | $1.60 | 2.8 s |
| LLM zero-shot (Sonnet) | 91.8% (89.0-94.3) | not run | $29.44 | 2.9 s |

On the same 400 tickets Sonnet is 5.3 points below MiniLM (paired 95% interval 2.8 to 8.0 points). The classic result on 400 tickets matches the full-test result, so the 400 is a fair sample.

## What to ship

| Your situation | Ship | Why |
|---|---|---|
| No labelled tickets yet | LLM zero-shot (Sonnet) with queue descriptions | 91.8% with no labels. Cost is $29 per 10,000 tickets, about $2,900 per million. |
| About 400 labelled tickets (5 per intent) | MiniLM + LR | 90.5% on the full test, level with the zero-shot LLM and nearly free to run. |
| 800 or more labelled tickets (10 per intent) | MiniLM + LR | 93.2%, already above the LLM. 50 per intent gives 96.1%, all 130 give 96.9%. |
| Any volume, labels available | MiniLM + LR, with the LLM checking tickets below 0.5 confidence | See below. |

TF-IDF is the cheaper fallback if you cannot run an embedding model, but it needs far more labels: 83.9% at 10 per intent against 93.2% for MiniLM.

## Volume

At 10,000 tickets a month the LLM bill is about $29, which no one will notice. At 1,000,000 a month it is about $2,900. Volume alone does not decide it. Accuracy does, and the classic model wins at every volume once labels exist. Volume matters for latency (a 2.9 s p50 is too slow for live chat) and for the bill only in the no-label phase.

## Hybrid

Send a ticket to the LLM only when MiniLM's top-queue confidence is below a threshold (fixed in advance):

| Threshold | Share sent to LLM | Accuracy (95% interval) | Cost per 10,000 |
|---|---|---|---|
| never | 0% | 97.0% (95.3-98.5) | $0.0021 |
| 0.5 | 2.2% | 97.5% (96.0-99.0) | $0.66 |
| 0.7 | 9.8% | 96.0% (94.0-97.8) | $2.87 |
| 0.9 | 20.7% | 95.0% (92.7-97.0) | $6.11 |
| always | 100% | 91.8% (89.0-94.3) | $29.44 |

The gain at 0.5 is half a point and sits inside the noise, so it is not proven. The useful finding is the shape: sending more tickets to the LLM makes accuracy worse, because the LLM is less accurate than MiniLM on the tickets MiniLM is fairly sure about. Keep the hybrid only if you want the LLM as a safety net on the few percent the model finds hard.

## Honest limits

- One dataset (banking, English, short messages) and one hand-made queue mapping. The LLM was asked to guess my queue boundaries, which favours a model trained on them. Its misses were concentrated in a few intents (card wallets, ordering a card, bank-transfer top ups).
- One prompt each for the LLMs, not tuned. A better prompt might close part of the gap. This was not tested.
- Real tickets are longer, messier and drift over time. Expect lower accuracy than a clean benchmark and plan for monitoring and a weekly relabel sample.
- LLM latency includes Claude Code CLI start-up, so a direct API call would be faster. It would still be slower than a local model by two orders of magnitude.
