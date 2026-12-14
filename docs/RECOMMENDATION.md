# Recommendation: do we need an LLM to route support tickets?

**Short answer: not as the main router. Once you have about 10 labelled tickets per intent (770 in total, with intent-level labels), a small embedding model with logistic regression matches an LLM given no examples, and with all 10,003 training tickets it is ahead (97.0% against 93.3%), for roughly 2,000 to 12,000 times less per ticket and about two orders of magnitude faster (2.9 s per call through the CLI, which includes start-up, against 6.3 ms in process). With queue labels only, it is level with the LLM (94.3%). An LLM that is shown the most similar labelled tickets catches up (96.8%), at roughly 140 to 750 times the cost. Use the LLM for the days you have no labels, as a fallback if you cannot host an embedding model (retrieval still needs an embedding step), and as a second opinion on a few percent of uncertain tickets.**

Test: BANKING77 (official test split), 9 routing queues (mapping v2, see `eval/QUEUE_MAPPING.md`). All numbers are queue accuracy with 95% intervals, from `results/summary_20261214_061300.json`. LLM cost and latency are as measured through the Claude Code CLI, which adds fixed overhead, so a direct API call would usually cost less. The re-priced estimates are in `results/cost_basis_20261214_061209.json`.

| System | Accuracy, 400 tickets | Accuracy, all 3,080 | Cost per 10,000 tickets | p50 latency |
|---|---|---|---|---|
| Keyword rules | 60.8% (55.8-65.5) | 59.4% (57.7-61.1) | about $0 | 0.06 ms |
| TF-IDF + LR | 96.8% (95.0-98.2) | 95.2% (94.5-96.0) | $0.0002 | 0.3 ms |
| **MiniLM embeddings + LR** | **97.0% (95.2-98.5)** | **96.9% (96.2-97.4)** | $0.0024 | 6.3 ms |
| MiniLM + LR, queue labels only | 94.3% (92.0-96.5) | 94.4% (93.6-95.2) | $0.0026 | 7.2 ms |
| LLM zero-shot (Sonnet) | 93.3% (90.8-95.5) | not run | $29.44 | 2.9 s |
| LLM zero-shot (Haiku) | 85.5% (82.0-89.0) | not run | $1.50 | 4.3 s* |
| LLM few-shot, 4 random per queue (Haiku) | 86.0% (82.5-89.2) | not run | $1.58 | 4.9 s* |
| LLM + 5 nearest labelled tickets (Haiku) | 96.8% (95.0-98.2) | not run | $1.83 | 3.7 s* |

\*Measured while other jobs shared the PC, so slower than a quiet run.

On the same 400 tickets Sonnet zero-shot is 3.8 points below MiniLM + LR (paired 95% interval 1.5 to 6.0 points). It is 1.0 point below MiniLM trained on queue labels only, which is not a separable difference. Haiku with 5 retrieved labelled tickets is level with MiniLM + LR (difference -0.3 points, interval -1.8 to 1.2). The classic result on 400 tickets matches the full-test result, so the 400 is a fair sample.

## What to ship

| Your situation | Ship | Why |
|---|---|---|
| No labelled tickets yet | LLM zero-shot (Sonnet) with queue descriptions | 93.3% with no labels. $29.44 per 10,000 tickets as measured, an estimated $4.78 to $18.13 on a direct API call. About $480 to $1,800 per million tickets (estimate), $2,900 as measured. Haiku zero-shot is far cheaper but scored 85.5%. |
| About 400 labelled tickets (5 per intent) | Keep the LLM, start labelling | MiniLM + LR gets 90.8% on the full test, below Sonnet zero-shot. |
| About 770 labelled tickets (10 per intent) | MiniLM + LR | 93.4%, level with Sonnet. 20 per intent gives 94.6%, 50 per intent 96.1%, all 130 give 96.9%. |
| Any volume, labels available | MiniLM + LR, with the LLM checking tickets below 0.5 confidence | See below. |
| Labels available but no way to host an embedding model | Haiku with the 5 most similar labelled tickets in the prompt | 96.8%, an estimated $0.35 to $1.02 per 10,000. You still need an embedding step to find the similar tickets. |

TF-IDF is the cheaper fallback if you cannot run an embedding model, but it needs far more labels: 83.9% at 10 per intent against 93.4% for MiniLM.

## Volume

At 10,000 tickets a month the Sonnet bill is about $29 as measured, which no one will notice. At 1,000,000 a month it is about $2,900 as measured and an estimated $480 to $1,800 on a direct API call. Volume alone does not decide it. Accuracy does, and the classic model wins at every volume once labels exist. Volume matters for latency (a 2.9 s p50 is too slow for live chat) and for the bill only in the no-label phase.

## Hybrid

Send a ticket to the LLM only when MiniLM's top-queue confidence is below a threshold (fixed in advance). The LLM is Sonnet zero-shot and cost is as measured:

| Threshold | Share sent to LLM | Accuracy (95% interval) | Cost per 10,000 |
|---|---|---|---|
| never | 0% | 97.0% (95.2-98.5) | $0.0024 |
| 0.5 | 2.3% | 97.5% (96.0-99.0) | $0.66 |
| 0.7 | 9.8% | 96.0% (94.0-97.8) | $2.87 |
| 0.9 | 20.8% | 95.3% (93.0-97.3) | $6.11 |
| always | 100% | 93.3% (90.8-95.5) | $29.44 |

The gain at 0.5 is half a point and sits inside the noise, so it is not proven. The useful finding is the shape: sending more tickets to the LLM makes accuracy worse, because zero-shot Sonnet is less accurate than MiniLM on the tickets MiniLM is fairly sure about. Keep the hybrid only if you want the LLM as a safety net on the few percent the model finds hard. A hybrid with a retrieval-based LLM was not tested.

## Honest limits

- One dataset (banking, English, short messages) and one hand-made queue mapping. The mapping was corrected once after the first results: an intent about Apple Pay and Google Pay, which is mostly about topping up, had been sent to card usage and caused 6 of Sonnet's 33 errors. Of the 27 errors left, I read 2 as clear model mistakes, 2 as mislabelled messages and 23 as boundary cases where a desk could use either queue. That reading is one person's judgement. The other intents were not audited.
- The LLM side is understated. Only Haiku was tried with examples, and Sonnet with retrieved examples was not run. The classic models were trained with 77-way intent labels. When they use queue labels only, MiniLM falls to 94.3%, level with Sonnet zero-shot.
- One prompt each for the LLMs, not tuned. A better prompt might close part of the gap.
- Real tickets are longer, messier and drift over time. Expect lower accuracy than a clean benchmark and plan for monitoring and a weekly relabel sample.
- LLM latency includes Claude Code CLI start-up, so a direct API call would be faster. It would still be slower than a local model by two orders of magnitude. The API cost figures are estimates from token counts, and the MiniLM cost rests on an assumed CPU price.
- Not costed: a misrouted ticket, and the hours it takes to label tickets. A real business case needs both.
