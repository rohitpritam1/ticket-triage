"""LLM systems on sample-400: zero-shot Sonnet and few-shot Haiku. Writes results/llm_<system>_<ts>.json.

    python -m triage.run_llm --backend claude-cli --system zeroshot_sonnet
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from . import data, llm, metrics
from .queues import ROOT, load_mapping, queue_names

SYSTEMS = {  # id -> (cli model alias, api model id, examples per queue, spend cap in USD)
    "zeroshot_sonnet": ("sonnet", "claude-sonnet-5-5", 0, 2.4),
    "fewshot_haiku": ("haiku", "claude-haiku-5-5", 4, 1.0),
}
FEWSHOT_SEED = 7


def build_system(shots_per_queue: int, train) -> str:
    queues, desc = load_mapping()
    lines = ["You route customer-support tickets for a digital bank to the right team (queue).",
             "Pick exactly one queue for the ticket. The queues are:", ""]
    lines += [f"- {q}: {desc[q]}" for q in queues]
    if shots_per_queue:
        rng = np.random.default_rng(FEWSHOT_SEED)
        lines += ["", "Examples (ticket => queue):"]
        ex = []
        for q in queues:
            rows = train.index[train["queue"] == q].to_numpy()
            ex += [(train.text[i], q) for i in rng.choice(rows, size=shots_per_queue, replace=False)]
        order = rng.permutation(len(ex))
        lines += [f"Ticket: {ex[i][0]}\nQueue: {ex[i][1]}" for i in order]
    lines += ["", "Reply with the queue id only, exactly as written above, and nothing else."]
    return "\n".join(lines)


def parse_queue(reply: str) -> str:
    low = reply.strip().lower()
    hits = [(low.find(q), q) for q in queue_names() if q in low]
    return min(hits)[1] if hits else "UNPARSED"


def overhead_cost(model: str) -> float:
    """Cost of a near-empty call: the fixed Claude Code CLI overhead (about 650 tokens)."""
    _, _, c, _ = llm.complete_ex("Reply with the single word OK.", "ping", model, 10)
    return c


def run(system_id: str, backend: str, limit: int | None = None, parallel: int = 3) -> dict:
    cli_model, api_model, shots, cap = SYSTEMS[system_id]
    model = cli_model if backend == "claude-cli" else api_model
    llm.set_backend(backend, model)
    tr, te = data.load()
    idx = data.stratified_sample(te)
    if limit:
        idx = idx[:: max(1, len(idx) // limit)][:limit]
    system = build_system(shots, tr)
    spent = {"usd": 0.0, "stop": False}

    def one(i: int) -> dict:
        if spent["stop"]:
            return {"i": int(i), "skipped": True}
        text, usage, cost, lat = llm.complete_ex(system, f"Ticket: {te.text[i]}\nQueue:", model, 30)
        spent["usd"] += cost
        if spent["usd"] > cap:
            spent["stop"] = True
        return {"i": int(i), "reply": text, "pred": parse_queue(text), "cost_usd": cost, "latency_s": lat, "usage": usage}

    t0 = time.time()
    with ThreadPoolExecutor(parallel) as ex:
        rows = list(ex.map(one, idx))
    done = [r for r in rows if not r.get("skipped")]
    y = np.array([te.queue[r["i"]] for r in done])
    p = np.array([r["pred"] for r in done])
    summ = metrics.summarize(y, p, queue_names())
    ov = overhead_cost(model)
    cost = np.array([r["cost_usd"] for r in done])
    lat = np.array([r["latency_s"] for r in done])
    res = {"timestamp": datetime.now().isoformat(timespec="seconds"), "system": system_id, "backend": backend, "model": model,
           "shots_per_queue": shots, "n": len(done), "unparsed": int((p == "UNPARSED").sum()), **summ,
           "total_cost_usd": float(cost.sum()), "cost_per_ticket_usd": float(cost.mean()),
           "cost_per_10k_usd": metrics.cost_per_10k(float(cost.mean())),
           "cli_overhead_cost_per_call_usd": ov,
           "cost_per_10k_excl_overhead_usd": metrics.cost_per_10k(float(max(cost.mean() - ov, 0))),
           "latency_p50_s": float(np.median(lat)), "latency_p95_s": float(np.quantile(lat, .95)),
           "wall_s": time.time() - t0, "stopped_at_cap": spent["stop"], "rows": done,
           "note": "run through the Claude Code CLI; cost is the API-list-price equivalent it reports" if backend == "claude-cli" else "Anthropic API"}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="claude-cli", choices=["api", "claude-cli"])
    ap.add_argument("--system", required=True, choices=list(SYSTEMS))
    ap.add_argument("--limit", type=int, default=None, help="pilot on a thin slice of sample-400")
    a = ap.parse_args()
    res = run(a.system, a.backend, a.limit)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_pilot" if a.limit else "")
    (out / f"llm_{a.system}_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main()
