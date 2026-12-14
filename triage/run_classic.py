"""Fit the classic systems on the training set, score them on the full test set and on sample-400. Writes results/classic_<ts>.json."""
from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from . import data, metrics, rules
from .classic import QueueModel, choose_C, time_single
from .queues import ROOT, queue_names

CPU_USD_PER_HOUR = 0.10  # assumed price of one vCPU-hour (an assumption, not a measurement)


def main() -> None:
    t_start = time.time()
    tr, te = data.load()
    idx = data.stratified_sample(te)
    q = queue_names()
    res: dict = {"mapping_version": "v2 2026-12-14", "timestamp": datetime.now().isoformat(timespec="seconds"), "n_train": len(tr), "n_test": len(te),
                 "sample_idx": idx.tolist(), "systems": {}}
    preds = pd.DataFrame({"text": te.text, "intent": te.intent, "queue": te.queue})
    preds["in_sample"] = False
    preds.loc[idx, "in_sample"] = True

    # (a) keyword rules
    p = np.array(rules.predict(te.text))
    preds["keyword_rules_queue"] = p
    ts = []
    for t in te.text.iloc[idx][:200]:
        t0 = time.perf_counter(); rules.predict_one(t); ts.append(time.perf_counter() - t0)
    res["systems"]["keyword_rules"] = {"latency_p50_ms": float(np.median(ts) * 1e3), "latency_p95_ms": float(np.quantile(ts, .95) * 1e3)}

    for kind, name in (("tfidf", "tfidf_lr"), ("minilm", "minilm_lr"), ("minilm", "minilm_lr_queue_only")):
        print(f"== {name}", flush=True)
        qo = name.endswith("queue_only")  # trained on the 9 queue labels only, no 77-intent supervision
        y_fit = tr.queue if qo else tr.intent
        C, cv = choose_C(kind, tr.text, y_fit, tr.queue, queue_labels=qo)
        m = QueueModel(kind, C, queue_labels=qo).fit(tr.text.to_numpy(), y_fit.to_numpy())
        out = m.predict(te.text.to_numpy())
        if not qo:
            preds[f"{name}_intent"] = out["intent"]
        preds[f"{name}_queue"], preds[f"{name}_conf"] = out["queue"], out["conf"]
        lat = np.array(time_single(m, te.text.iloc[idx].tolist()))
        res["systems"][name] = {"C": C, "cv_queue_accuracy": {str(k): v for k, v in cv.items()},
                                "latency_p50_ms": float(np.median(lat) * 1e3), "latency_p95_ms": float(np.quantile(lat, .95) * 1e3),
                                "cpu_cost_per_10k_usd": float(lat.mean() * 10_000 / 3600 * CPU_USD_PER_HOUR)}

    # scoring
    for name in ("keyword_rules", "tfidf_lr", "minilm_lr", "minilm_lr_queue_only"):
        pq = preds[f"{name}_queue"].to_numpy()
        s = res["systems"].setdefault(name, {})
        s["full_test"] = metrics.summarize(te.queue.to_numpy(), pq, q)
        s["sample400"] = metrics.summarize(te.queue.to_numpy()[idx], pq[idx], q)
        if f"{name}_intent" in preds:
            pi = preds[f"{name}_intent"].to_numpy()
            s["full_test"]["intent_accuracy"] = metrics.accuracy(te.intent.to_numpy(), pi)
            s["sample400"]["intent_accuracy"] = metrics.accuracy(te.intent.to_numpy()[idx], pi[idx])
        print(name, "full", round(s["full_test"]["accuracy"], 4), "s400", round(s["sample400"]["accuracy"], 4), flush=True)
    res["runtime_s"] = time.time() - t_start
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"classic_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    preds.to_csv(out / f"classic_preds_{tag}.csv", index=False)
    print("wrote", tag)


if __name__ == "__main__":
    main()
