"""Combine the result files into the summary table, hybrid curves and the four charts in docs/.

    python -m triage.analyze [--chosen minilm_lr]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data, metrics
from .queues import ROOT, queue_names

RES, DOCS = ROOT / "results", ROOT / "docs"
COL = {"rules": "#8a8a8a", "tfidf": "#d98c1f", "minilm": "#2a7fb8", "sonnet": "#b23a48", "haiku": "#6a994e", "hybrid": "#5b3a8c",
       "haiku0": "#8fbf6f", "haikur": "#3f6f2a", "minilmq": "#7fb3d9"}
NICE = {"keyword_rules": "Keyword rules", "tfidf_lr": "TF-IDF + LR", "minilm_lr": "MiniLM + LR",
        "llm_zeroshot_sonnet": "LLM zero-shot (Sonnet)", "llm_fewshot_haiku": "LLM few-shot (Haiku)",
        "llm_zeroshot_haiku": "LLM zero-shot (Haiku)", "llm_retrieval_haiku": "LLM + 5 nearest labelled (Haiku)",
        "minilm_lr_queue_only": "MiniLM + LR, queue labels only"}
LLM_FILES = {"llm_zeroshot_sonnet": "llm_zeroshot_sonnet_*.json", "llm_fewshot_haiku": "llm_fewshot_haiku_*.json",
             "llm_zeroshot_haiku": "llm_zeroshot_haiku_*.json", "llm_retrieval_haiku": "llm_retrieval_haiku_*.json"}
CLASSIC = ("keyword_rules", "tfidf_lr", "minilm_lr", "minilm_lr_queue_only")


def latest(pattern: str) -> dict:
    files = sorted(f for f in RES.glob(pattern) if "pilot" not in f.name)
    if not files:
        raise FileNotFoundError(pattern)
    return json.loads(files[-1].read_text(encoding="utf-8")) | {"_file": files[-1].name}


def latest_path(pattern: str):
    return sorted(RES.glob(pattern))[-1]


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "figure.dpi": 130, "savefig.bbox": "tight"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chosen", default="minilm_lr")
    a = ap.parse_args()
    style()
    DOCS.mkdir(exist_ok=True)
    q = queue_names()
    classic = latest("classic_2*.json")
    preds = pd.read_csv(latest_path("classic_preds_*.csv"))
    llms = {k: latest(v) for k, v in LLM_FILES.items()}
    curve = latest("curve_*.json")
    _, te = data.load()
    idx = np.array(classic["sample_idx"])
    y = te.queue.to_numpy()
    ys = y[idx]
    full = preds

    # Sonnet zero-shot ran once, under mapping v1. Its replies are queue names and are re-scored against v2 here.
    def llm_pred(res):  # predictions aligned to sample-400 order
        m = {r["i"]: r["pred"] for r in res["rows"]}
        return np.array([m[i] for i in idx])

    llm_cost_lat = {}
    for key, res in llms.items():
        m = {r["i"]: r for r in res["rows"]}
        llm_cost_lat[key] = (np.array([m[i]["cost_usd"] for i in idx]), np.array([m[i]["latency_s"] for i in idx]))

    pred400 = {n: full[f"{n}_queue"].to_numpy()[idx] for n in CLASSIC}
    for k, res in llms.items():
        pred400[k] = llm_pred(res)

    summary: dict = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                     "mapping_version": "v2 2026-12-14",
                     "sources": {"classic": classic["_file"], "curve": curve["_file"], **{k: r["_file"] for k, r in llms.items()}},
                     "llm_models": {k: {"model": r.get("model"), "model_ids": r.get("model_ids")} for k, r in llms.items()},
                     "backend_note": "LLM numbers: run through the Claude Code CLI; cost is the API-list-price equivalent it reports.",
                     "systems": {}}
    for n, p in pred400.items():
        s = {"sample400": metrics.summarize(ys, p, q)}
        if n in classic["systems"]:
            cs = classic["systems"][n]
            s["full_test"] = cs["full_test"]
            s["sample400"]["intent_accuracy"] = cs["sample400"].get("intent_accuracy")
            s["latency_p50_ms"], s["latency_p95_ms"] = cs["latency_p50_ms"], cs["latency_p95_ms"]
            s["cost_per_10k_usd"] = cs.get("cpu_cost_per_10k_usd", 0.0)
        else:
            res = llms[n]
            s["latency_p50_ms"], s["latency_p95_ms"] = res["latency_p50_s"] * 1e3, res["latency_p95_s"] * 1e3
            s["cost_per_10k_usd"] = res["cost_per_10k_usd"]
            s["unparsed"] = res["unparsed"]
            s["run_total_cost_usd"] = res["total_cost_usd"]
        summary["systems"][n] = s

    # paired differences on the same 400 rows
    pd_ = {}
    for l in llms:
        for c in ("tfidf_lr", "minilm_lr", "minilm_lr_queue_only"):
            d, lo, hi = metrics.paired_diff_ci(ys, pred400[l], pred400[c])
            pd_[f"{l}_minus_{c}"] = {"diff": d, "ci": [lo, hi]}
    summary["paired_accuracy_diff_sample400"] = pd_

    # hybrid
    hyb = {}
    ths = np.round(np.arange(0.0, 1.0001, 0.02), 2)
    for c in ("tfidf_lr", "minilm_lr"):
        conf = full[f"{c}_conf"].to_numpy()[idx]
        for l in ("llm_zeroshot_sonnet", "llm_fewshot_haiku"):  # hybrids use the two original LLM set-ups
            lcost, llat = llm_cost_lat[l]
            ccost = classic["systems"][c]["cpu_cost_per_10k_usd"]
            cl = classic["systems"][c]["latency_p50_ms"] / 1e3
            rows = []
            for t in list(ths) + [1.01]:
                send, p = metrics.hybrid_predict(conf, pred400[c], pred400[l], t)
                lat = np.where(send, cl + llat, cl)
                rows.append({"threshold": float(t), "share_to_llm": float(send.mean()), "accuracy": metrics.accuracy(ys, p),
                             "macro_f1": metrics.macro_f1(ys, p, q),
                             "cost_per_10k_usd": float(ccost + send.mean() * lcost.mean() * 1e4 if send.any() else ccost),
                             "latency_p50_s": float(np.median(lat))})
            hyb[f"{c}+{l}"] = rows
    summary["hybrid_curves"] = hyb
    fixed = {k: [r for r in rows if r["threshold"] in (0.3, 0.5, 0.7, 0.9)] for k, rows in hyb.items()}
    summary["hybrid_fixed_thresholds"] = fixed
    # confidence intervals for the pre-registered operating points
    c, l = "minilm_lr", "llm_zeroshot_sonnet"
    ci = {}
    conf = full[f"{c}_conf"].to_numpy()[idx]
    for t in (0.3, 0.5, 0.7, 0.9):
        _, p = metrics.hybrid_predict(conf, pred400[c], pred400[l], t)
        ci[str(t)] = metrics.summarize(ys, p, q)
    summary["hybrid_minilm_sonnet_ci"] = ci

    # learning curve vs zero-shot
    summary["learning_curve"] = curve["curves"]
    summary["llm_zeroshot_sample400_accuracy"] = summary["systems"]["llm_zeroshot_sonnet"]["sample400"]["accuracy"]

    # confusion for the chosen system
    if a.chosen in ("tfidf_lr", "minilm_lr"):
        yy, pp, where = y, full[f"{a.chosen}_queue"].to_numpy(), "full test (3,080 tickets)"
    else:
        yy, pp, where = ys, pred400[a.chosen], "sample-400"
    cm = metrics.confusion(yy, pp, q)
    summary["chosen"] = {"system": a.chosen, "confusion_on": where, "confusion": cm.tolist(), "queues": q}
    per_q = {qq: {"recall": float(cm[i, i] / max(cm[i].sum(), 1)), "precision": float(cm[i, i] / max(cm[:, i].sum(), 1)), "n": int(cm[i].sum())}
             for i, qq in enumerate(q)}
    summary["chosen"]["per_queue"] = per_q

    # ---- charts
    # 1 accuracy vs cost
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    spec = [("keyword_rules", "rules"), ("tfidf_lr", "tfidf"), ("minilm_lr", "minilm"), ("llm_zeroshot_sonnet", "sonnet"), ("llm_fewshot_haiku", "haiku"),
            ("llm_zeroshot_haiku", "haiku0"), ("llm_retrieval_haiku", "haikur")]
    floor = 0.001
    for n, ckey in spec:
        s = summary["systems"][n]["sample400"]
        x = max(summary["systems"][n]["cost_per_10k_usd"], floor)
        ax.errorbar(x, s["accuracy"] * 100, yerr=[[100 * (s["accuracy"] - s["accuracy_ci"][0])], [100 * (s["accuracy_ci"][1] - s["accuracy"])]],
                    fmt="o", color=COL[ckey], capsize=3, ms=8)
        off = {"tfidf": (10, 12), "rules": (8, -12), "minilm": (10, -14), "haiku0": (10, -24), "haiku": (10, -6), "haikur": (8, 8)}.get(ckey, (8, -12))
        ax.annotate(NICE[n], (x, s["accuracy"] * 100), textcoords="offset points", xytext=off, fontsize=9, color=COL[ckey], ha="left")
    hy = hyb["minilm_lr+llm_zeroshot_sonnet"]
    ax.plot([max(r["cost_per_10k_usd"], floor) for r in hy], [100 * r["accuracy"] for r in hy], "-", color=COL["hybrid"], lw=1.4, label="Hybrid (MiniLM first, Sonnet for low confidence)")
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 10,000 tickets, USD (log scale; LLM cost as measured through the CLI, an upper bound)")
    ax.set_ylabel("Queue accuracy on sample-400, %  (95% CI)")
    ax.set_title("Accuracy against cost (costs below \\$0.001 are drawn at \\$0.001)")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(DOCS / "accuracy_vs_cost.png")
    plt.close(fig)

    # 2 confusion matrix
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(q)), q, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(q)), q, fontsize=8)
    for i in range(len(q)):
        for j in range(len(q)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.grid(False)
    ax.set_xlabel("Predicted queue")
    ax.set_ylabel("True queue")
    ax.set_title(f"{NICE.get(a.chosen, a.chosen)}: confusion matrix, {where}", fontsize=10)
    fig.savefig(DOCS / "confusion_matrix.png")
    plt.close(fig)

    # 3 hybrid trade-off
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for k, color, lab in (("minilm_lr+llm_zeroshot_sonnet", COL["sonnet"], "MiniLM first, Sonnet zero-shot for the rest"),
                          ("minilm_lr+llm_fewshot_haiku", COL["haiku"], "MiniLM first, Haiku few-shot for the rest"),
                          ("tfidf_lr+llm_zeroshot_sonnet", COL["tfidf"], "TF-IDF first, Sonnet zero-shot for the rest")):
        r = hyb[k]
        ax.plot([100 * x["share_to_llm"] for x in r], [100 * x["accuracy"] for x in r], "-", color=color, label=lab, lw=1.6)
    for t in (0.5, 0.7, 0.9):
        r = [x for x in hyb["minilm_lr+llm_zeroshot_sonnet"] if x["threshold"] == t][0]
        ax.plot(100 * r["share_to_llm"], 100 * r["accuracy"], "o", color=COL["sonnet"], ms=5)
        ax.annotate(f"conf < {t}", (100 * r["share_to_llm"], 100 * r["accuracy"]), textcoords="offset points", xytext=(6, 6), fontsize=7)
    ax.axhline(100 * summary["systems"]["llm_zeroshot_sonnet"]["sample400"]["accuracy"], color="grey", ls=":", lw=1)
    ax.text(1, 100 * summary["systems"]["llm_zeroshot_sonnet"]["sample400"]["accuracy"] + 0.3, "Sonnet on every ticket", fontsize=8, color="grey")
    ax.set_xlabel("Share of tickets sent to the LLM, %")
    ax.set_ylabel("Queue accuracy on sample-400, %")
    ax.set_title("Hybrid routing: how much has to go to the LLM")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(DOCS / "hybrid_tradeoff.png")
    plt.close(fig)

    # 4 learning curve
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for kind, color, lab in (("tfidf", COL["tfidf"], "TF-IDF + LR"), ("minilm", COL["minilm"], "MiniLM + LR")):
        c = curve["curves"][kind]
        ks = [k for k in c]
        xs = [c[k]["n_per_intent"] or 130 for k in ks]  # 'all' is about 130 per intent
        ax.plot(xs, [100 * c[k]["accuracy_mean"] for k in ks], "-o", color=color, label=lab, ms=5)
        ax.fill_between(xs, [100 * c[k]["accuracy_min"] for k in ks], [100 * c[k]["accuracy_max"] for k in ks], color=color, alpha=0.15)
    ax.axhline(100 * summary["llm_zeroshot_sample400_accuracy"], color=COL["sonnet"], ls="--", label="LLM zero-shot (Sonnet), no labels needed")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50, 130], ["1", "5", "10", "20", "50", "all (~130)"])
    ax.set_xlabel("Labelled examples per intent (77 intents)")
    ax.set_ylabel("Queue accuracy on full test set, %")
    ax.set_title("Learning curve: when do labels beat a zero-shot LLM?")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(DOCS / "learning_curve.png")
    plt.close(fig)

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    (RES / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote summary", tag)


if __name__ == "__main__":
    main()
