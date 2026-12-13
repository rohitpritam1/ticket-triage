"""Learning curve: queue accuracy on the full test set when logistic regression sees only k labelled examples per intent."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from . import data, metrics
from .classic import QueueModel, embed
from .queues import ROOT, queue_names

SIZES = [1, 5, 10, 20, 50, None]  # None = all training rows
DRAWS = 5
C_FIXED = {"tfidf": 30, "minilm": 10}  # fixed from the full-data cross-validation, not retuned per size


def main() -> None:
    tr, te = data.load()
    q = queue_names()
    Xtr_emb, Xte_emb = embed(tr.text.tolist()), embed(te.text.tolist())
    out: dict = {"timestamp": datetime.now().isoformat(timespec="seconds"), "sizes": [s or "all" for s in SIZES], "curves": {}}
    for kind in ("tfidf", "minilm"):
        out["curves"][kind] = {}
        for k in SIZES:
            accs, f1s = [], []
            for d in range(1 if k is None else DRAWS):
                rng = np.random.default_rng(100 + d)
                if k is None:
                    sel = np.arange(len(tr))
                else:
                    rows = [np.flatnonzero(tr.intent.to_numpy() == it) for it in sorted(tr.intent.unique())]
                    # a few intents have fewer than 50 training rows (smallest has 35): they contribute all they have
                    sel = np.concatenate([rng.choice(r, size=min(k, len(r)), replace=False) for r in rows])
                m = QueueModel(kind, C_FIXED[kind])
                if kind == "minilm":
                    m.fit(None, tr.intent.to_numpy()[sel], X=Xtr_emb[sel])
                    pred = m.predict(None, X=Xte_emb)["queue"]
                else:
                    m.fit(tr.text.to_numpy()[sel], tr.intent.to_numpy()[sel])
                    pred = m.predict(te.text.to_numpy())["queue"]
                accs.append(metrics.accuracy(te.queue.to_numpy(), pred))
                f1s.append(metrics.macro_f1(te.queue.to_numpy(), pred, q))
            out["curves"][kind][str(k or "all")] = {"n_per_intent": k, "n_labels": int(len(sel)), "accuracy_mean": float(np.mean(accs)),
                                                   "accuracy_min": float(np.min(accs)), "accuracy_max": float(np.max(accs)),
                                                   "macro_f1_mean": float(np.mean(f1s)), "draws": len(accs)}
            print(kind, k, round(float(np.mean(accs)), 4), flush=True)
    res = ROOT / "results"
    (res / f"curve_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
