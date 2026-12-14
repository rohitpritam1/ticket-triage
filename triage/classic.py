"""Classic systems: TF-IDF + logistic regression, MiniLM embeddings + logistic regression.

Both fit on the 77 intents and add up each queue's intent probabilities, so one model gives an intent
prediction, a queue prediction and a queue confidence (the top queue probability).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .queues import ROOT, intent_to_queue, queue_names

EMB_DIR = ROOT / "data" / "emb_cache"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
C_GRID = [1, 3, 10, 30, 100]
_st = {"model": None}


def embed(texts: list[str], batch: int = 64) -> np.ndarray:
    """MiniLM sentence embeddings, cached on disk by content hash."""
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:20]
    f = EMB_DIR / f"{key}.npy"
    if f.exists():
        return np.load(f)
    x = _model().encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
    np.save(f, x)
    return x


def _model():
    if _st["model"] is None:
        try:
            import truststore
            truststore.inject_into_ssl()
        except Exception:
            pass
        import torch
        torch.set_num_threads(2)
        from sentence_transformers import SentenceTransformer
        _st["model"] = SentenceTransformer(EMB_MODEL, device="cpu")
    return _st["model"]


class QueueModel:
    """features(text) -> logistic regression over intents -> queue probabilities."""

    def __init__(self, kind: str, C: float = 10.0, queue_labels: bool = False):
        assert kind in ("tfidf", "minilm")
        self.kind, self.C, self.queue_labels = kind, C, queue_labels  # queue_labels: fit on queue labels directly, no intent supervision
        self.vec = None
        self.lr: LogisticRegression | None = None
        self.i2q = intent_to_queue()
        self.queues = queue_names()
        self.no_cache = False

    def _fit_features(self, texts):
        if self.kind == "tfidf":
            self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)
            return self.vec.fit_transform(texts)
        return embed(list(texts))

    def _features(self, texts):
        if self.kind == "tfidf":
            return self.vec.transform(texts)
        if self.no_cache:  # used for latency timing, so the disk cache cannot hide the model cost
            return _model().encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return embed(list(texts))

    def fit(self, texts, intents, X=None) -> "QueueModel":
        X = self._fit_features(texts) if X is None else X
        self.lr = LogisticRegression(C=self.C, max_iter=300)
        self.lr.fit(X, intents)
        # matrix summing intent columns into queue columns
        self.agg = np.zeros((len(self.lr.classes_), len(self.queues)))
        for j, it in enumerate(self.lr.classes_):
            self.agg[j, self.queues.index(it if self.queue_labels else self.i2q[it])] = 1.0
        return self

    def predict_proba(self, texts, X=None) -> tuple[np.ndarray, np.ndarray]:
        """Return (intent probabilities, queue probabilities). X = precomputed features, optional."""
        pi = self.lr.predict_proba(self._features(texts) if X is None else X)
        return pi, pi @ self.agg

    def predict(self, texts, X=None) -> dict:
        pi, pq = self.predict_proba(texts, X)
        return {"intent": self.lr.classes_[pi.argmax(1)], "queue": np.array(self.queues)[pq.argmax(1)], "conf": pq.max(1)}


def choose_C(kind: str, texts, intents, queues, seed: int = 0, queue_labels: bool = False) -> tuple[float, dict]:
    """5-fold cross-validation on the training set only. Score = queue accuracy."""
    texts = np.asarray(texts)
    intents, queues = np.asarray(intents), np.asarray(queues)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores: dict[float, float] = {}
    Xall = embed(list(texts)) if kind == "minilm" else None
    for C in C_GRID:
        accs = []
        for tr, va in skf.split(texts, intents):
            if Xall is not None:
                m = QueueModel(kind, C, queue_labels).fit(None, intents[tr], X=Xall[tr])
                pred = m.predict(None, X=Xall[va])["queue"]
            else:
                m = QueueModel(kind, C, queue_labels).fit(texts[tr], intents[tr])
                pred = m.predict(texts[va])["queue"]
            accs.append(float((pred == queues[va]).mean()))
        scores[C] = float(np.mean(accs))
        print(f"  cv {kind} C={C}: queue acc {scores[C]:.4f}", flush=True)
    best = max(scores, key=lambda c: (scores[c], -c))
    return best, scores


def time_single(model: QueueModel, texts: list[str]) -> list[float]:
    """Seconds per ticket, predicting one ticket at a time."""
    out = []
    model.no_cache = True
    model.predict(["warm up"])
    for t in texts:
        t0 = time.perf_counter()
        model.predict([t])
        out.append(time.perf_counter() - t0)
    return out
