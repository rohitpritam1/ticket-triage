"""Scoring: accuracy and macro-F1 with bootstrap confidence intervals, confusion matrix, cost scaling."""
from __future__ import annotations

import numpy as np


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y), np.asarray(p)
    return float((y == p).mean())


def macro_f1(y: np.ndarray, p: np.ndarray, labels: list[str] | None = None) -> float:
    """Macro F1 over `labels` (default: every label seen in y). A label with no true and no predicted rows scores 0."""
    y, p = np.asarray(y), np.asarray(p)
    labels = labels if labels is not None else sorted(set(y.tolist()))
    f = []
    for c in labels:
        tp = float(((y == c) & (p == c)).sum())
        fp = float(((y != c) & (p == c)).sum())
        fn = float(((y == c) & (p != c)).sum())
        denom = 2 * tp + fp + fn
        f.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f))


def bootstrap_ci(y, p, fn, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = [fn(y[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_diff_ci(y, p_a, p_b, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Accuracy(a) - accuracy(b) on the same rows, with a paired bootstrap 95% CI."""
    y, a, b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    d = (a == y).astype(float) - (b == y).astype(float)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def summarize(y, p, labels=None, n_boot: int = 2000) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    acc_lo, acc_hi = bootstrap_ci(y, p, accuracy, n_boot)
    f_lo, f_hi = bootstrap_ci(y, p, lambda a, b: macro_f1(a, b, labels), n_boot)
    return {"n": int(len(y)), "accuracy": accuracy(y, p), "accuracy_ci": [acc_lo, acc_hi],
            "macro_f1": macro_f1(y, p, labels), "macro_f1_ci": [f_lo, f_hi]}


def confusion(y, p, labels: list[str]) -> np.ndarray:
    ix = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for a, b in zip(y, p):
        if a in ix and b in ix:
            m[ix[a], ix[b]] += 1
    return m


def cost_per_10k(cost_per_ticket_usd: float) -> float:
    return cost_per_ticket_usd * 10_000


def hybrid_predict(conf, classic_pred, llm_pred, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Send tickets with classic confidence < threshold to the LLM. Returns (send mask, final predictions)."""
    conf, classic_pred, llm_pred = map(np.asarray, (conf, classic_pred, llm_pred))
    send = conf < threshold
    return send, np.where(send, llm_pred, classic_pred)


def hybrid_point(conf: np.ndarray, classic_pred, llm_pred, y, threshold: float) -> tuple[float, float]:
    """Returns (share sent to LLM, accuracy)."""
    send, pred = hybrid_predict(conf, classic_pred, llm_pred, threshold)
    return float(send.mean()), float((pred == np.asarray(y)).mean())
