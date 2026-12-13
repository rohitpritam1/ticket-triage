"""Fetch BANKING77 (official train/test split) and draw the seeded stratified evaluation sample."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .queues import ROOT, intent_to_queue

RAW = ROOT / "data" / "raw"
BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
FILES = ["train.csv", "test.csv", "categories.json"]
SAMPLE_SEED = 20261213
SAMPLE_SIZE = 400


def fetch() -> None:
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (RAW / f).exists():
            urllib.request.urlretrieve(BASE + f, RAW / f)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    fetch()
    m = intent_to_queue()
    out = []
    for f in ("train.csv", "test.csv"):
        df = pd.read_csv(RAW / f).rename(columns={"category": "intent"})
        df["queue"] = df["intent"].map(m)
        if df["queue"].isna().any():
            raise ValueError("unmapped intents: " + str(df.loc[df.queue.isna(), "intent"].unique()))
        out.append(df.reset_index(drop=True))
    return out[0], out[1]


def stratified_sample(test: pd.DataFrame, n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> np.ndarray:
    """Row indices of a stratified-by-intent sample: n // 77 per intent, the remainder spread over randomly chosen intents."""
    rng = np.random.default_rng(seed)
    intents = sorted(test["intent"].unique())
    base, extra = divmod(n, len(intents))
    bonus = set(rng.choice(len(intents), size=extra, replace=False).tolist())
    idx: list[int] = []
    for k, it in enumerate(intents):
        rows = test.index[test["intent"] == it].to_numpy()
        take = base + (1 if k in bonus else 0)
        idx.extend(rng.choice(rows, size=take, replace=False).tolist())
    return np.array(sorted(idx))
