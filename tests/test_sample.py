import numpy as np
import pandas as pd

from triage.data import SAMPLE_SEED, stratified_sample


def _fake_test():
    intents = [f"i{k:02d}" for k in range(77)]
    return pd.DataFrame({"intent": np.repeat(intents, 40), "text": "x"})


def test_sample_size_and_stratification():
    t = _fake_test()
    idx = stratified_sample(t, 400)
    assert len(idx) == 400 and len(set(idx)) == 400
    counts = t.loc[idx, "intent"].value_counts()
    assert set(counts.unique()) == {5, 6}
    assert (counts == 6).sum() == 400 - 5 * 77


def test_sample_is_deterministic_and_seed_sensitive():
    t = _fake_test()
    assert (stratified_sample(t) == stratified_sample(t)).all()
    assert not (stratified_sample(t, seed=SAMPLE_SEED + 1) == stratified_sample(t)).all()


def test_raw_files_match_recorded_sha256():
    import pytest
    from triage.data import RAW, SHA256, sha256_of
    if not (RAW / "train.csv").exists():
        pytest.skip("raw data not fetched")
    assert all(sha256_of(RAW / f) == h for f, h in SHA256.items())
