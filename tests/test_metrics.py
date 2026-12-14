import numpy as np
import pytest

from triage import metrics
from triage.run_llm import parse_queue
from triage.rules import predict_one


def test_accuracy():
    assert metrics.accuracy(["a", "b", "a", "b"], ["a", "b", "b", "b"]) == 0.75


def test_macro_f1_hand_computed():
    y = ["a", "a", "a", "b", "b", "c"]
    p = ["a", "a", "b", "b", "b", "a"]
    # a: tp2 fp1 fn1 -> 4/6 ; b: tp2 fp1 fn0 -> 4/5 ; c: tp0 fn1 -> 0
    assert metrics.macro_f1(y, p) == pytest.approx((4 / 6 + 4 / 5 + 0) / 3)


def test_macro_f1_perfect_and_empty_label():
    assert metrics.macro_f1(["a", "b"], ["a", "b"]) == 1.0
    assert metrics.macro_f1(["a", "b"], ["a", "b"], labels=["a", "b", "zzz"]) == pytest.approx(2 / 3)


def test_confusion_matrix_rows_are_truth():
    m = metrics.confusion(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert m.tolist() == [[1, 1], [0, 1]]


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = rng.choice(["a", "b"], 300)
    p = np.where(rng.random(300) < 0.9, y, "a")
    lo, hi = metrics.bootstrap_ci(y, p, metrics.accuracy, 500, seed=3)
    assert lo <= metrics.accuracy(y, p) <= hi
    assert (lo, hi) == metrics.bootstrap_ci(y, p, metrics.accuracy, 500, seed=3)


def test_paired_diff_sign():
    y = np.array(["a"] * 10)
    d, lo, hi = metrics.paired_diff_ci(y, ["a"] * 10, ["a"] * 5 + ["b"] * 5, 300)
    assert d == 0.5 and lo <= d <= hi and lo > 0


def test_hybrid_point_extremes():
    conf = np.array([0.2, 0.9, 0.5, 0.95])
    y = np.array(["a", "a", "b", "b"])
    classic = np.array(["b", "a", "a", "b"])
    llm = np.array(["a", "b", "b", "a"])
    assert metrics.hybrid_point(conf, classic, llm, y, 0.0) == (0.0, 0.5)   # never ask the LLM
    assert metrics.hybrid_point(conf, classic, llm, y, 1.01) == (1.0, 0.5)  # always ask the LLM
    share, acc = metrics.hybrid_point(conf, classic, llm, y, 0.6)         # LLM answers rows 0 and 2
    assert share == 0.5 and acc == 1.0


def test_cost_scaling():
    assert metrics.cost_per_10k(0.0034) == pytest.approx(34.0)


def test_parse_queue():
    assert parse_queue("top_ups") == "top_ups"
    assert parse_queue("Queue: Security_Fraud.") == "security_fraud"
    assert parse_queue("I am not sure") == "UNPARSED"


def test_rules():
    assert predict_one("my card was stolen") == "security_fraud"
    assert predict_one("zzz qqq") == "top_ups"  # default queue


def test_hybrid_predict_returns_mask_and_predictions():
    send, pred = metrics.hybrid_predict([0.2, 0.9], ["x", "y"], ["a", "b"], 0.5)
    assert send.tolist() == [True, False] and pred.tolist() == ["a", "y"]
