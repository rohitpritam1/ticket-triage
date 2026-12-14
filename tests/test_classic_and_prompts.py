import numpy as np
import pandas as pd

from triage import run_llm
from triage.classic import QueueModel


def test_queue_probabilities_sum_the_intents_of_each_queue():
    # 3 intents, 2 queues: a and b go to q1, c goes to q2
    X = np.array([[1.0, 0], [1.1, 0], [0, 1.0], [0, 1.1], [-1.0, -1.0], [-1.1, -1.0]])
    y = np.array(["a", "a", "b", "b", "c", "c"])
    m = QueueModel("minilm", C=10)
    m.i2q = {"a": "q1", "b": "q1", "c": "q2"}
    m.queues = ["q1", "q2"]
    m.fit(None, y, X=X)
    pi, pq = m.predict_proba(None, X=X)
    assert np.allclose(pq.sum(1), 1.0)
    cols = {c: j for j, c in enumerate(m.lr.classes_)}
    assert np.allclose(pq[:, 0], pi[:, cols["a"]] + pi[:, cols["b"]])
    assert np.allclose(pq[:, 1], pi[:, cols["c"]])
    assert m.predict(None, X=X)["queue"].tolist() == ["q1", "q1", "q1", "q1", "q2", "q2"]


def test_queue_label_model_uses_queues_as_classes():
    X = np.array([[1.0, 0], [1.1, 0], [0, 1.0], [0, 1.1]])
    y = np.array(["q1", "q1", "q2", "q2"])
    m = QueueModel("minilm", C=10, queue_labels=True)
    m.queues = ["q1", "q2"]
    m.fit(None, y, X=X)
    assert m.predict(None, X=X)["queue"].tolist() == ["q1", "q1", "q2", "q2"]


def _train():
    from triage.queues import load_mapping
    queues, _ = load_mapping()
    rows = [(f"train text {q} {k}", q) for q in queues for k in range(30)]
    return pd.DataFrame(rows, columns=["text", "queue"])


def test_fewshot_examples_come_from_train_only():
    tr = _train()
    prompt = run_llm.build_system(4, tr)
    shown = [line[len("Ticket: "):] for line in prompt.splitlines() if line.startswith("Ticket: ")]
    assert len(shown) == 36 and set(shown) <= set(tr.text)


def test_zero_shot_prompt_has_no_examples():
    assert "Ticket:" not in run_llm.build_system(0, _train())


def test_retrieval_examples_are_train_rows_and_nearest(monkeypatch):
    tr = pd.DataFrame({"text": ["t0", "t1", "t2"], "queue": ["q1", "q2", "q1"]})
    te = pd.DataFrame({"text": ["e0", "e1"]})
    emb = {"t0": [1, 0], "t1": [0, 1], "t2": [0.9, 0.1], "e0": [1, 0], "e1": [0, 1]}

    def fake_embed(texts):
        return np.array([emb[t] for t in texts], dtype=float)

    monkeypatch.setattr("triage.classic.embed", fake_embed)
    out = run_llm.nearest_examples(tr, te, [0, 1], k=2)
    assert out[0] == [("t0", "q1"), ("t2", "q1")]
    assert out[1][0] == ("t1", "q2")
    assert all(t in set(tr.text) for row in out for t, _ in row)
    p = run_llm.retrieval_prompt("my card", out[0])
    assert p.endswith("Ticket: my card\nQueue:") and "Ticket: t0\nQueue: q1" in p
