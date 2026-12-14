import json

import pytest

from triage.queues import MAPPING_FILE, intent_to_queue, load_mapping, queue_names

BANKING77_INTENTS = 77


def test_every_intent_mapped_exactly_once():
    queues, _ = load_mapping()
    flat = [i for v in queues.values() for i in v]
    assert len(flat) == BANKING77_INTENTS
    assert len(set(flat)) == BANKING77_INTENTS


def test_nine_queues_each_with_a_description():
    queues, desc = load_mapping()
    assert len(queues) == 9
    assert set(queues) == set(desc)
    assert all(len(d) > 40 for d in desc.values())


def test_mapping_covers_the_dataset_label_list():
    # categories.json comes from the dataset author; skip if the raw data has not been fetched
    from triage.data import RAW
    f = RAW / "categories.json"
    if not f.exists():
        pytest.skip("raw data not fetched")
    assert set(json.loads(f.read_text(encoding="utf-8"))) == set(intent_to_queue())


def test_duplicate_intent_is_rejected(tmp_path):
    bad = tmp_path / "m.json"
    bad.write_text(json.dumps({"queues": {"a": ["x", "y"], "b": ["y"]}, "descriptions": {"a": "", "b": ""}}))
    with pytest.raises(ValueError):
        intent_to_queue(bad)


def test_known_examples():
    m = intent_to_queue()
    assert m["lost_or_stolen_card"] == "security_fraud"
    assert m["top_up_failed"] == "top_ups"
    assert m["exchange_charge"] == "fx_and_fees"
    assert queue_names()[0] == "card_orders_delivery"


def test_queue_sizes_are_reasonable():
    queues, _ = load_mapping()
    assert min(len(v) for v in queues.values()) >= 3
    assert MAPPING_FILE.exists()


def test_apple_pay_is_a_top_up_in_v2():
    m = intent_to_queue()
    assert m["apple_pay_or_google_pay"] == "top_ups"
    v1 = intent_to_queue(MAPPING_FILE.parent / "queue_mapping_v1_2026-12-13.json")
    assert v1["apple_pay_or_google_pay"] == "card_usage_issues"
    diff = {k for k in m if m[k] != v1[k]}
    assert diff == {"apple_pay_or_google_pay"}  # v2 changes exactly one intent
