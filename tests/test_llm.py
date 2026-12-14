import subprocess

import pytest

from triage import llm


def test_haiku_is_priced_at_haiku_rates_not_sonnet_rates():
    u = {"input": 1_000_000, "output": 1_000_000, "cache_write": 0, "cache_read": 1_000_000}
    haiku = llm.api_cost("claude-haiku-5-5", u)
    sonnet = llm.api_cost("claude-sonnet-5-5", u)
    assert haiku == pytest.approx(0.10 + 0.50 + 0.01)
    assert sonnet == pytest.approx(2.0 + 10.0 + 0.20)
    assert sonnet / haiku > 10


def test_cache_write_is_1_25x_input_for_both_models():
    for m, (p_in, _, p_cw, _) in llm.PRICES.items():
        assert p_cw == pytest.approx(1.25 * p_in), m


def test_unknown_model_has_no_price():
    with pytest.raises(ValueError):
        llm.api_cost("claude-mystery-9", {"input": 1})


def test_cli_timeout_is_retried_then_raised_without_hanging(monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise subprocess.TimeoutExpired("claude", 1)

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm, "_claude_exe", lambda: "claude")
    with pytest.raises(RuntimeError):
        llm._cli("sys", "prompt", "haiku", 10)
    assert len(calls) == 3
