"""All model calls go through complete() / complete_ex(). Two backends, one interface.

  api         anthropic SDK, key from ANTHROPIC_API_KEY (default for anyone who clones this)
  claude-cli  the Claude Code command line tool, no key needed. Cost is the API-list-price equivalent it reports.

Choose with set_backend(...), the --backend flag of the run scripts, or the LLM_BACKEND environment variable.
Every response is cached on disk (.cache/llm/) keyed by backend, model, system and prompt, so reruns are free.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import sys
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "llm"
API_MODEL = "claude-sonnet-5-5"
CLI_MODEL = "sonnet"
# USD per million tokens (input, output, cache write 5-minute, cache read) for the api backend.
# Input and output are the list prices; the 5-minute cache write is 1.25x input and a cache read is 0.1x input.
# The CLI backend reports its own cost, which matches input/output here but bills cache writes at the 1-hour rate (2x input).
PRICES = {
    "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}

_state = {"backend": os.environ.get("LLM_BACKEND", "api"), "model": None, "client": None, "cache": True, "last_model_ids": []}


def set_backend(backend: str, model: str | None = None, cache: bool = True) -> None:
    if backend not in ("api", "claude-cli"):
        raise ValueError("backend must be 'api' or 'claude-cli'")
    _state.update(backend=backend, model=model, cache=cache)


def backend_name() -> str:
    return _state["backend"]


def model_name() -> str:
    return _state["model"] or (API_MODEL if _state["backend"] == "api" else CLI_MODEL)


class Usage:
    """Token counts and cost (USD) added up over calls."""

    def __init__(self):
        self.input = self.output = self.cache_write = self.cache_read = 0
        self.cost = 0.0
        self.calls = 0

    def add(self, u: dict, cost: float) -> None:
        self.input += u.get("input", 0)
        self.output += u.get("output", 0)
        self.cache_write += u.get("cache_write", 0)
        self.cache_read += u.get("cache_read", 0)
        self.cost += cost
        self.calls += 1

    def merge(self, o: "Usage") -> None:
        self.input += o.input
        self.output += o.output
        self.cache_write += o.cache_write
        self.cache_read += o.cache_read
        self.cost += o.cost
        self.calls += o.calls

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input": self.input, "output": self.output, "cache_write": self.cache_write,
                "cache_read": self.cache_read, "cost_usd": round(self.cost, 5)}


def api_cost(model: str, usage: dict) -> float:
    """Cost in USD of one API call from its token counts. Raises for a model without a price, so a wrong rate cannot slip in."""
    if model not in PRICES:
        raise ValueError(f"no price known for model {model!r}; add it to PRICES")
    p_in, p_out, p_cw, p_cr = PRICES[model]
    return (usage.get("input", 0) * p_in + usage.get("output", 0) * p_out + usage.get("cache_write", 0) * p_cw
            + usage.get("cache_read", 0) * p_cr) / 1e6


def _api(system: str, prompt: str, model: str, max_tokens: int):
    try:  # use the Windows certificate store (helps behind antivirus TLS inspection)
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    import anthropic
    if _state["client"] is None:
        _state["client"] = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    r = _state["client"].messages.create(
        model=model, max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": prompt}])
    u = r.usage
    usage = {"input": u.input_tokens or 0, "output": u.output_tokens or 0,
             "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
             "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0}
    cost = api_cost(model, usage)
    return "".join(b.text for b in r.content if b.type == "text"), usage, cost


def _claude_exe() -> str:
    """Prefer the real claude.exe behind the npm shim, so Windows does not mangle quotes and newlines in arguments."""
    import shutil
    found = shutil.which("claude")
    if not found:
        raise RuntimeError("the 'claude' command was not found on PATH")
    exe = Path(found).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    return str(exe) if exe.exists() else found


def _cli(system: str, prompt: str, model: str, max_tokens: int):
    # The system prompt goes through a file, never the command line: a multi-line --system-prompt argument
    # can be mangled on Windows. The user prompt goes through stdin.
    import tempfile
    sf = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
    sf.write(system)
    sf.close()
    cmd = [_claude_exe(), "-p", "--output-format", "json", "--model", model, "--tools", "", "--setting-sources", "",
           "--strict-mcp-config", "--no-session-persistence", "--system-prompt-file", sf.name]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    last = None
    for attempt in range(3):  # retry on non-zero exit or bad JSON
        if attempt:
            time.sleep(3)
        try:
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                   creationflags=flags, timeout=300)
            except subprocess.TimeoutExpired as e:
                raise RuntimeError("claude CLI call timed out") from e
            if p.returncode != 0:
                raise RuntimeError(p.stderr[:300])
            o = json.loads(p.stdout)
            if o.get("is_error"):
                raise RuntimeError(str(o.get("result"))[:300])
            u = o.get("usage", {})
            usage = {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0),
                     "cache_write": u.get("cache_creation_input_tokens", 0),
                     "cache_read": u.get("cache_read_input_tokens", 0)}
            _state["last_model_ids"] = sorted(o.get("modelUsage", {}))
            Path(sf.name).unlink(missing_ok=True)
            return o["result"], usage, float(o.get("total_cost_usd", 0.0))
        except Exception as e:  # noqa: BLE001
            last = e
    Path(sf.name).unlink(missing_ok=True)
    raise RuntimeError(f"claude CLI call failed: {last}")


def complete_ex(system: str, prompt: str, model: str | None = None, max_tokens: int = 800):
    """Return (text, usage dict, cost_usd, latency_s). Cached replays return the cost and latency the original call had."""
    backend, model = _state["backend"], model or model_name()
    key = hashlib.sha256(json.dumps([backend, model, system, prompt]).encode("utf-8")).hexdigest()
    f = CACHE_DIR / f"{key}.json"
    if _state["cache"] and f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        _state["last_model_ids"] = d.get("model_ids", [])
        return d["text"], d["usage"], d["cost_usd"], d.get("latency_s")
    t0 = time.perf_counter()
    text, usage, cost = (_api if backend == "api" else _cli)(system, prompt, model, max_tokens)
    latency = time.perf_counter() - t0
    if _state["cache"]:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"text": text, "usage": usage, "cost_usd": cost, "latency_s": latency,
                                 "backend": backend, "model": model,
                                 "model_ids": _state["last_model_ids"] if backend == "claude-cli" else [model]}, ensure_ascii=False), encoding="utf-8")
    return text, usage, cost, latency


def complete(system: str, prompt: str, model: str | None = None, max_tokens: int = 800):
    """Return (text, usage dict, cost_usd)."""
    return complete_ex(system, prompt, model, max_tokens)[:3]
