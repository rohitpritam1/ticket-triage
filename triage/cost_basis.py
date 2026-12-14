"""What would each LLM system cost on a direct API call, and how does that compare with the CLI figure and with MiniLM?

The runs went through the Claude Code CLI. Every CLI call carries a fixed block of about 650 tokens that a direct API call does not
(measured with a near-empty call, see OVERHEAD_TOKENS), and the CLI bills its cache writes at the 1-hour rate. This script
re-prices each run from its recorded token counts at API list prices (llm.PRICES) in two ways:

  no_cache  every input token is billed at the input price (a one-off call)
  cached    the system prompt is read from the prompt cache (steady state, the one-off cache write is ignored)

The split between system prompt and ticket tokens is an ESTIMATE (ticket tokens = characters / 4 + 5). Writes results/cost_basis_<ts>.json.

    python -m triage.cost_basis
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from . import data, llm
from .queues import ROOT

RES = ROOT / "results"
# Measured 2026-12-14 with a near-empty call ("Reply with the single word READY." / "go"): input 2 + cache write 651 (sonnet), 672 (haiku)
# tokens, of which about 12 are the call's own text. The rest is the fixed CLI block.
OVERHEAD_TOKENS = {"sonnet": 641, "haiku": 662}
API_ID = {"sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}


def _latest(pattern: str) -> dict:
    f = sorted(p for p in RES.glob(pattern) if "pilot" not in p.name)[-1]
    return json.loads(f.read_text(encoding="utf-8")) | {"_file": f.name}


def price_run(res: dict, ticket_tokens: float, system_tokens: float | None = None) -> dict:
    fam = res["model"]
    rows = res["rows"]
    u = {k: float(np.mean([r["usage"][k] for r in rows])) for k in ("input", "output", "cache_write", "cache_read")}
    ctx = u["input"] + u["cache_write"] + u["cache_read"]
    prompt = ctx - OVERHEAD_TOKENS[fam]  # system prompt + (examples) + ticket, as a direct API call would send it
    p_in, p_out, _, p_cr = llm.PRICES[API_ID[fam]]
    # the retrieval examples sit in the user message and are not cacheable, so only the system part is cached
    # for the retrieval set-up the system prompt is the same as zero-shot Haiku's, so its size is passed in
    system_part = system_tokens if system_tokens is not None else max(prompt - ticket_tokens, 0.0)
    no_cache = (prompt * p_in + u["output"] * p_out) / 1e6
    cached = (system_part * p_cr + (prompt - system_part) * p_in + u["output"] * p_out) / 1e6
    return {"cli_cost_per_10k_usd": res["cost_per_10k_usd"], "mean_context_tokens_cli": ctx, "mean_prompt_tokens_api_estimate": prompt,
            "mean_output_tokens": u["output"], "api_no_cache_per_10k_usd": no_cache * 1e4, "api_cached_per_10k_usd": cached * 1e4}


def main() -> None:
    _, te = data.load()
    ticket_tokens = float(te.text.str.len().mean() / 4 + 5)
    classic = _latest("classic_2*.json")
    minilm_cost = classic["systems"]["minilm_lr"]["cpu_cost_per_10k_usd"]
    out = {"timestamp": datetime.now().isoformat(timespec="seconds"), "overhead_tokens_assumed": OVERHEAD_TOKENS,
           "ticket_tokens_estimate": ticket_tokens, "prices_usd_per_m_tokens": llm.PRICES,
           "minilm_cost_per_10k_usd": minilm_cost, "minilm_source": classic["_file"],
           "minilm_note": "measured CPU seconds per ticket times an assumed $0.10 per vCPU-hour",
           "systems": {}}
    for sid in ("zeroshot_sonnet", "fewshot_haiku", "zeroshot_haiku", "retrieval_haiku"):
        res = _latest(f"llm_{sid}_*.json")
        sys_tokens = None
        if sid == "retrieval_haiku":
            sys_tokens = out["systems"]["zeroshot_haiku"]["mean_prompt_tokens_api_estimate"] - ticket_tokens
        s = price_run(res, ticket_tokens, sys_tokens)
        s["source"] = res["_file"]
        for k in ("cli_cost_per_10k_usd", "api_no_cache_per_10k_usd", "api_cached_per_10k_usd"):
            s[k.replace("per_10k_usd", "x_minilm")] = s[k] / minilm_cost
        out["systems"][sid] = s
    (RES / f"cost_basis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["systems"], indent=1))


if __name__ == "__main__":
    main()
