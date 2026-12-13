"""One command for everything:  python -m triage.run --backend claude-cli   (or --backend api, needs ANTHROPIC_API_KEY)

Steps: fit and score classic systems, run both LLM systems on sample-400 (cached, so reruns are free), learning curve,
then the summary and charts. Every step writes a new timestamped file to results/.
"""
from __future__ import annotations

import argparse
import os

from . import analyze, run_classic, run_curve, run_llm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=os.environ.get("LLM_BACKEND", "api"), choices=["api", "claude-cli"])
    ap.add_argument("--chosen", default="minilm_lr")
    a = ap.parse_args()
    run_classic.main()
    run_curve.main()
    import json, sys
    from datetime import datetime
    from .queues import ROOT
    for sid in run_llm.SYSTEMS:
        res = run_llm.run(sid, a.backend)
        tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        (ROOT / "results" / f"llm_{sid}_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.argv = ["analyze", "--chosen", a.chosen]
    analyze.main()


if __name__ == "__main__":
    main()
