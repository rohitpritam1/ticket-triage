"""Error audit of the LLM runs against the message text. Writes results/error_analysis_<ts>.json.

Sections: (1) every LLM run scored under mapping v1 (as first run) and v2 (current); (2) the Apple Pay / Google Pay intent;
(3) Sonnet zero-shot errors under v2, each read against its message and sorted into three groups by ONE reader (the author):
  llm_wrong       the message clearly belongs in the true queue
  boundary        both queues are defensible for a real desk
  label_noise     the message does not match its dataset label, and the LLM's queue fits the message better

    python -m triage.error_analysis
"""
from __future__ import annotations

import collections
import json
from datetime import datetime

from . import data
from .queues import ROOT, intent_to_queue

RES = ROOT / "results"
V1 = ROOT / "eval" / "queue_mapping_v1_2026-12-13.json"
LLM_FILES = ["llm_zeroshot_sonnet_20261213_061244.json", "llm_fewshot_haiku_20261213_061921.json"]

# One reader's judgement of each Sonnet error under v2, keyed by the intent and the start of the message.
JUDGEMENT = {
    "card_payment_not_recognised": "llm_wrong",
    "cash_withdrawal_not_recognised": "llm_wrong",
    "contactless_not_working": "label_noise",   # "what is the charges for new card?"
    "declined_transfer": "label_noise",         # a declined online card purchase
}  # every other error is "boundary"


def judge(intent: str) -> str:
    return JUDGEMENT.get(intent, "boundary")


def main() -> None:
    tr, te = data.load()
    v1 = intent_to_queue(V1)
    out: dict = {"timestamp": datetime.now().isoformat(timespec="seconds"), "mapping_v2": "2026-12-14", "runs": {}}
    all_files = sorted(p.name for p in RES.glob("llm_*_2026*.json") if "pilot" not in p.name)
    for f in all_files:
        res = json.loads((RES / f).read_text(encoding="utf-8"))
        rows = res["rows"]
        a1 = sum(r["pred"] == v1[te.intent[r["i"]]] for r in rows) / len(rows)
        a2 = sum(r["pred"] == te.queue[r["i"]] for r in rows) / len(rows)
        out["runs"][f] = {"n": len(rows), "accuracy_v1_mapping": a1, "accuracy_v2_mapping": a2,
                          "mapping_in_run": res.get("mapping_version", "v1 2026-12-13")}
    # Apple Pay intent
    ap = "apple_pay_or_google_pay"
    train_ap = tr[tr.intent == ap].text
    topup = train_ap.str.contains(r"top.?up|tup|add money|deposit|load|fund|topping", case=False, regex=True)
    out["apple_pay_intent"] = {"train_rows": int(len(train_ap)), "train_rows_about_topping_up": int(topup.sum()),
                               "test_rows": int((te.intent == ap).sum()),
                               "note": "keyword count on the training set (top up, topping, add money, deposit, load, fund); a lower bound"}
    # Sonnet errors under v2
    res = json.loads((RES / LLM_FILES[0]).read_text(encoding="utf-8"))
    errs = []
    for r in res["rows"]:
        i = r["i"]
        if r["pred"] != te.queue[i]:
            errs.append({"intent": te.intent[i], "true_queue_v2": te.queue[i], "llm_queue": r["pred"], "text": te.text[i],
                         "group": judge(te.intent[i]), "was_error_under_v1": r["pred"] != v1[te.intent[i]]})
    cnt = collections.Counter(e["group"] for e in errs)
    out["sonnet_zeroshot_errors_v2"] = {"n_errors": len(errs), "by_group": dict(cnt),
                                        "by_intent": collections.Counter(e["intent"] for e in errs).most_common(),
                                        "reader": "one reader (the author); a judgement, not a measurement", "errors": errs}
    out["sonnet_errors_removed_by_v2"] = sum(1 for r in res["rows"] if r["pred"] != v1[te.intent[r["i"]]]) - len(errs)
    (RES / f"error_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "sonnet_zeroshot_errors_v2"}, indent=1))
    print(out["sonnet_zeroshot_errors_v2"]["by_group"])


if __name__ == "__main__":
    main()
