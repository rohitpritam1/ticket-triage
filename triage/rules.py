"""Baseline (a): hand-written keyword rules, the kind a support team writes first.

Each queue has a list of keywords or phrases. A ticket goes to the queue with the most keyword hits
(longer phrases count more). No hit at all goes to the default queue, the largest in the training set.
"""
from __future__ import annotations

import re

RULES: dict[str, list[str]] = {
    "card_orders_delivery": ["arrive", "arrival", "deliver", "delivery", "order a card", "order card", "physical card", "spare card",
                             "activate", "activation", "virtual card", "disposable", "expire", "expiry", "new card", "link", "how long",
                             "receive my card", "get a card", "get a virtual", "still waiting"],
    "card_usage_issues": ["not working", "doesn't work", "does not work", "declined", "rejected", "pending", "contactless",
                          "apple pay", "google pay", "atm", "wrong amount", "cash withdrawal", "payment", "won't work", "refused", "stuck"],
    "security_fraud": ["stolen", "lost", "fraud", "hacked", "compromised", "pin", "passcode", "blocked", "swallowed", "ate my card",
                       "didn't make", "did not make", "don't recognize", "don't recognise", "not recognise", "not recognize", "unauthorised",
                       "unauthorized", "someone", "suspicious", "identity theft", "phone"],
    "top_ups": ["top up", "top-up", "topup", "topping up", "top ups", "add money", "deposit", "cheque", "check deposit", "balance",
                "load", "fund my account", "auto top"],
    "transfers": ["transfer", "beneficiary", "recipient", "send money", "receive money", "sepa", "wire", "bank transfer",
                  "payee", "sort code", "iban", "incoming"],
    "fx_and_fees": ["exchange rate", "exchange", "currency", "fee", "fees", "charge", "charged", "commission", "extra", "rate",
                    "conversion", "convert", "cost"],
    "disputes_refunds": ["refund", "charged twice", "double", "twice", "duplicate", "dispute", "reverted", "reversed", "money back",
                         "cancel a payment"],
    "identity_and_account": ["verify", "verification", "identity", "id check", "proof", "source of funds", "selfie", "passport",
                             "personal details", "change my address", "change my name", "close my account", "delete my account",
                             "terminate", "close the account", "update my"],
    "product_info": ["age", "old do i", "countries", "country", "which currencies", "supported", "visa", "mastercard",
                     "accepted", "where can i use", "limit", "available in", "eligible", "can i use", "who can"],
}
DEFAULT_QUEUE = "top_ups"
_PATTERNS = {q: [(re.compile(r"\b" + re.escape(k) + (r"\b" if k[-1].isalpha() else ""), re.I), len(k.split())) for k in ks]
             for q, ks in RULES.items()}


def predict_one(text: str) -> str:
    best, best_score = DEFAULT_QUEUE, 0
    for q, pats in _PATTERNS.items():
        score = sum(w for p, w in pats if p.search(text))
        if score > best_score:
            best, best_score = q, score
    return best


def predict(texts) -> list[str]:
    return [predict_one(t) for t in texts]
