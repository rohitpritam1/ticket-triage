"""Intent -> routing queue mapping. The source of truth is eval/queue_mapping.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAPPING_FILE = ROOT / "eval" / "queue_mapping.json"


def load_mapping(path: Path = MAPPING_FILE) -> tuple[dict[str, list[str]], dict[str, str]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d["queues"], d["descriptions"]


def intent_to_queue(path: Path = MAPPING_FILE) -> dict[str, str]:
    queues, _ = load_mapping(path)
    out: dict[str, str] = {}
    for q, intents in queues.items():
        for i in intents:
            if i in out:
                raise ValueError(f"intent {i} is mapped to two queues")
            out[i] = q
    return out


def queue_names(path: Path = MAPPING_FILE) -> list[str]:
    return list(load_mapping(path)[0])
