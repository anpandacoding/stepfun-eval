"""Save results to JSONL format."""

from __future__ import annotations

import json
from pathlib import Path


def save_jsonl(results: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
