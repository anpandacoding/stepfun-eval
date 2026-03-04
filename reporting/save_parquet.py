"""Save results to Parquet format."""

from __future__ import annotations

from pathlib import Path


def save_parquet(results: list[dict], path: str | Path) -> None:
    import pandas as pd
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_parquet(path, index=False)
