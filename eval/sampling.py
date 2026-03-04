"""Dataset sampling utilities."""

from __future__ import annotations

import random
from typing import Any


def sample_dataset(
    dataset: list[dict[str, Any]] | Any,
    n: int | None = None,
    seed: int = 42,
    stratify_key: str | None = None,
) -> list[dict]:
    """Sample N examples from a dataset, optionally stratified.

    Args:
        dataset: HF Dataset or list of dicts.
        n: Number of examples. None = use all.
        seed: Random seed for reproducibility.
        stratify_key: Key to stratify by (e.g. "problem_type").

    Returns:
        List of sampled dicts.
    """
    items = list(dataset)

    if n is None or n >= len(items):
        return items

    rng = random.Random(seed)

    if stratify_key is None:
        return rng.sample(items, n)

    buckets: dict[str, list[dict]] = {}
    for item in items:
        key_val = item.get(stratify_key, "unknown")
        if isinstance(key_val, list):
            key_val = key_val[0] if key_val else "unknown"
        buckets.setdefault(str(key_val), []).append(item)

    per_bucket = max(1, n // len(buckets))
    sampled = []
    for bucket_items in buckets.values():
        k = min(per_bucket, len(bucket_items))
        sampled.extend(rng.sample(bucket_items, k))

    if len(sampled) < n:
        remaining = [x for x in items if x not in sampled]
        sampled.extend(rng.sample(remaining, min(n - len(sampled), len(remaining))))

    return sampled[:n]
