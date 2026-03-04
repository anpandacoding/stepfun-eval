"""Aggregate per-example results into per-task summary."""

from __future__ import annotations

from collections import defaultdict


def aggregate_metrics(
    results: list[dict],
    correct_key: str = "correct",
    category_key: str = "problem_type",
) -> dict:
    """Compute aggregate metrics from a list of per-example result dicts.

    Returns dict with overall stats and per-category breakdown.
    """
    n = len(results)
    if n == 0:
        return {"n": 0, "accuracy": 0.0}

    correct_list = [r.get(correct_key, False) for r in results]
    tokens_list = [r.get("tokens", 0) for r in results]
    time_list = [r.get("time_s", 0.0) for r in results]

    overall = {
        "n": n,
        "correct": sum(correct_list),
        "accuracy": sum(correct_list) / n,
        "avg_tokens": sum(tokens_list) / n,
        "avg_latency_s": sum(time_list) / n,
        "total_time_s": sum(time_list),
    }

    by_category: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        cats = r.get(category_key, [])
        if isinstance(cats, str):
            cats = [cats]
        for cat in cats:
            by_category[cat].append(r.get(correct_key, False))

    overall["by_category"] = {
        cat: {
            "n": len(scores),
            "correct": sum(scores),
            "accuracy": sum(scores) / len(scores),
        }
        for cat, scores in sorted(by_category.items())
    }

    return overall
