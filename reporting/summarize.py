"""Print formatted eval summary."""

from __future__ import annotations


def print_summary(metrics: dict, model: str = "") -> None:
    print("=" * 70)
    if model:
        print(f"Model: {model}")
    print(f"Accuracy: {metrics['correct']}/{metrics['n']} = {metrics['accuracy']:.1%}")
    print(f"Avg tokens: {metrics['avg_tokens']:.0f}")
    print(f"Avg latency: {metrics['avg_latency_s']:.1f}s")
    print(f"Total time: {metrics['total_time_s']:.0f}s")

    if metrics.get("by_category"):
        print("\nBy category:")
        for cat, stats in metrics["by_category"].items():
            bar = "█" * int(stats["accuracy"] * 20) + "░" * (20 - int(stats["accuracy"] * 20))
            print(f"  {cat:<20} {bar} {stats['correct']}/{stats['n']} = {stats['accuracy']:.0%}")
    print("=" * 70)
