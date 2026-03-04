"""Main eval pipeline: load task -> prompt -> run -> parse -> score -> save."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from .stopping import StopConfig
from .sampling import sample_dataset


def extract_boxed(text: str) -> str:
    """Extract the last \\boxed{...} from model output."""
    if "\\boxed{" not in text:
        lines = text.strip().split("\n")
        return lines[-1].strip() if lines else ""
    start = text.rfind("\\boxed{") + len("\\boxed{")
    depth = 1
    end = start
    while end < len(text) and depth > 0:
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        end += 1
    return text[start:end - 1].strip()


def run_eval(
    *,
    dataset: list[dict[str, Any]] | Any,
    model: str,
    base_url: str = "http://localhost:8000/v1",
    system_prompt: str = "Solve the problem. Return ONLY the final answer inside \\boxed{}.",
    problem_key: str = "problem",
    answer_key: str = "answer",
    category_key: str = "problem_type",
    id_key: str = "problem_idx",
    stop_config: StopConfig | None = None,
    scorer: Callable[[str, str], bool] | None = None,
    extract_fn: Callable[[str], str] = extract_boxed,
    n_samples: int | None = None,
    seed: int = 42,
    output_dir: str | None = None,
    run_name: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run a full eval pipeline.

    Returns dict with results list and aggregate metrics.
    """
    from metrics import aggregate_metrics
    from metrics.sympy_equiv import sympy_equiv

    if stop_config is None:
        stop_config = StopConfig()

    if scorer is None:
        scorer = sympy_equiv

    items = sample_dataset(dataset, n=n_samples, seed=seed)
    client = OpenAI(base_url=base_url, api_key="unused")

    if run_name is None:
        run_name = f"{datetime.now().strftime('%Y-%m-%d_%H%M')}_{model.split('/')[-1]}"

    results = []
    correct = 0

    if verbose:
        print(f"Running eval: {len(items)} problems")
        print(f"Model: {model}")
        print(f"Config: temp={stop_config.temperature} max_tokens={stop_config.max_tokens}")
        print("=" * 70)

    for i, row in enumerate(items):
        idx = row.get(id_key, i)
        problem = row[problem_key]
        gt = row[answer_key]
        cats = row.get(category_key, [])

        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": problem},
                ],
                **stop_config.to_api_kwargs(),
            )
            content = resp.choices[0].message.content or ""
            tokens = resp.usage.completion_tokens
            finish = resp.choices[0].finish_reason
            error = None
        except Exception as e:
            content, tokens, finish, error = "", 0, "error", str(e)

        elapsed = time.time() - t0
        pred = extract_fn(content) if not error else ""
        match = scorer(pred, gt) if pred else False
        if match:
            correct += 1

        result = {
            "idx": idx,
            "problem_type": cats,
            "ground_truth": gt,
            "model_answer": pred,
            "correct": match,
            "tokens": tokens,
            "finish_reason": finish,
            "time_s": round(elapsed, 1),
        }
        if error:
            result["error"] = error
        results.append(result)

        if verbose:
            status = "correct" if match else ("ERROR" if error else "WRONG")
            print(f"  {idx:>3}. [{status:>7}]  pred={pred:<30}  gt={gt:<30}  ({tokens}tok, {elapsed:.1f}s)")

    agg = aggregate_metrics(results)

    if verbose:
        print("=" * 70)
        print(f"Accuracy: {agg['correct']}/{agg['n']} = {agg['accuracy']:.1%}")
        print(f"Avg tokens: {agg['avg_tokens']:.0f}")
        print(f"Avg latency: {agg['avg_latency_s']:.1f}s")
        print(f"Total time: {agg['total_time_s']:.0f}s")
        if agg.get("by_category"):
            print("\nBy category:")
            for cat, stats in agg["by_category"].items():
                print(f"  {cat:<20} {stats['correct']}/{stats['n']} = {stats['accuracy']:.0%}")

    if output_dir:
        out = Path(output_dir) / "runs" / run_name
        out.mkdir(parents=True, exist_ok=True)

        with open(out / "predictions.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

        with open(out / "metrics.json", "w") as f:
            json.dump(agg, f, indent=2)

        errors = [r for r in results if r.get("error")]
        if errors:
            with open(out / "errors.jsonl", "w") as f:
                for r in errors:
                    f.write(json.dumps(r) + "\n")

        summary_lines = [
            f"Model: {model}",
            f"Dataset: {len(items)} problems",
            f"Accuracy: {agg['correct']}/{agg['n']} = {agg['accuracy']:.1%}",
            f"Avg tokens: {agg['avg_tokens']:.0f}",
            f"Avg latency: {agg['avg_latency_s']:.1f}s",
        ]
        with open(out / "summary.txt", "w") as f:
            f.write("\n".join(summary_lines) + "\n")

        config = {
            "model": model,
            "base_url": base_url,
            "system_prompt": system_prompt,
            "stop_config": {
                "max_tokens": stop_config.max_tokens,
                "temperature": stop_config.temperature,
                "top_p": stop_config.top_p,
                "seed": stop_config.seed,
            },
            "n_problems": len(items),
            "run_name": run_name,
        }
        with open(out / "config.resolved.yaml", "w") as f:
            json.dump(config, f, indent=2)

        if verbose:
            print(f"\nOutputs saved to {out}/")

    return {"results": results, "metrics": agg}
