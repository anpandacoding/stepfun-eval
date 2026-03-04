"""Classification metrics: accuracy, macro-F1, confusion matrix."""

from __future__ import annotations

from collections import Counter


def accuracy(correct: list[bool]) -> float:
    if not correct:
        return 0.0
    return sum(correct) / len(correct)


def macro_f1(preds: list[str], gts: list[str], labels: list[str] | None = None) -> float:
    if labels is None:
        labels = sorted(set(preds + gts))

    f1s = []
    for label in labels:
        tp = sum(1 for p, g in zip(preds, gts) if p == label and g == label)
        fp = sum(1 for p, g in zip(preds, gts) if p == label and g != label)
        fn = sum(1 for p, g in zip(preds, gts) if p != label and g == label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)

    return sum(f1s) / len(f1s) if f1s else 0.0


def confusion_matrix(preds: list[str], gts: list[str], labels: list[str] | None = None) -> dict:
    if labels is None:
        labels = sorted(set(preds + gts))
    matrix = {g: Counter() for g in labels}
    for p, g in zip(preds, gts):
        if g in matrix:
            matrix[g][p] += 1
    return {g: dict(row) for g, row in matrix.items()}
