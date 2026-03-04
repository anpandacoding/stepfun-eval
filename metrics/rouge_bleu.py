"""ROUGE and BLEU for summarization/generation tasks."""

from __future__ import annotations


def rouge_l(pred: str, gt: str) -> float:
    """Compute ROUGE-L F1 between pred and gt."""
    pred_tokens = pred.lower().split()
    gt_tokens = gt.lower().split()

    if not pred_tokens or not gt_tokens:
        return 0.0

    m, n = len(gt_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if gt_tokens[i - 1] == pred_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[m][n]
    precision = lcs / n if n > 0 else 0.0
    recall = lcs / m if m > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def bleu_1(pred: str, gt: str) -> float:
    """Compute unigram BLEU (BLEU-1) with brevity penalty."""
    import math
    from collections import Counter

    pred_tokens = pred.lower().split()
    gt_tokens = gt.lower().split()

    if not pred_tokens:
        return 0.0

    gt_counts = Counter(gt_tokens)
    pred_counts = Counter(pred_tokens)

    clipped = sum(min(pred_counts[w], gt_counts[w]) for w in pred_counts)
    precision = clipped / len(pred_tokens)

    bp = math.exp(1 - len(gt_tokens) / len(pred_tokens)) if len(pred_tokens) < len(gt_tokens) else 1.0
    return bp * precision
