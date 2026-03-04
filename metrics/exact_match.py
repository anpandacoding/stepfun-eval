"""Exact match with normalization."""

from __future__ import annotations

import re
import unicodedata


def _normalize(s: str) -> str:
    s = s.strip()
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r"\s+", " ", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace(" ", "")
    s = s.lower()
    return s


def exact_match(pred: str, gt: str) -> bool:
    return pred.strip() == gt.strip()


def normalized_exact_match(pred: str, gt: str) -> bool:
    return _normalize(pred) == _normalize(gt)
