"""Symbolic equivalence for math expressions using sympy."""

from __future__ import annotations


def sympy_equiv(pred: str, gt: str, tol: float = 1e-9) -> bool:
    """Check if pred and gt are mathematically equivalent.

    Tries in order:
      1. String normalization
      2. LaTeX parsing + symbolic simplification
      3. Numeric evaluation
      4. Direct float comparison
    """
    from .exact_match import normalized_exact_match

    if normalized_exact_match(pred, gt):
        return True

    try:
        from sympy.parsing.latex import parse_latex
        from sympy import simplify, N
        p = parse_latex(pred)
        g = parse_latex(gt)
        if simplify(p - g) == 0:
            return True
        if abs(complex(N(p)) - complex(N(g))) < tol:
            return True
    except Exception:
        pass

    try:
        pf = float(eval(pred.replace("^", "**")))
        gf = float(eval(gt.replace("^", "**")))
        if abs(pf - gf) < tol:
            return True
    except Exception:
        pass

    return False
