# false_position_core.py
from typing import Callable, List, Tuple
from core_utils import ensure_interval, sign_change


def false_position_core(f: Callable, a: float, b: float,
                        tol: float = 1e-6, maxit: int = 100) -> Tuple[float, List[Tuple]]:
    """
    Regula-Falsi (False Position) core.
    Returns (root, history) where history is list of (k, c, f(c), interval_width).
    """
    a, b = ensure_interval(a, b)
    if not sign_change(f, a, b):
        raise ValueError("f(a) and f(b) must have opposite signs")

    fa, fb = float(f(a)), float(f(b))

    # initialize c so static analyzers don't complain if loop is skipped
    c = 0.5 * (a + b)
    history: List[Tuple] = []

    for k in range(1, maxit + 1):
        denom = (fb - fa)
        if abs(denom) < 1e-14:
            # safeguard: fall back to midpoint if denominator too small
            c = 0.5 * (a + b)
        else:
            c = (a * fb - b * fa) / denom

        fc = float(f(c))
        width = abs(b - a)
        history.append((k, c, fc, width))

        if abs(fc) < 1e-12 or width / 2 <= tol:
            return c, history

        # update bracket and function values (avoid recomputing f(a)/f(b) unnecessarily)
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    return c, history
