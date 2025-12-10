# secant_core.py
from typing import Callable, List, Tuple


def secant_core(f: Callable, x0: float, x1: float, tol: float = 1e-8, maxit: int = 100):
    history = []
    for k in range(1, maxit + 1):
        f0, f1 = float(f(x0)), float(f(x1))
        denom = f1 - f0
        if abs(denom) < 1e-14:
            raise ZeroDivisionError("Denominator too small")
        x2 = x1 - f1 * (x1 - x0) / denom
        dx = abs(x2 - x1)
        history.append((k, x2, float(f(x2)), dx))
        if dx < tol:
            return x2, history
        x0, x1 = x1, x2
    return x2, history