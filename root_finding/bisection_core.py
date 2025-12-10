# bisection_core.py
from typing import Callable, List, Tuple
from core_utils import ensure_interval, sign_change


def bisection_core(f: Callable, a: float, b: float, tol: float = 1e-6, maxit: int = 100) -> Tuple[float, List[Tuple]]:
    a, b = ensure_interval(a, b)
    if not sign_change(f, a, b):
        raise ValueError("f(a) and f(b) must have opposite signs")
    history = []
    for k in range(1, maxit + 1):
        c = 0.5 * (a + b)
        fc = float(f(c))
        err = 0.5 * (b - a)
        history.append((k, c, fc, err))
        if abs(fc) == 0 or err <= tol:
            return c, history
        if float(f(a)) * fc < 0:
            b = c
        else:
            a = c
    return 0.5 * (a + b), history