# fixed_point_core.py
from typing import Callable, List, Tuple
import math

def fixed_point_core(g: Callable, x0: float, tol: float = 1e-8, maxit: int = 100) -> Tuple[float, List[Tuple]]:
    def _to_scalar(v):
        try:
            return float(v)
        except Exception:
            try:
                return float(v.item())
            except Exception:
                raise ValueError("g(x) must return a scalar")

    x = float(x0)
    history = []
    for k in range(1, maxit + 1):
        try:
            gx = _to_scalar(g(x))
        except Exception:
            history.append((k, x, None))
            return x, history
        x_new = gx
        dx = abs(x_new - x)
        history.append((k, x_new, dx))
        if not (math.isfinite(x_new) and math.isfinite(dx)):
            return x_new, history
        if dx < tol:
            return x_new, history
        x = x_new
    return x, history
