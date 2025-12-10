# euler_core.py
"""Explicit Euler integrator.
Signature: xs, ys = euler_core(f, x0, y0, x_end, h)
"""
from typing import Callable, Tuple
import numpy as np

def euler_core(f: Callable[[float, float], float],
               x0: float, y0: float,
               x_end: float, h: float) -> Tuple[np.ndarray, np.ndarray]:
    if h == 0:
        raise ValueError("h must be non-zero")
    span = x_end - x0
    if span == 0:
        return np.array([x0], dtype=float), np.array([y0], dtype=float)

    # determine positive number of steps and an h_actual with correct sign
    n = max(1, int(round(abs(span) / abs(h))))
    h_actual = span / n

    xs = np.empty(n + 1, dtype=float)
    ys = np.empty(n + 1, dtype=float)
    x, y = float(x0), float(y0)
    xs[0], ys[0] = x, y

    for i in range(1, n + 1):
        try:
            k1 = float(f(x, y))
        except Exception as exc:
            raise RuntimeError(f"f(x,y) must return a scalar; error at step {i}: {exc}") from exc
        y = y + h_actual * k1
        x = x + h_actual
        xs[i], ys[i] = x, y

    return xs, ys