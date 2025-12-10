# rk4_core.py
"""Classical 4th-order Runge-Kutta integrator.
Signature: xs, ys = rk4_core(f, x0, y0, x_end, h)
"""
from typing import Callable, Tuple
import numpy as np

def rk4_core(f: Callable[[float, float], float],
             x0: float, y0: float,
             x_end: float, h: float) -> Tuple[np.ndarray, np.ndarray]:
    if h == 0:
        raise ValueError("h must be non-zero")
    span = x_end - x0
    if span == 0:
        return np.array([x0], dtype=float), np.array([y0], dtype=float)

    n = max(1, int(round(abs(span) / abs(h))))
    h_actual = span / n

    xs = np.empty(n + 1, dtype=float)
    ys = np.empty(n + 1, dtype=float)
    x, y = float(x0), float(y0)
    xs[0], ys[0] = x, y

    for i in range(1, n + 1):
        try:
            k1 = float(f(x, y))
            k2 = float(f(x + 0.5 * h_actual, y + 0.5 * h_actual * k1))
            k3 = float(f(x + 0.5 * h_actual, y + 0.5 * h_actual * k2))
            k4 = float(f(x + h_actual, y + h_actual * k3))
        except Exception as exc:
            raise RuntimeError(f"f(x,y) must return a scalar; error at step {i}: {exc}") from exc

        y = y + (h_actual / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
        x = x + h_actual
        xs[i], ys[i] = x, y

    return xs, ys