# trapezoidal_core.py
import numpy as np
from typing import Callable, Tuple

def trapezoidal_core(f: Callable, a: float, b: float, n: int) -> Tuple[float, np.ndarray, np.ndarray]:
    if n <= 0:
        raise ValueError("n must be positive")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    I = h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1])
    return float(I), x, y