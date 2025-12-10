# simpson13_core.py
import numpy as np
from typing import Callable, Tuple

def simpson13_core(f: Callable, a: float, b: float, n: int):
    if n % 2 != 0:
        raise ValueError("n must be even")
    x = np.linspace(a, b, n + 1); y = f(x); h = (b - a) / n
    I = (h / 3) * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-2:2].sum() + y[-1])
    return float(I), x, y
