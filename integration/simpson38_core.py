# simpson38_core.py
import numpy as np
from typing import Callable, Tuple

def simpson38_core(f: Callable, a: float, b: float, n: int):
    if n % 3 != 0:
        raise ValueError("n must be multiple of 3")
    x = np.linspace(a, b, n + 1); h = (b - a) / n
    I = 0.0
    for i in range(0, n, 3):
        I += (3 * h / 8) * (f(x[i]) + 3 * f(x[i + 1]) + 3 * f(x[i + 2]) + f(x[i + 3]))
    return float(I), x, f(x)