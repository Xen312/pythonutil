# midpoint_core.py
import numpy as np
from typing import Callable, Tuple

def midpoint_core(f: Callable, a: float, b: float, n: int):
    if n <= 0:
        raise ValueError("n must be positive")
    h = (b - a) / n
    mids = np.linspace(a + h/2, b - h/2, n)
    vals = f(mids)
    return float(h * vals.sum()), mids, vals
