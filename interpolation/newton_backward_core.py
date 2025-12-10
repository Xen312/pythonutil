# newton_backward_core.py
import numpy as np
import math

def newton_backward_core(x, y, X):
    """
    Newton's backward interpolation (equally spaced x).
    x, y: sequences
    X: point to interpolate
    """
    x = np.array(x, float)
    y = np.array(y, float)
    n = len(x)
    if n < 1:
        raise ValueError("Need at least one data point.")
    if n > 1 and not np.allclose(np.diff(x), x[1] - x[0]):
        raise ValueError("x must be equally spaced.")
    diff = np.zeros((n, n))
    diff[:, 0] = y
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            diff[i, j] = diff[i, j - 1] - diff[i - 1, j - 1]
    h = x[1] - x[0] if n > 1 else 1.0
    u = (X - x[-1]) / h
    res = diff[n - 1, 0]
    prod = 1.0
    for j in range(1, n):
        prod *= (u + j - 1)
        res += (prod * diff[n - 1, j]) / math.factorial(j)
    return float(res)