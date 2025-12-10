# gauss_elimination_core.py
import numpy as np

def gauss_elimination_core(A, b):
    A = np.array(A, float)
    b = np.array(b, float)
    n = len(b)

    # Forward elimination
    for k in range(n-1):
        if abs(A[k, k]) < 1e-14:
            raise ZeroDivisionError("Zero pivot encountered!")
        for i in range(k+1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]

    # Back substitution
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]
    return x