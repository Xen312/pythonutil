# lu_decomposition_core.py
import numpy as np

def lu_decomposition_core(A):
    A = np.array(A, float)
    n = A.shape[0]
    P = np.eye(n)
    L = np.zeros((n, n))
    U = A.copy()

    for k in range(n):
        p = k + np.argmax(abs(U[k:, k]))
        if abs(U[p, k]) < 1e-14:
            raise np.linalg.LinAlgError("Singular matrix")
        if p != k:
            U[[k, p]] = U[[p, k]]
            P[[k, p]] = P[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
        L[k, k] = 1.0
        for i in range(k+1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return P, L, U

def lu_solve_core(A, b):
    P, L, U = lu_decomposition_core(A)
    Pb = P @ b
    n = len(b)

    # Forward solve Ly = Pb
    y = np.zeros(n)
    for i in range(n):
        y[i] = Pb[i] - np.dot(L[i, :i], y[:i])

    # Backward solve Ux = y
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x