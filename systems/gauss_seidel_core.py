# gauss_seidel_core.py
import numpy as np
from typing import Tuple, Optional

def gauss_seidel_core(A, b,
                      x0: Optional[object] = None,
                      tol: float = 1e-8,
                      maxit: int = 100) -> Tuple[np.ndarray, list]:
    """
    Gauss-Seidel iteration solver.

    Signature:
        x, history = gauss_seidel_core(A, b, x0=None, tol=1e-8, maxit=100)

    - A : (n,n) array-like
    - b : (n,) array-like
    - x0: optional initial guess (scalar, sequence length n, or None -> zeros)
    - tol: stopping tolerance on infinity-norm of update
    - maxit: maximum iterations

    Returns:
      x (numpy array), history (list of tuples (iter, x_copy, dx))
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = b.size
    if A.shape != (n, n):
        raise ValueError("A must be square and match length of b")

    # prepare initial guess
    if x0 is None:
        x = np.zeros(n, dtype=float)
    else:
        x0_arr = np.asarray(x0, dtype=float)
        if x0_arr.size == 1:
            x = np.full(n, float(x0_arr.item()), dtype=float)
        elif x0_arr.size == n:
            x = x0_arr.copy()
        else:
            raise ValueError(f"initial guess length {x0_arr.size} does not match n={n}")

    history = []

    # main iteration
    for k in range(1, maxit + 1):
        x_new = x.copy()
        for i in range(n):
            # compute sum of known terms
            s1 = np.dot(A[i, :i], x_new[:i])     # new values
            s2 = np.dot(A[i, i+1:], x[i+1:])     # old values
            denom = A[i, i]
            if abs(denom) < 1e-14:
                raise ZeroDivisionError(f"Zero (or tiny) pivot A[{i},{i}]={denom}")
            x_new[i] = (b[i] - s1 - s2) / denom

        dx = np.linalg.norm(x_new - x, ord=np.inf)
        history.append((k, x_new.copy(), float(dx)))
        x[:] = x_new

        if dx < tol:
            return x, history

    return x, history