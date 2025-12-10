# newton_raphson_core.py
from typing import Callable, List, Tuple
from core_utils import numeric_derivative


def newton_raphson_core(f: Callable, df: Callable = None, x0: float = 1.0,
                       tol: float = 1e-8, maxit: int = 100) -> Tuple[float, List[Tuple]]:
    x = x0
    history = []
    for k in range(1, maxit + 1):
        fx = float(f(x))
        dfx = float(df(x) if df is not None else numeric_derivative(f, x))
        if abs(dfx) < 1e-14:
            raise ZeroDivisionError("Derivative near zero")
        x_new = x - fx / dfx
        dx = abs(x_new - x)
        history.append((k, x_new, fx, dx))
        if dx < tol:
            return x_new, history
        x = x_new
    return x, history
