# core_utils.py
"""Parsing utilities, small helpers, and linear system input support for cores and main.py."""

from typing import Callable, Sequence, Tuple
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication_application
)

# Extend sympy parser with implicit multiplication and ^ support
_transformations = standard_transformations + (implicit_multiplication_application,)


# -------------------------------------------------------------------
# Expression parsing utilities
# -------------------------------------------------------------------

def parse_to_function(expr_str: str, var_names: Sequence[str] = ("x",)) -> Tuple[Callable, sp.Expr, Tuple]:
    """
    Parse a user expression into:
      (numpy-callable function, sympy expression, tuple of symbols).
    Supports ^ for power and implicit multiplication.

    Example:
        f, expr, syms = parse_to_function("x^2 - 4")
        f(2) -> 0
    """
    s = expr_str.replace("^", "**")
    syms = sp.symbols(" ".join(var_names))
    if not isinstance(syms, (list, tuple)):
        syms = (syms,)
    local = {name: sym for name, sym in zip(var_names, syms)}
    expr = parse_expr(s, local_dict=local, transformations=_transformations)
    func = sp.lambdify(syms if len(syms) > 1 else syms[0], expr, "numpy")
    return func, expr, tuple(syms)


def parse_to_function_xy(expr_str: str) -> Callable:
    """Shortcut: parse an expression in x and y into a numpy-callable function f(x, y)."""
    f, _, _ = parse_to_function(expr_str, var_names=("x", "y"))
    return f


# -------------------------------------------------------------------
# Interval helpers
# -------------------------------------------------------------------

def ensure_interval(a: float, b: float) -> Tuple[float, float]:
    """Return (min, max) of two bounds."""
    return (a, b) if a <= b else (b, a)


def sign_change(f: Callable, a: float, b: float) -> bool:
    """Check if function f changes sign between a and b."""
    return float(f(a)) * float(f(b)) < 0


# -------------------------------------------------------------------
# Linear algebra helpers
# -------------------------------------------------------------------

def parse_matrix(text: str) -> np.ndarray:
    """
    Parse matrix or vector from text.
    Rows separated by ';' or newlines, entries by space/comma.

    Example:
        "2 1; 3 -1" -> array([[2,1],[3,-1]])
    """
    rows = [r.strip() for r in text.strip().replace("\n", ";").split(";") if r.strip()]
    mat = [[float(x) for x in row.replace(",", " ").split()] for row in rows]
    return np.array(mat, dtype=float)


def get_linear_system():
    """
    Prompt user for a system of n equations in n unknowns.
    Returns (A, b) where A is coefficient matrix, b is constants vector.

    Example input for system:
        2x + y = 5
        3x - y = 4

    User enters:
        2 1 5
        3 -1 4
    """
    n = int(input("How many equations/unknowns? "))
    A = np.zeros((n, n), float)
    b = np.zeros(n, float)

    print("Enter coefficients followed by constant term for each equation:")
    for i in range(n):
        row = input(f"Eq {i+1} (a1 a2 ... an b): ").split()
        vals = [float(v) for v in row]
        if len(vals) != n + 1:
            raise ValueError(f"Expected {n+1} values, got {len(vals)}")
        A[i, :] = vals[:-1]
        b[i] = vals[-1]

    return A, b


# -------------------------------------------------------------------
# Miscellaneous helpers
# -------------------------------------------------------------------

def is_equally_spaced(xs: Sequence[float], tol: float = 1e-8) -> bool:
    """Check if points are equally spaced (within tolerance)."""
    xs = np.asarray(xs, dtype=float)
    if xs.size < 2:
        return True
    return np.allclose(np.diff(xs), np.diff(xs)[0], atol=tol)


def numeric_derivative(f: Callable, x: float, h: float = 1e-6) -> float:
    """Central difference approximation of derivative."""
    return float((f(x + h) - f(x - h)) / (2 * h))
