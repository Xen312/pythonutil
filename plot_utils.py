# plot_utils.py
"""Small plotting helpers (matplotlib)."""

from typing import Sequence, Optional
import numpy as np
import matplotlib.pyplot as plt


def plot_function_with_points(f, a: float, b: float,
                              points: Optional[Sequence[float]] = None,
                              title: str = "f(x) with points",
                              show: bool = True):
    xs = np.linspace(a, b, 500)
    ys = f(xs)
    plt.figure(figsize=(8, 4.5))
    plt.plot(xs, ys, label="f(x)")
    plt.axhline(0, color="k", linewidth=0.6)
    if points:
        p = np.asarray(points)
        plt.plot(p, f(p), "ro--", label="iterations")
    plt.legend()
    plt.grid(True)
    plt.title(title)
    if show:
        plt.show()


def plot_iteration_trace(xs, fxs=None, title="Iteration trace", show: bool = True):
    plt.figure(figsize=(9, 3.6))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(xs) + 1), xs, "o-")
    plt.xlabel("Iteration"); plt.ylabel("x")
    plt.grid(True)
    if fxs is not None:
        plt.subplot(1, 2, 2)
        plt.plot(range(1, len(fxs) + 1), fxs, "o-")
        plt.xlabel("Iteration"); plt.ylabel("f(x)")
        plt.grid(True)
    plt.suptitle(title)
    if show:
        plt.show()


def plot_error(errors, title="Error vs Iteration", show: bool = True):
    plt.figure(figsize=(6, 3))
    plt.semilogy(range(1, len(errors) + 1), errors, "o-")
    plt.xlabel("Iteration"); plt.ylabel("Error (log)")
    plt.grid(True)
    plt.title(title)
    if show:
        plt.show()
