# main.py
"""
Compact, robust two-level menu driver for numerical methods.
"""

import numpy as np
from core_utils import parse_to_function, ensure_interval, get_linear_system
import plot_utils as pu

# root-finders
from root_finding.bisection_core import bisection_core as bisec
from root_finding.false_position_core import false_position_core as falspos
from root_finding.fixed_point_core import fixed_point_core as fixedpt
from root_finding.newton_raphson_core import newton_raphson_core as newton
from root_finding.secant_core import secant_core as secant

# integration
from integration.trapezoidal_core import trapezoidal_core as trapz
from integration.simpson13_core import simpson13_core as sim13
from integration.simpson38_core import simpson38_core as sim38
from integration.midpoint_core import midpoint_core as midpt

# system of equations (use solver import for LU)
from systems.gauss_elimination_core import gauss_elimination_core as gauss_elim
from systems.gauss_seidel_core import gauss_seidel_core as gauss_seidel
from systems.lu_decomposition_core import lu_solve_core as lu_solve

# differential equations (all cores use standardized signature: (f, x0, y0, x_end, h))
from diffeq.euler_core import euler_core as euler
from diffeq.rk4_core import rk4_core as rk4
from diffeq.rk2_core import rk2_core as rk2

# interpolation
from interpolation.newton_forward_core import newton_forward_core as nfwd
from interpolation.newton_backward_core import newton_backward_core as nbwd


# ------------------- helpers -------------------

def ask_plot(default: bool = True) -> bool:
    ans = input("Plot? ([Y]/n): ").strip().lower()
    return ans != "n"


def get_fx(prompt: str = "f(x): "):
    """Return the vectorized lambdified f and the original string."""
    s = input(prompt).strip()
    f, _, _ = parse_to_function(s, var_names=("x",))
    return (lambda xx: f(xx)), s


def get_fxy(prompt: str = "f(x,y): "):
    s = input(prompt).strip()
    f, _, _ = parse_to_function(s, var_names=("x", "y"))
    return (lambda xx, yy: f(xx, yy)), s


def to_scalar(f_raw):
    """Wrap a numpy-capable f so scalar calls return Python floats."""
    def f_scalar(x):
        v = f_raw(x)
        try:
            return float(v)
        except Exception:
            arr = np.asarray(v)
            if arr.size == 1:
                return float(arr.item())
            raise ValueError("f returned array with length>1 for scalar input")
    return f_scalar


def to_scalar_xy(f_raw):
    """Wrap vectorized f(x,y) to return Python floats for scalar inputs."""
    def f_scalar(x, y):
        v = f_raw(x, y)
        try:
            return float(v)
        except Exception:
            arr = np.asarray(v)
            if arr.size == 1:
                return float(arr.item())
            raise ValueError("f(x,y) returned array with length>1 for scalar input")
    return f_scalar


def parse_vector_input(s: str):
    return [float(v) for v in s.replace(",", " ").split() if v.strip()]


# Flexible step / n parser with multiple_of constraint and forcing
def get_h_by_user(a: float, b: float, multiple_of: int = 1):
    """
    Ask user for step input and return (n, h_actual).
    User may enter:
      - a step size: e.g. 0.25
      - an explicit n: 'n=4' or 'n:4'
      - force an explicit n: 'n=4!' or 'n:4!'
    If multiple_of>1 and n % multiple_of != 0 the user is asked whether to
    auto-adjust n upward. If forced, the forced n is used (with a warning).
    """
    span = b - a
    raw = input("Enter step h (e.g. 0.25) or 'n=NN' to specify subintervals (use '!' to force): ").strip()
    forced = False
    if raw.lower().startswith(("n=", "n:")):
        token = raw.split("=", 1)[-1] if "=" in raw else raw.split(":", 1)[-1]
        if token.endswith("!"):
            forced = True
            token = token[:-1]
        try:
            n = int(token)
            if n <= 0:
                raise ValueError
        except Exception:
            raise ValueError("Invalid 'n' format. Use e.g. n=4, n:4 or n=4!")
    else:
        # parse as h (float)
        try:
            h = float(raw)
        except Exception:
            raise ValueError("Invalid step. Enter a positive number like 0.25 or 'n=4'.")
        if h <= 0:
            raise ValueError("h must be positive")
        # choose nearest integer number of subintervals (round is user-friendly)
        n = int(round(span / h))
        if n <= 0:
            n = 1

    # method-specific multiple-of constraint handling
    if multiple_of > 1 and (n % multiple_of != 0):
        if forced:
            print(f"Warning: forced n = {n} does not satisfy required multiple-of-{multiple_of} constraint.")
        else:
            print(f"Computed n = {n} but method requires n % {multiple_of} == 0.")
            ans = input(f"Auto-adjust n upward to next multiple of {multiple_of}? ([Y]/n): ").strip().lower()
            if ans != "n":
                rem = n % multiple_of
                n += (multiple_of - rem)
                print(f"Adjusted n -> {n}")
            else:
                print("Proceeding with original n (user choice).")

    h_actual = span / n
    print(f"Using n = {n}, h_actual = {h_actual:.6g}")
    return n, h_actual


# ------------------- Root-finding submenu -------------------

def submenu_root_finding():
    menu = ("Root-finding:\n"
            " 1 Bisection\n 2 False Position\n 3 Newton-Raphson\n 4 Secant\n 5 Fixed-Point\n 0 Back\n")
    while True:
        print(menu)
        choice = input("Choice: ").strip()
        if choice == "0":
            return
        try:
            if choice == "1":  # Bisection
                f_raw, _ = get_fx(); f = to_scalar(f_raw)
                a = float(input("a: ")); b = float(input("b: "))
                tol = float(input("tol [1e-6]: ") or 1e-6)
                root, hist = bisec(f, a, b, tol)
                print("root =", root)
                for rec in hist[-8:]:
                    k, c, fc, err = rec
                    print(f"iter {k}: c={c:.8g}, f(c)={fc:.4e}, err≈{err:.4e}")
                if ask_plot():
                    A, B = ensure_interval(a, b)
                    pu.plot_function_with_points(f_raw, A - 1, B + 1, [h[1] for h in hist], "Bisection")
            elif choice == "2":  # False Position
                f_raw, _ = get_fx(); f = to_scalar(f_raw)
                a = float(input("a: ")); b = float(input("b: "))
                tol = float(input("tol [1e-6]: ") or 1e-6)
                root, hist = falspos(f, a, b, tol)
                print("root =", root)
                for rec in hist[-8:]:
                    k, c, fc, width = rec
                    print(f"iter {k}: c={c:.8g}, f(c)={fc:.4e}, width={width:.4e}")
                if ask_plot():
                    A, B = ensure_interval(a, b)
                    pu.plot_function_with_points(f_raw, A - 1, B + 1, [h[1] for h in hist], "False Position")
            elif choice == "3":  # Newton-Raphson
                f_raw, _ = get_fx(); f = to_scalar(f_raw)
                if input("Provide derivative? (y/N): ").strip().lower() == "y":
                    dstr = input("f'(x): ").strip()
                    df_raw, _, _ = parse_to_function(dstr, var_names=("x",))
                    df = to_scalar(df_raw)
                else:
                    df = None
                x0 = float(input("x0: ")); tol = float(input("tol [1e-8]: ") or 1e-8)
                root, hist = newton(f, df, x0, tol)
                print("root =", root)
                for rec in hist[-8:]:
                    k, xk, fxk, dx = rec
                    print(f"iter {k}: x={xk:.8g}, f(x)={fxk:.4e}, |dx|={dx:.4e}")
                if ask_plot() and hist:
                    pu.plot_function_with_points(f_raw, min(h[1] for h in hist) - 1, max(h[1] for h in hist) + 1,
                                                 [h[1] for h in hist], "Newton-Raphson")
            elif choice == "4":  # Secant
                f_raw, _ = get_fx(); f = to_scalar(f_raw)
                x0 = float(input("x0: ")); x1 = float(input("x1: "))
                tol = float(input("tol [1e-8]: ") or 1e-8)
                root, hist = secant(f, x0, x1, tol)
                print("root =", root)
                for rec in hist[-8:]:
                    k, xk, fxk, dx = rec
                    print(f"iter {k}: x={xk:.8g}, f(x)={fxk:.4e}, |dx|={dx:.4e}")
                if ask_plot():
                    pu.plot_function_with_points(f_raw, min(x0, x1) - 1, max(x0, x1) + 1, [h[1] for h in hist], "Secant")
            elif choice == "5":  # Fixed-Point
                g_str = input("Enter g(x) for x = g(x): ").strip()
                g_raw, _, _ = parse_to_function(g_str, var_names=("x",))
                g = to_scalar(g_raw)
                x0 = float(input("x0: ")); tol = float(input("tol [1e-8]: ") or 1e-8)
                root, hist = fixedpt(g, x0, tol)
                print("fixed point (approx) =", root)
                for rec in hist[-8:]:
                    print(rec)
                if ask_plot():
                    pu.plot_function_with_points(lambda x: g(x) - x, root - 2, root + 2, [h[1] for h in hist], "Fixed-Point")
            else:
                print("Invalid choice")
        except KeyboardInterrupt:
            print("\nInterrupted — returning to root menu."); return
        except Exception as e:
            print("Error:", e)


# ------------------- Integration submenu -------------------

def submenu_integration():
    menu = ("Integration (enter h or n):\n"
            " 1 Trapezoidal\n 2 Simpson 1/3\n 3 Simpson 3/8\n 4 Midpoint\n 0 Back\n")
    while True:
        print(menu)
        choice = input("Choice: ").strip()
        if choice == "0":
            return
        try:
            f_raw, _ = get_fx()   # vectorized function used for integration/plotting
            a = float(input("a: ")); b = float(input("b: "))
            if choice == "1":
                n, h_actual = get_h_by_user(a, b, multiple_of=1)
                I, xs, ys = trapz(f_raw, a, b, n)
                print(f"n={n}, h_actual={h_actual:.6g}; Trapezoidal I={I}")
                if ask_plot(): pu.plot_function_with_points(f_raw, a, b, list(xs), "Trapezoidal")
            elif choice == "2":
                n, h_actual = get_h_by_user(a, b, multiple_of=2)
                I, xs, ys = sim13(f_raw, a, b, n)
                print(f"n={n}, h_actual={h_actual:.6g}; Simpson 1/3 I={I}")
                if ask_plot(): pu.plot_function_with_points(f_raw, a, b, list(xs), "Simpson 1/3")
            elif choice == "3":
                n, h_actual = get_h_by_user(a, b, multiple_of=3)
                I, xs, ys = sim38(f_raw, a, b, n)
                print(f"n={n}, h_actual={h_actual:.6g}; Simpson 3/8 I={I}")
                if ask_plot(): pu.plot_function_with_points(f_raw, a, b, list(xs), "Simpson 3/8")
            elif choice == "4":
                n, h_actual = get_h_by_user(a, b, multiple_of=1)
                I, mids, vals = midpt(f_raw, a, b, n)
                print(f"n={n}, h_actual={h_actual:.6g}; Midpoint I={I}")
                if ask_plot(): pu.plot_function_with_points(f_raw, a, b, list(mids), "Midpoint")
            else:
                print("Invalid choice")
        except KeyboardInterrupt:
            print("\nInterrupted — returning to integration menu."); return
        except Exception as e:
            print("Error:", e)


# ------------------- Linear algebra submenu -------------------

def submenu_syseq():
    menu = ("System of Equations:\n 1 Gauss elimination\n 2 Gauss-Seidel\n 3 LU solve\n 0 Back\n")
    while True:
        print(menu)
        choice = input("Choice: ").strip()
        if choice == "0":
            return
        try:
            if choice == "1":
                # use interactive system input helper
                A, b = get_linear_system()
                x = gauss_elim(A, b)
                print("x =", x)
            elif choice == "2":
                A, b = get_linear_system()
                guess = input("initial guess (or blank). Enter '0' or '0 0' etc: ").strip()
                x0 = None
                if guess:
                    vals = [float(v) for v in guess.replace(",", " ").split()]
                    x0 = np.array(vals, dtype=float)
                    # allow a single scalar guess (will be broadcast in core)
                    if x0.size != A.shape[0] and x0.size != 1:
                        raise ValueError(f"Initial guess must be length {A.shape[0]} or a single scalar")
                tol = float(input("tol [1e-8]: ") or 1e-8)
                maxit = int(input("maxit [200]: ") or 200)
                x, hist = gauss_seidel(A, b, x0, tol, maxit)
                print("x (approx) =", x)
                print("last iterations:", hist[-5:])
            elif choice == "3":
                A, b = get_linear_system()
                x = lu_solve(A, b)
                print("x =", x)
            else:
                print("Invalid choice")
        except KeyboardInterrupt:
            print("\nInterrupted — returning to linalg menu."); return
        except Exception as e:
            print("Error:", e)


# ------------------- ODE submenu (flexible stopping) -------------------

def _ask_stop_mode():
    print("Stopping options:")
    print(" 1 single step (use h)")
    print(" 2 target x (provide x_target and h OR n)")
    print(" 3 n steps (provide n and h OR x_end)")
    print(" 4 provide x_end and h (interval style)")
    choice = input("Choice (1-4): ").strip()
    if choice == "1":
        h = float(input("h (step size): "))
        return {"mode": "single", "h": h}
    if choice == "2":
        x_target = float(input("x_target: "))
        raw = input("Provide h or n? (enter like h=0.1 or n=2): ").strip()
        if raw.startswith(("n=", "n:")):
            n = int(raw.split("=", 1)[-1].split(":", 1)[-1])
            return {"mode": "target_n", "x_target": x_target, "n": n}
        else:
            h = float(raw.split("=", 1)[-1]) if "=" in raw or ":" in raw else float(raw)
            return {"mode": "target_h", "x_target": x_target, "h": h}
    if choice == "3":
        n = int(input("n (number of steps): "))
        raw = input("Provide h or x_end? (h=0.1 or x_end=1.0): ").strip()
        if raw.startswith(("x_end=", "x_end:")):
            x_end = float(raw.split("=", 1)[-1].split(":", 1)[-1])
            return {"mode": "n_xend", "n": n, "x_end": x_end}
        else:
            h = float(raw.split("=", 1)[-1]) if "=" in raw or ":" in raw else float(raw)
            return {"mode": "n_h", "n": n, "h": h}
    if choice == "4":
        x_end = float(input("x_end: "))
        raw = input("Provide h or n? (h=0.1 or n=4): ").strip()
        if raw.startswith(("n=", "n:")):
            n = int(raw.split("=", 1)[-1].split(":", 1)[-1])
            return {"mode": "end_n", "x_end": x_end, "n": n}
        else:
            h = float(raw.split("=", 1)[-1]) if "=" in raw or ":" in raw else float(raw)
            return {"mode": "end_h", "x_end": x_end, "h": h}
    raise ValueError("Invalid choice")


def _normalize_stop(x0, choice):
    """
    Normalize the user's stop specification into (x_end, n, h_actual).
    """
    mode = choice["mode"]
    if mode == "single":
        h = float(choice["h"]); n = 1; x_end = x0 + h; h_actual = h
    elif mode == "target_h":
        x_end = float(choice["x_target"]); span = x_end - x0
        h = float(choice["h"]); n = int(round(span / h)) or 1; h_actual = span / n
    elif mode == "target_n":
        x_end = float(choice["x_target"]); n = int(choice["n"]); h_actual = (x_end - x0) / n
    elif mode == "n_h":
        n = int(choice["n"]); h = float(choice["h"]); x_end = x0 + n * h; h_actual = h
    elif mode == "n_xend":
        n = int(choice["n"]); x_end = float(choice["x_end"]); h_actual = (x_end - x0) / n
    elif mode == "end_h":
        x_end = float(choice["x_end"]); span = x_end - x0
        h = float(choice["h"]); n = int(round(span / h)) or 1; h_actual = span / n
    elif mode == "end_n":
        n = int(choice["n"]); x_end = float(choice["x_end"]); h_actual = (x_end - x0) / n
    else:
        raise ValueError("Unknown mode")
    return float(x_end), int(n), float(h_actual)


def submenu_diffeq():
    menu = ("Differential Equations:\n 1 Euler\n 2 RK2 (midpoint)\n 3 RK4\n 0 Back\n")
    while True:
        print(menu)
        c = input("Choice: ").strip()
        if c == "0":
            return
        try:
            f_raw_xy, _ = get_fxy()
            f_xy = to_scalar_xy(f_raw_xy)  # scalar wrapper for ODE cores
            x0 = float(input("x0: ")); y0 = float(input("y0: "))
            choice = _ask_stop_mode()
            x_end, n_steps, h_actual = _normalize_stop(x0, choice)
            # All ODE cores standardized to (f, x0, y0, x_end, h)
            if c == "1":   # Euler
                xs, ys = euler(f_xy, x0, y0, x_end, h_actual)
            elif c == "2": # RK2
                xs, ys = rk2(f_xy, x0, y0, x_end, h_actual)
            elif c == "3": # RK4
                xs, ys = rk4(f_xy, x0, y0, x_end, h_actual)
            else:
                print("Invalid choice"); continue
            for xi, yi in zip(xs, ys):
                print(f"{xi:.6f}\t{yi:.6f}")
            if ask_plot():
                import matplotlib.pyplot as plt
                plt.plot(xs, ys, marker="o"); plt.grid(True); plt.show()
        except KeyboardInterrupt:
            print("\nInterrupted — returning to ODE menu."); return
        except Exception as e:
            print("Error:", e)


# ------------------- Interpolation submenu -------------------

def submenu_interp():
    menu = ("Interpolation:\n 1 Newton forward\n 2 Newton backward\n 0 Back\n")
    while True:
        print(menu)
        choice = input("Choice: ").strip()
        if choice == "0":
            return
        try:
            if choice == "1":
                xs = parse_vector_input(input("x values (equally spaced): "))
                ys = parse_vector_input(input("y values: "))
                X = float(input("target X: "))
                print("Y =", nfwd(xs, ys, X))
            elif choice == "2":
                xs = parse_vector_input(input("x values (equally spaced): "))
                ys = parse_vector_input(input("y values: "))
                X = float(input("target X: "))
                print("Y =", nbwd(xs, ys, X))
            else:
                print("Invalid choice")
        except KeyboardInterrupt:
            print("\nInterrupted — returning to interp menu."); return
        except Exception as e:
            print("Error:", e)


# ------------------- Top-level menu -------------------

def main_menu():
    top = ("Categories:\n"
           " 1 Root-finding\n 2 Integration\n 3 System of Equations\n 4 Differential Equations\n 5 Interpolation\n 0 Exit\n")
    actions = {
        "1": submenu_root_finding,
        "2": submenu_integration,
        "3": submenu_syseq,
        "4": submenu_diffeq,
        "5": submenu_interp,
    }
    while True:
        print(top)
        ch = input("Select category: ").strip()
        if ch == "0":
            print("Goodbye."); break
        action = actions.get(ch)
        if action:
            try:
                action()
            except KeyboardInterrupt:
                print("\nInterrupted — returning to main menu.")
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main_menu()
