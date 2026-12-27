"""Mathematical formulation utilities for the balanced transportation LP."""

from __future__ import annotations

import numpy as np

# Nominal problem data from Project1.pdf (3 factories x 4 retailers)
C_NOMINAL = np.array(
    [
        [8.0, 6.0, 10.0, 9.0],
        [9.0, 12.0, 13.0, 7.0],
        [14.0, 9.0, 16.0, 5.0],
    ],
    dtype=float,
)
S_NOMINAL = np.array([35.0, 50.0, 40.0], dtype=float)
D_NOMINAL = np.array([30.0, 25.0, 40.0, 30.0], dtype=float)

# Production-failure supply vector (F2 supply drops from 50 to 35)
S_FAILURE = np.array([35.0, 35.0, 40.0], dtype=float)


def build_standard_lp(
    C: np.ndarray, s: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct standard LP matrices (A, b, c) using row-major vectorization.

    Decision vector x = [x_{11}, ..., x_{1n}, x_{21}, ..., x_{mn}]^T.
    Constraints: A x = b, x >= 0, minimizing c^T x.
    """
    C_arr = np.asarray(C, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    m, n = C_arr.shape
    if s_arr.shape != (m,) or d_arr.shape != (n,):
        raise ValueError(f"Dimension mismatch: C={C_arr.shape}, s={s_arr.shape}, d={d_arr.shape}")

    A = np.zeros((m + n, m * n), dtype=float)
    for i in range(m):
        A[i, i * n : (i + 1) * n] = 1.0
    for j in range(n):
        A[m + j, j :: n] = 1.0

    b = np.concatenate([s_arr, d_arr])
    c = C_arr.ravel(order="C").copy()
    return A, b, c


def build_reduced_lp(
    A: np.ndarray, b: np.ndarray, drop_row: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Remove one redundant equality constraint (default row 0 => u_1 = 0)."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    A_r = np.delete(A_arr, drop_row, axis=0)
    b_r = np.delete(b_arr, drop_row, axis=0)
    return A_r, b_r


def build_production_failure_problem(
    C: np.ndarray, s_fail: np.ndarray, d: np.ndarray, p: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform unbalanced production-failure problem into an (m+1)x(n+1) balanced problem.

    Adds an external supplier row (index m) with supply sum(d) and unit cost p to real
    retailers, and a dummy retailer column (index n) with demand sum(s_fail) and cost 0
    representing unused factory capacity (and slack of external supply).
    """
    C_arr = np.asarray(C, dtype=float)
    s_arr = np.asarray(s_fail, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    m, n = C_arr.shape

    C_bal = np.zeros((m + 1, n + 1), dtype=float)
    C_bal[:m, :n] = C_arr
    C_bal[m, :n] = float(p)
    # Dummy column (index n) has cost 0 for all factories and external supplier

    s_bal = np.concatenate([s_arr, [float(np.sum(d_arr))]])
    d_bal = np.concatenate([d_arr, [float(np.sum(s_arr))]])
    return C_bal, s_bal, d_bal


def evaluate_kkt_metrics(
    A: np.ndarray, b: np.ndarray, c: np.ndarray, x: np.ndarray, y: np.ndarray
) -> dict[str, float]:
    """Evaluate primal feasibility, nonnegativity, dual feasibility, and relative duality gap.

    Dual convention (Part B): max b^T y subject to A^T y <= c.
    """
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    c_arr = np.asarray(c, dtype=float)
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()

    primal_res = A_arr @ x_arr - b_arr
    eps_p = float(np.max(np.abs(primal_res))) if primal_res.size else 0.0
    eps_n = float(np.max(np.maximum(-x_arr, 0.0))) if x_arr.size else 0.0
    dual_res = A_arr.T @ y_arr - c_arr
    eps_d = float(np.max(np.maximum(dual_res, 0.0))) if dual_res.size else 0.0

    primal_obj = float(c_arr @ x_arr)
    dual_obj = float(b_arr @ y_arr)
    denom = max(1.0, abs(primal_obj), abs(dual_obj))
    eps_g = float(abs(primal_obj - dual_obj) / denom)

    return {
        "eps_p": eps_p,
        "eps_n": eps_n,
        "eps_d": eps_d,
        "eps_g": eps_g,
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
    }


def generate_balanced_instance(
    m: int,
    n: int,
    seed: int,
    w_low: int = 1,
    w_high: int = 20,
    c_low: int = 1,
    c_high: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a random balanced transportation instance from a nonnegative integer matrix W."""
    rng = np.random.default_rng(int(seed))
    W = rng.integers(w_low, w_high + 1, size=(m, n))
    s = W.sum(axis=1).astype(float)
    d = W.sum(axis=0).astype(float)
    C = rng.integers(c_low, c_high + 1, size=(m, n)).astype(float)
    return C, s, d
