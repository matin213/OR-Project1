"""Initial basic feasible basis construction methods for transportation problems."""

from __future__ import annotations

from collections import deque
import numpy as np


def _validate_balance(s: np.ndarray, d: np.ndarray, tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    s_arr = np.asarray(s, dtype=float).copy()
    d_arr = np.asarray(d, dtype=float).copy()
    if np.any(s_arr < -tol) or np.any(d_arr < -tol):
        raise ValueError("Supplies and demands must be nonnegative.")
    if abs(float(np.sum(s_arr)) - float(np.sum(d_arr))) > tol:
        raise ValueError(
            f"Transportation problem is unbalanced: sum(s)={np.sum(s_arr)}, sum(d)={np.sum(d_arr)}."
        )
    return s_arr, d_arr


def northwest_corner(
    s: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Construct an initial BFS (X, basis) using the Northwest Corner Method.

    Maintains a spanning tree of exactly m + n - 1 basic cells, including zero-flow
    basic cells when simultaneous row/column exhaustion occurs.
    """
    s_rem, d_rem = _validate_balance(s, d)
    m, n = len(s_rem), len(d_rem)
    X = np.zeros((m, n), dtype=float)
    basis: list[tuple[int, int]] = []

    i, j = 0, 0
    total_basic = m + n - 1
    while len(basis) < total_basic:
        basis.append((i, j))
        qty = min(s_rem[i], d_rem[j])
        X[i, j] = qty
        s_rem[i] -= qty
        d_rem[j] -= qty

        if len(basis) == total_basic:
            break

        # Advance strictly one step (column or row) to preserve spanning tree of m+n-1 edges.
        if s_rem[i] <= 1e-12 and d_rem[j] <= 1e-12:
            if j < n - 1:
                j += 1
            else:
                i += 1
        elif s_rem[i] <= 1e-12 and i < m - 1:
            i += 1
        elif j < n - 1:
            j += 1
        else:
            i += 1

    return X, basis


def least_cost_method(
    C: np.ndarray, s: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Construct an initial BFS (X, basis) using the Least Cost Method.

    Sorts all routes once in ascending order of unit cost (row-major tie-break) and
    eliminates exactly one active row or column per step to guarantee a spanning tree
    of m + n - 1 routes even under degeneracy.
    """
    C_arr = np.asarray(C, dtype=float)
    s_rem, d_rem = _validate_balance(s, d)
    m, n = C_arr.shape
    if len(s_rem) != m or len(d_rem) != n:
        raise ValueError("Cost matrix dimensions do not match supply/demand lengths.")

    X = np.zeros((m, n), dtype=float)
    basis: list[tuple[int, int]] = []

    active_rows = np.ones(m, dtype=bool)
    active_cols = np.ones(n, dtype=bool)
    rem_rows = m
    rem_cols = n

    # Sort flat row-major indices stably by cost: O(mn log(mn)), fast even for 100x100
    flat_costs = C_arr.ravel(order="C")
    sorted_flat = np.argsort(flat_costs, kind="mergesort")

    total_basic = m + n - 1
    for flat_idx in sorted_flat:
        i = int(flat_idx // n)
        j = int(flat_idx % n)
        if not (active_rows[i] and active_cols[j]):
            continue

        basis.append((i, j))
        qty = min(s_rem[i], d_rem[j])
        X[i, j] = qty
        s_rem[i] -= qty
        d_rem[j] -= qty

        if len(basis) == total_basic:
            break

        # Eliminate strictly one active row or column so the remaining active subgrid stays connected
        if s_rem[i] <= 1e-12 and rem_rows > 1 and (d_rem[j] > 1e-12 or rem_cols == 1 or rem_rows >= rem_cols):
            active_rows[i] = False
            rem_rows -= 1
        elif d_rem[j] <= 1e-12 and rem_cols > 1:
            active_cols[j] = False
            rem_cols -= 1
        elif rem_rows > 1:
            active_rows[i] = False
            rem_rows -= 1
        else:
            active_cols[j] = False
            rem_cols -= 1

    return X, basis


def verify_spanning_tree(m: int, n: int, basis: list[tuple[int, int]]) -> bool:
    """Return True iff `basis` forms a spanning tree on the m+n bipartite graph."""
    if len(basis) != m + n - 1:
        return False
    if len(set(basis)) != len(basis):
        return False

    adj: list[list[int]] = [[] for _ in range(m + n)]
    for i, j in basis:
        if not (0 <= i < m and 0 <= j < n):
            return False
        u = i
        v = m + j
        adj[u].append(v)
        adj[v].append(u)

    visited = [False] * (m + n)
    queue = deque([0])
    visited[0] = True
    count = 0
    while queue:
        curr = queue.popleft()
        count += 1
        for nxt in adj[curr]:
            if not visited[nxt]:
                visited[nxt] = True
                queue.append(nxt)

    return count == m + n
