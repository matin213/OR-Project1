"""Transportation problem solvers: Revised Simplex, MODI, Accelerated MODI, and CVXPY."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .initial_basis import least_cost_method, northwest_corner
from .model import build_reduced_lp, build_standard_lp


@dataclass
class SolveResult:
    """Standard container for transportation solver outputs and diagnostics."""

    X: np.ndarray
    obj: float
    u: np.ndarray
    v: np.ndarray
    basis: list[tuple[int, int]]
    iterations: int
    init_time: float
    opt_time: float
    total_time: float
    status: str
    history: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _resolve_initial_basis(
    C: np.ndarray,
    s: np.ndarray,
    d: np.ndarray,
    init_basis: list[tuple[int, int]] | None,
    init_X: np.ndarray | None,
    init_method: str,
) -> tuple[np.ndarray, list[tuple[int, int]], float]:
    if init_basis is not None and init_X is not None:
        return np.asarray(init_X, dtype=float).copy(), list(init_basis), 0.0

    t0 = time.perf_counter()
    method_key = init_method.lower()
    if method_key == "nwc":
        X0, b0 = northwest_corner(s, d)
    elif method_key == "lcm":
        X0, b0 = least_cost_method(C, s, d)
    else:
        raise ValueError(f"Unknown init_method '{init_method}'. Use 'nwc' or 'lcm'.")
    init_time = time.perf_counter() - t0
    return X0, b0, init_time


def _make_timeout_result(
    X: np.ndarray,
    C: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    basis: list[tuple[int, int]],
    iterations: int,
    init_time: float,
    opt_time: float,
    history: list[dict[str, Any]],
    meta: dict[str, Any],
) -> SolveResult:
    return SolveResult(
        X=X,
        obj=float(np.sum(C * X)),
        u=u,
        v=v,
        basis=basis,
        iterations=iterations,
        init_time=init_time,
        opt_time=opt_time,
        total_time=init_time + opt_time,
        status="timeout",
        history=history,
        meta=meta,
    )


def solve_revised_simplex(
    C: np.ndarray,
    s: np.ndarray,
    d: np.ndarray,
    init_basis: list[tuple[int, int]] | None = None,
    init_X: np.ndarray | None = None,
    init_method: str = "nwc",
    pricing: str = "bland",
    tol: float = 1e-9,
    time_limit: float = 60.0,
    stall_limit: int = 5,
    record_history: bool = False,
) -> SolveResult:
    """Solve the transportation LP using Revised Simplex with LU solves (no explicit inverse)."""
    C_arr = np.asarray(C, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    m, n = C_arr.shape

    X0, b0, init_time = _resolve_initial_basis(C_arr, s_arr, d_arr, init_basis, init_X, init_method)

    t_opt_start = time.perf_counter()
    A, b, c = build_standard_lp(C_arr, s_arr, d_arr)
    A_r, b_r = build_reduced_lp(A, b, drop_row=0)
    N_vars = m * n

    B_idx = [i * n + j for i, j in b0]
    in_basis = np.zeros(N_vars, dtype=bool)
    in_basis[B_idx] = True

    history: list[dict[str, Any]] = []
    iterations = 0
    stall_count = 0
    pricing_mode = pricing.lower()
    if pricing_mode not in ("bland", "dantzig"):
        raise ValueError(f"Unsupported pricing '{pricing}'. Use 'bland' or 'dantzig'.")

    while True:
        elapsed = time.perf_counter() - t_opt_start
        if elapsed > time_limit:
            X_curr = np.zeros((m, n), dtype=float)
            B = A_r[:, B_idx]
            lu, piv = lu_factor(B)
            xB = lu_solve((lu, piv), b_r)
            y_r = lu_solve((lu, piv), c[B_idx], trans=1)
            for pos, k in enumerate(B_idx):
                X_curr[k // n, k % n] = max(0.0, float(xB[pos]))
            u = np.concatenate([[0.0], y_r[: m - 1]])
            v = y_r[m - 1 :].copy()
            return _make_timeout_result(
                X_curr,
                C_arr,
                u,
                v,
                [(k // n, k % n) for k in B_idx],
                iterations,
                init_time,
                elapsed,
                history,
                {"pricing": pricing_mode},
            )

        B = A_r[:, B_idx]
        lu, piv = lu_factor(B)
        xB = lu_solve((lu, piv), b_r)
        y_r = lu_solve((lu, piv), c[B_idx], trans=1)

        N_idx = np.flatnonzero(~in_basis)
        rN = c[N_idx] - A_r[:, N_idx].T @ y_r
        obj = float(c[B_idx] @ xB)

        u = np.concatenate([[0.0], y_r[: m - 1]])
        v = y_r[m - 1 :].copy()

        neg_mask = rN < -tol
        if not np.any(neg_mask):
            if record_history:
                history.append(
                    {
                        "iter": iterations,
                        "basis": [(k // n + 1, k % n + 1) for k in B_idx],
                        "xB": xB.copy(),
                        "u": u.copy(),
                        "v": v.copy(),
                        "rN": {(int(k // n + 1), int(k % n + 1)): float(val) for k, val in zip(N_idx, rN)},
                        "entering": None,
                        "leaving": None,
                        "theta": None,
                        "obj": obj,
                    }
                )
            break

        use_bland = pricing_mode == "bland" or stall_count >= stall_limit
        if use_bland:
            enter = int(N_idx[np.flatnonzero(neg_mask)[0]])
        else:
            enter = int(N_idx[int(np.argmin(rN))])

        d_B = lu_solve((lu, piv), A_r[:, enter])
        pos_positions = np.flatnonzero(d_B > tol)
        if pos_positions.size == 0:
            raise RuntimeError("Unbounded LP encountered unexpectedly in transportation problem.")

        ratios = np.maximum(xB[pos_positions], 0.0) / d_B[pos_positions]
        min_ratio = float(np.min(ratios))
        tie_positions = pos_positions[np.abs(ratios - min_ratio) <= tol]

        # Always apply Bland's rule (smallest row-major basic variable index) on leaving ties
        leave_pos = int(min(tie_positions, key=lambda pos: B_idx[int(pos)]))
        leave_var = B_idx[leave_pos]
        theta = min_ratio

        if record_history:
            history.append(
                {
                    "iter": iterations,
                    "basis": [(k // n + 1, k % n + 1) for k in B_idx],
                    "xB": xB.copy(),
                    "u": u.copy(),
                    "v": v.copy(),
                    "rN": {(int(k // n + 1), int(k % n + 1)): float(val) for k, val in zip(N_idx, rN)},
                    "entering": (enter // n + 1, enter % n + 1),
                    "leaving": (leave_var // n + 1, leave_var % n + 1),
                    "theta": float(theta),
                    "obj": obj,
                }
            )

        if theta <= tol:
            stall_count += 1
        else:
            stall_count = 0

        in_basis[leave_var] = False
        in_basis[enter] = True
        B_idx[leave_pos] = enter
        iterations += 1

    opt_time = time.perf_counter() - t_opt_start
    X_opt = np.zeros((m, n), dtype=float)
    for pos, k in enumerate(B_idx):
        X_opt[k // n, k % n] = max(0.0, float(xB[pos]))

    return SolveResult(
        X=X_opt,
        obj=float(np.sum(C_arr * X_opt)),
        u=u,
        v=v,
        basis=[(k // n, k % n) for k in B_idx],
        iterations=iterations,
        init_time=init_time,
        opt_time=opt_time,
        total_time=init_time + opt_time,
        status="optimal",
        history=history,
        meta={"pricing": pricing_mode},
    )


def _compute_potentials_bfs(
    C: np.ndarray, adj: list[list[int]], m: int, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dual potentials u, v with u[0] = 0 via BFS on the spanning tree."""
    u = np.empty(m, dtype=float)
    v = np.empty(n, dtype=float)
    visited = [False] * (m + n)
    u[0] = 0.0
    visited[0] = True
    queue = deque([0])

    while queue:
        node = queue.popleft()
        if node < m:
            u_val = u[node]
            for nb in adj[node]:
                if not visited[nb]:
                    visited[nb] = True
                    v[nb - m] = C[node, nb - m] - u_val
                    queue.append(nb)
        else:
            j = node - m
            v_val = v[j]
            for nb in adj[node]:
                if not visited[nb]:
                    visited[nb] = True
                    u[nb] = C[nb, j] - v_val
                    queue.append(nb)

    return u, v


def _find_tree_path_bfs(adj: list[list[int]], src: int, dst: int, num_nodes: int) -> list[int]:
    """Return node sequence [src, ..., dst] along the unique tree path."""
    parent = [-1] * num_nodes
    parent[src] = src
    queue = deque([src])
    while queue:
        curr = queue.popleft()
        if curr == dst:
            break
        for nb in adj[curr]:
            if parent[nb] == -1:
                parent[nb] = curr
                queue.append(nb)

    path: list[int] = []
    cur = dst
    while cur != src:
        path.append(cur)
        cur = parent[cur]
    path.append(src)
    path.reverse()
    return path


def solve_modi(
    C: np.ndarray,
    s: np.ndarray,
    d: np.ndarray,
    init_basis: list[tuple[int, int]] | None = None,
    init_X: np.ndarray | None = None,
    init_method: str = "nwc",
    pricing: str = "dantzig",
    tol: float = 1e-9,
    time_limit: float = 60.0,
    stall_limit: int = 5,
    record_history: bool = False,
) -> SolveResult:
    """Solve the transportation problem using graph-based MODI (stepping-stone) method."""
    C_arr = np.asarray(C, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    m, n = C_arr.shape

    X, basis, init_time = _resolve_initial_basis(C_arr, s_arr, d_arr, init_basis, init_X, init_method)
    t_opt_start = time.perf_counter()

    num_nodes = m + n
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    is_basic = np.zeros((m, n), dtype=bool)
    for i, j in basis:
        adj[i].append(m + j)
        adj[m + j].append(i)
        is_basic[i, j] = True

    pricing_mode = pricing.lower()
    if pricing_mode not in ("bland", "dantzig"):
        raise ValueError(f"Unsupported pricing '{pricing}'. Use 'bland' or 'dantzig'.")

    iterations = 0
    stall_count = 0
    history: list[dict[str, Any]] = []

    while True:
        elapsed = time.perf_counter() - t_opt_start
        u, v = _compute_potentials_bfs(C_arr, adj, m, n)
        if elapsed > time_limit:
            current_basis = [(i, j) for i in range(m) for j in range(n) if is_basic[i, j]]
            return _make_timeout_result(
                X,
                C_arr,
                u,
                v,
                current_basis,
                iterations,
                init_time,
                elapsed,
                history,
                {"pricing": pricing_mode, "init_method": init_method},
            )

        R = C_arr - u[:, None] - v[None, :]
        R[is_basic] = 0.0

        use_bland = pricing_mode == "bland" or stall_count >= stall_limit
        neg_flat = np.flatnonzero(R.ravel(order="C") < -tol)
        if neg_flat.size == 0:
            if record_history:
                nonbasic_idx = np.flatnonzero(~is_basic.ravel(order="C"))
                R_flat = R.ravel(order="C")
                history.append(
                    {
                        "iter": iterations,
                        "basis": [(i + 1, j + 1) for i in range(m) for j in range(n) if is_basic[i, j]],
                        "u": u.copy(),
                        "v": v.copy(),
                        "rN": {(int(k // n + 1), int(k % n + 1)): float(R_flat[k]) for k in nonbasic_idx},
                        "entering": None,
                        "leaving": None,
                        "theta": None,
                        "obj": float(np.sum(C_arr * X)),
                    }
                )
            break

        if use_bland:
            enter_flat = int(neg_flat[0])
            i_e, j_e = divmod(enter_flat, n)
        else:
            enter_flat = int(np.argmin(R))
            i_e, j_e = divmod(enter_flat, n)

        # Unique path from retailer (m + j_e) to factory i_e; edges at even indices are in C^-
        path = _find_tree_path_bfs(adj, m + j_e, i_e, num_nodes)

        minus_edges: list[tuple[int, int]] = []
        plus_edges: list[tuple[int, int]] = []
        for idx in range(len(path) - 1):
            a, b = path[idx], path[idx + 1]
            edge = (a, b - m) if a < m else (b, a - m)
            if idx % 2 == 0:
                minus_edges.append(edge)
            else:
                plus_edges.append(edge)

        min_val = min(float(X[ei, ej]) for ei, ej in minus_edges)
        theta = max(0.0, min_val)
        leave_candidates = [edge for edge in minus_edges if abs(float(X[edge[0], edge[1]]) - min_val) <= tol]
        i_out, j_out = min(leave_candidates, key=lambda e: e[0] * n + e[1])

        if record_history:
            nonbasic_idx = np.flatnonzero(~is_basic.ravel(order="C"))
            R_flat = R.ravel(order="C")
            history.append(
                {
                    "iter": iterations,
                    "basis": [(i + 1, j + 1) for i in range(m) for j in range(n) if is_basic[i, j]],
                    "u": u.copy(),
                    "v": v.copy(),
                    "rN": {(int(k // n + 1), int(k % n + 1)): float(R_flat[k]) for k in nonbasic_idx},
                    "entering": (i_e + 1, j_e + 1),
                    "leaving": (i_out + 1, j_out + 1),
                    "theta": float(theta),
                    "obj": float(np.sum(C_arr * X)),
                }
            )

        if theta > 0.0:
            X[i_e, j_e] += theta
            for ei, ej in plus_edges:
                X[ei, ej] += theta
            for ei, ej in minus_edges:
                X[ei, ej] -= theta
                if X[ei, ej] < 0.0 and X[ei, ej] > -1e-11:
                    X[ei, ej] = 0.0
            X[i_out, j_out] = 0.0

        if theta <= tol:
            stall_count += 1
        else:
            stall_count = 0

        # Swap edges in tree adjacency list
        adj[i_out].remove(m + j_out)
        adj[m + j_out].remove(i_out)
        is_basic[i_out, j_out] = False

        adj[i_e].append(m + j_e)
        adj[m + j_e].append(i_e)
        is_basic[i_e, j_e] = True
        iterations += 1

    opt_time = time.perf_counter() - t_opt_start
    final_basis = [(i, j) for i in range(m) for j in range(n) if is_basic[i, j]]
    return SolveResult(
        X=X,
        obj=float(np.sum(C_arr * X)),
        u=u,
        v=v,
        basis=final_basis,
        iterations=iterations,
        init_time=init_time,
        opt_time=opt_time,
        total_time=init_time + opt_time,
        status="optimal",
        history=history,
        meta={"pricing": pricing_mode, "init_method": init_method},
    )


def _init_rooted_tree(
    C: np.ndarray, basis: list[tuple[int, int]], m: int, n: int
) -> tuple[list[int], list[int], list[list[int]], np.ndarray, np.ndarray]:
    """Build rooted tree (parent, depth, children) at root 0 and compute initial potentials."""
    num_nodes = m + n
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for i, j in basis:
        adj[i].append(m + j)
        adj[m + j].append(i)

    parent = [-1] * num_nodes
    depth = [0] * num_nodes
    children: list[list[int]] = [[] for _ in range(num_nodes)]
    u = np.empty(m, dtype=float)
    v = np.empty(n, dtype=float)

    parent[0] = 0
    u[0] = 0.0
    queue = deque([0])
    while queue:
        node = queue.popleft()
        d_next = depth[node] + 1
        for nb in adj[node]:
            if parent[nb] == -1:
                parent[nb] = node
                depth[nb] = d_next
                children[node].append(nb)
                if node < m:
                    v[nb - m] = C[node, nb - m] - u[node]
                else:
                    u[nb] = C[nb, node - m] - v[node - m]
                queue.append(nb)

    parent[0] = -1
    return parent, depth, children, u, v


def _refresh_potentials_from_root(
    C: np.ndarray, children: list[list[int]], m: int, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute exact potentials u, v by traversing the rooted spanning tree from node 0."""
    u = np.empty(m, dtype=float)
    v = np.empty(n, dtype=float)
    u[0] = 0.0
    stack = [0]
    while stack:
        node = stack.pop()
        if node < m:
            u_val = u[node]
            for ch in children[node]:
                v[ch - m] = C[node, ch - m] - u_val
                stack.append(ch)
        else:
            j = node - m
            v_val = v[j]
            for ch in children[node]:
                u[ch] = C[ch, j] - v_val
                stack.append(ch)
    return u, v


def solve_accelerated_modi(
    C: np.ndarray,
    s: np.ndarray,
    d: np.ndarray,
    init_basis: list[tuple[int, int]] | None = None,
    init_X: np.ndarray | None = None,
    init_method: str = "nwc",
    tol: float = 1e-9,
    time_limit: float = 60.0,
    stall_limit: int = 5,
    recompute_period: int = 500,
    record_history: bool = False,
) -> SolveResult:
    """Solve transportation problem using Accelerated MODI:
    1) Cyclical row-wise partial pricing (with full-sweep optimality certification)
    2) O(|C|) LCA-based cycle discovery on a rooted spanning tree
    3) Incremental subtree re-rooting and subtree potential updates (O(|T2|))
    4) Bland anti-cycling safeguard and periodic exact potential refresh.
    """
    C_arr = np.asarray(C, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    m, n = C_arr.shape

    X, basis, init_time = _resolve_initial_basis(C_arr, s_arr, d_arr, init_basis, init_X, init_method)
    t_opt_start = time.perf_counter()

    parent, depth, children, u, v = _init_rooted_tree(C_arr, basis, m, n)

    iterations = 0
    stall_count = 0
    row_ptr = 0
    history: list[dict[str, Any]] = []

    def _collect_basis() -> list[tuple[int, int]]:
        edges: list[tuple[int, int]] = []
        for node in range(1, m + n):
            p = parent[node]
            edges.append((p, node - m) if p < m else (node, p - m))
        return edges

    while True:
        elapsed = time.perf_counter() - t_opt_start
        if elapsed > time_limit:
            return _make_timeout_result(
                X,
                C_arr,
                u,
                v,
                _collect_basis(),
                iterations,
                init_time,
                elapsed,
                history,
                {"init_method": init_method, "variant": "accelerated_modi"},
            )

        if iterations > 0 and iterations % recompute_period == 0:
            u, v = _refresh_potentials_from_root(C_arr, children, m, n)

        use_bland = stall_count >= stall_limit
        i_e = -1
        j_e = -1
        r_e = 0.0

        if use_bland:
            for r in range(m):
                r_row = C_arr[r] - u[r] - v
                neg_cols = np.flatnonzero(r_row < -tol)
                for col in neg_cols:
                    j_cand = int(col)
                    if parent[m + j_cand] == r or parent[r] == m + j_cand:
                        continue
                    i_e, j_e = r, j_cand
                    r_e = float(r_row[j_cand])
                    break
                if i_e != -1:
                    break
        else:
            for k in range(m):
                r = (row_ptr + k) % m
                r_row = C_arr[r] - u[r] - v
                j_cand = int(np.argmin(r_row))
                rc_val = float(r_row[j_cand])
                if rc_val < -tol:
                    if parent[m + j_cand] == r or parent[r] == m + j_cand:
                        # Floating-point drift check: pick best nonbasic in this row
                        for j_alt in np.argsort(r_row):
                            j_alt_int = int(j_alt)
                            if r_row[j_alt_int] >= -tol:
                                break
                            if parent[m + j_alt_int] != r and parent[r] != m + j_alt_int:
                                i_e, j_e = r, j_alt_int
                                r_e = float(r_row[j_alt_int])
                                row_ptr = (r + 1) % m
                                break
                        if i_e != -1:
                            break
                    else:
                        i_e, j_e = r, j_cand
                        r_e = rc_val
                        row_ptr = (r + 1) % m
                        break

        if i_e == -1:
            # Certify exact optimality with freshly computed tree potentials
            u, v = _refresh_potentials_from_root(C_arr, children, m, n)
            R_full = C_arr - u[:, None] - v[None, :]
            for node in range(1, m + n):
                p = parent[node]
                if p < m:
                    R_full[p, node - m] = 0.0
                else:
                    R_full[node, p - m] = 0.0
            enter_flat = int(np.argmin(R_full))
            min_full = float(R_full.ravel(order="C")[enter_flat])
            if min_full >= -tol:
                if record_history:
                    history.append(
                        {
                            "iter": iterations,
                            "u": u.copy(),
                            "v": v.copy(),
                            "entering": None,
                            "leaving": None,
                            "theta": None,
                            "obj": float(np.sum(C_arr * X)),
                        }
                    )
                break
            # Drift had hidden an improving cell; pivot on it
            i_e, j_e = divmod(enter_flat, n)
            r_e = min_full

        # LCA cycle discovery
        f_node = i_e
        r_node = m + j_e
        a, b = f_node, r_node
        path_f: list[int] = []
        path_r: list[int] = []

        while depth[a] > depth[b]:
            path_f.append(a)
            a = parent[a]
        while depth[b] > depth[a]:
            path_r.append(b)
            b = parent[b]
        while a != b:
            path_f.append(a)
            a = parent[a]
            path_r.append(b)
            b = parent[b]

        # Minus edges are at even indices in both path_f and path_r
        min_val = float("inf")
        best_c_out = -1
        best_edge_key = 1 << 60
        leave_side = ""
        i_out, j_out = -1, -1

        for idx in range(0, len(path_f), 2):
            c_node = path_f[idx]
            p_node = parent[c_node]
            ei, ej = (c_node, p_node - m) if c_node < m else (p_node, c_node - m)
            val = float(X[ei, ej])
            key = ei * n + ej
            if val < min_val - tol or (abs(val - min_val) <= tol and key < best_edge_key):
                min_val = val
                best_c_out = c_node
                best_edge_key = key
                leave_side = "f"
                i_out, j_out = ei, ej

        for idx in range(0, len(path_r), 2):
            c_node = path_r[idx]
            p_node = parent[c_node]
            ei, ej = (c_node, p_node - m) if c_node < m else (p_node, c_node - m)
            val = float(X[ei, ej])
            key = ei * n + ej
            if val < min_val - tol or (abs(val - min_val) <= tol and key < best_edge_key):
                min_val = val
                best_c_out = c_node
                best_edge_key = key
                leave_side = "r"
                i_out, j_out = ei, ej

        theta = max(0.0, min_val)

        if record_history:
            history.append(
                {
                    "iter": iterations,
                    "u": u.copy(),
                    "v": v.copy(),
                    "entering": (i_e + 1, j_e + 1),
                    "leaving": (i_out + 1, j_out + 1),
                    "theta": float(theta),
                    "obj": float(np.sum(C_arr * X)),
                }
            )

        if theta > 0.0:
            X[i_e, j_e] += theta
            for idx, c_node in enumerate(path_f):
                p_node = parent[c_node]
                ei, ej = (c_node, p_node - m) if c_node < m else (p_node, c_node - m)
                if idx % 2 == 0:
                    X[ei, ej] -= theta
                    if X[ei, ej] < 0.0 and X[ei, ej] > -1e-11:
                        X[ei, ej] = 0.0
                else:
                    X[ei, ej] += theta
            for idx, c_node in enumerate(path_r):
                p_node = parent[c_node]
                ei, ej = (c_node, p_node - m) if c_node < m else (p_node, c_node - m)
                if idx % 2 == 0:
                    X[ei, ej] -= theta
                    if X[ei, ej] < 0.0 and X[ei, ej] > -1e-11:
                        X[ei, ej] = 0.0
                else:
                    X[ei, ej] += theta
            X[i_out, j_out] = 0.0

        if theta <= tol:
            stall_count += 1
        else:
            stall_count = 0

        # Incremental tree re-rooting and subtree potential update
        p_out = parent[best_c_out]
        children[p_out].remove(best_c_out)

        if leave_side == "f":
            e_T2, e_T1 = f_node, r_node
        else:
            e_T2, e_T1 = r_node, f_node

        chain: list[int] = []
        cur = e_T2
        while cur != best_c_out:
            chain.append(cur)
            cur = parent[cur]
        chain.append(best_c_out)

        for k in range(len(chain) - 1, 0, -1):
            hi = chain[k]
            lo = chain[k - 1]
            children[hi].remove(lo)
            parent[hi] = lo
            children[lo].append(hi)

        parent[e_T2] = e_T1
        children[e_T1].append(e_T2)

        delta_f = r_e if e_T2 < m else -r_e
        delta_r = -delta_f

        stack = [e_T2]
        while stack:
            node = stack.pop()
            depth[node] = depth[parent[node]] + 1
            if node < m:
                u[node] += delta_f
            else:
                v[node - m] += delta_r
            stack.extend(children[node])

        iterations += 1

    opt_time = time.perf_counter() - t_opt_start
    return SolveResult(
        X=X,
        obj=float(np.sum(C_arr * X)),
        u=u,
        v=v,
        basis=_collect_basis(),
        iterations=iterations,
        init_time=init_time,
        opt_time=opt_time,
        total_time=init_time + opt_time,
        status="optimal",
        history=history,
        meta={"init_method": init_method, "variant": "accelerated_modi"},
    )


def solve_cvxpy(
    C: np.ndarray,
    s: np.ndarray,
    d: np.ndarray,
    solver_name: str | None = None,
    time_limit: float = 60.0,
) -> SolveResult:
    """Reference LP solver using CVXPY."""
    import cvxpy as cp

    C_arr = np.asarray(C, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    m, n = C_arr.shape

    X = cp.Variable((m, n), nonneg=True)
    c_supply = cp.sum(X, axis=1) == s_arr
    c_demand = cp.sum(X, axis=0) == d_arr
    prob = cp.Problem(cp.Minimize(cp.sum(cp.multiply(C_arr, X))), [c_supply, c_demand])

    installed = cp.installed_solvers()
    if solver_name is None:
        if "HIGHS" in installed:
            chosen = "HIGHS"
        elif "SCIPY" in installed:
            chosen = "SCIPY"
        elif "CLARABEL" in installed:
            chosen = "CLARABEL"
        else:
            chosen = installed[0]
    else:
        chosen = solver_name

    t0 = time.perf_counter()
    solve_kwargs: dict[str, Any] = {"solver": chosen}
    if chosen == "SCIPY":
        solve_kwargs["scipy_options"] = {"method": "highs", "time_limit": time_limit}
    elif chosen == "HIGHS":
        solve_kwargs["time_limit"] = time_limit
    prob.solve(**solve_kwargs)
    opt_time = time.perf_counter() - t0

    X_val = np.maximum(np.asarray(X.value, dtype=float), 0.0)
    obj = float(np.sum(C_arr * X_val))

    u_raw = np.asarray(c_supply.dual_value, dtype=float).ravel()
    v_raw = np.asarray(c_demand.dual_value, dtype=float).ravel()

    # Align dual sign with Part B convention: max b^T y s.t. A^T y <= c
    y_pos = np.concatenate([u_raw, v_raw])
    y_neg = -y_pos
    b_vec = np.concatenate([s_arr, d_arr])
    if abs(float(b_vec @ y_neg) - obj) < abs(float(b_vec @ y_pos) - obj):
        u_dual, v_dual = -u_raw, -v_raw
    else:
        u_dual, v_dual = u_raw, v_raw

    # Shift dual potentials so u[0] == 0 (leaves u_i + v_j unchanged)
    shift = float(u_dual[0])
    u_dual = u_dual - shift
    v_dual = v_dual + shift

    solver_stats = prob.solver_stats
    solver_used = getattr(solver_stats, "solver_name", chosen)
    return SolveResult(
        X=X_val,
        obj=obj,
        u=u_dual,
        v=v_dual,
        basis=[],
        iterations=int(getattr(solver_stats, "num_iters", -1) or -1),
        init_time=0.0,
        opt_time=opt_time,
        total_time=opt_time,
        status=str(prob.status),
        history=[],
        meta={
            "solver_name": solver_used,
            "requested_solver": chosen,
            "installed_solvers": installed,
            "solve_time_internal": getattr(solver_stats, "solve_time", None),
        },
    )
