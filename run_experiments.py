"""Execute all numerical experiments for Parts C, D, and E, saving CSVs and PNG figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import (
    C_NOMINAL,
    D_NOMINAL,
    S_FAILURE,
    S_NOMINAL,
    build_production_failure_problem,
    build_standard_lp,
    evaluate_kkt_metrics,
    generate_balanced_instance,
    least_cost_method,
    northwest_corner,
    solve_accelerated_modi,
    solve_cvxpy,
    solve_modi,
    solve_revised_simplex,
)


def run_part_c_and_d_traces(results_dir: Path) -> None:
    """Save iteration-by-iteration traces for Part C nominal and Part D(d) degenerate example."""
    rs_nom = solve_revised_simplex(
        C_NOMINAL, S_NOMINAL, D_NOMINAL, init_method="nwc", pricing="bland", record_history=True
    )
    rows_c = []
    for rec in rs_nom.history:
        rows_c.append(
            {
                "iter": rec["iter"],
                "basis": str(rec["basis"]),
                "xB": str([round(float(val), 4) for val in rec["xB"]]),
                "u": str([round(float(val), 4) for val in rec["u"]]),
                "v": str([round(float(val), 4) for val in rec["v"]]),
                "rN": str({k: round(float(val), 4) for k, val in rec["rN"].items()}),
                "entering": str(rec["entering"]),
                "leaving": str(rec["leaving"]),
                "theta": rec["theta"],
                "obj": round(float(rec["obj"]), 6),
            }
        )
    pd.DataFrame(rows_c).to_csv(results_dir / "part_c_trace.csv", index=False)

    C_deg = np.array([[5.0, 2.0, 1.0], [8.0, 4.0, 6.0]])
    s_deg = np.array([10.0, 20.0])
    d_deg = np.array([10.0, 10.0, 10.0])
    modi_deg = solve_modi(C_deg, s_deg, d_deg, init_method="nwc", pricing="bland", record_history=True)
    rows_d = []
    for rec in modi_deg.history:
        rows_d.append(
            {
                "iter": rec["iter"],
                "basis": str(rec["basis"]),
                "u": str([round(float(val), 4) for val in rec["u"]]),
                "v": str([round(float(val), 4) for val in rec["v"]]),
                "rN": str({k: round(float(val), 4) for k, val in rec["rN"].items()}),
                "entering": str(rec["entering"]),
                "leaving": str(rec["leaving"]),
                "theta": rec["theta"],
                "obj": round(float(rec["obj"]), 6),
            }
        )
    pd.DataFrame(rows_d).to_csv(results_dir / "part_d_degenerate_trace.csv", index=False)


def run_part_e_a_validation(results_dir: Path) -> dict[str, str]:
    """Run Part E(a) nominal validation across all algorithms and compute KKT residuals."""
    A, b, c = build_standard_lp(C_NOMINAL, S_NOMINAL, D_NOMINAL)
    configs = [
        ("RevisedSimplex_NWC", lambda: solve_revised_simplex(C_NOMINAL, S_NOMINAL, D_NOMINAL, init_method="nwc", pricing="bland")),
        ("MODI_NWC", lambda: solve_modi(C_NOMINAL, S_NOMINAL, D_NOMINAL, init_method="nwc", pricing="bland")),
        ("MODI_LCM", lambda: solve_modi(C_NOMINAL, S_NOMINAL, D_NOMINAL, init_method="lcm", pricing="bland")),
        ("AccMODI_NWC", lambda: solve_accelerated_modi(C_NOMINAL, S_NOMINAL, D_NOMINAL, init_method="nwc")),
        ("AccMODI_LCM", lambda: solve_accelerated_modi(C_NOMINAL, S_NOMINAL, D_NOMINAL, init_method="lcm")),
        ("CVXPY", lambda: solve_cvxpy(C_NOMINAL, S_NOMINAL, D_NOMINAL)),
    ]

    rows = []
    cvx_meta: dict[str, str] = {}
    for name, fn in configs:
        # Warm-up call once for accurate timing of small nominal instance
        _ = fn()
        res = fn()
        y = np.concatenate([res.u, res.v])
        metrics = evaluate_kkt_metrics(A, b, c, res.X.ravel(), y)
        if name == "CVXPY":
            cvx_meta = {k: str(val) for k, val in res.meta.items()}
        rows.append(
            {
                "method": name,
                "status": res.status,
                "obj": res.obj,
                "iterations": res.iterations,
                "init_time_ms": res.init_time * 1e3,
                "opt_time_ms": res.opt_time * 1e3,
                "total_time_ms": res.total_time * 1e3,
                "eps_p": metrics["eps_p"],
                "eps_n": metrics["eps_n"],
                "eps_d": metrics["eps_d"],
                "eps_g": metrics["eps_g"],
                "shipment_matrix": json.dumps(np.round(res.X, 4).tolist()),
            }
        )

    pd.DataFrame(rows).to_csv(results_dir / "part_e_a_validation.csv", index=False)
    return cvx_meta


def run_part_e_b_scalability(results_dir: Path, figures_dir: Path, base_seed: int, time_limit: float) -> None:
    """Run Part E(b) scalability benchmark across sizes and 5 seeds (q..q+4)."""
    sizes = [5, 10, 25, 50, 100]
    seeds = [base_seed + k for k in range(5)]

    raw_rows = []
    for n_size in sizes:
        print(f"[Scalability] Running size m=n={n_size} ...")
        for seed in seeds:
            C, s, d = generate_balanced_instance(n_size, n_size, seed=seed)

            # Time initializers separately once per (size, seed)
            import time
            t0 = time.perf_counter()
            X_nwc, b_nwc = northwest_corner(s, d)
            t_nwc = time.perf_counter() - t0

            t0 = time.perf_counter()
            X_lcm, b_lcm = least_cost_method(C, s, d)
            t_lcm = time.perf_counter() - t0

            ref = solve_cvxpy(C, s, d, time_limit=time_limit)
            ref_obj = ref.obj

            raw_rows.append(
                {
                    "size": n_size,
                    "seed": seed,
                    "method": "CVXPY",
                    "status": ref.status,
                    "obj": ref.obj,
                    "rel_err": 0.0,
                    "iterations": ref.iterations,
                    "init_time_s": 0.0,
                    "opt_time_s": ref.opt_time,
                    "total_time_s": ref.total_time,
                }
            )

            solvers_to_run = [
                ("RevisedSimplex_NWC", lambda: solve_revised_simplex(C, s, d, init_basis=b_nwc, init_X=X_nwc, pricing="dantzig", time_limit=time_limit), t_nwc),
                ("MODI_NWC", lambda: solve_modi(C, s, d, init_basis=b_nwc, init_X=X_nwc, pricing="dantzig", time_limit=time_limit), t_nwc),
                ("MODI_LCM", lambda: solve_modi(C, s, d, init_basis=b_lcm, init_X=X_lcm, pricing="dantzig", time_limit=time_limit), t_lcm),
                ("AccMODI_NWC", lambda: solve_accelerated_modi(C, s, d, init_basis=b_nwc, init_X=X_nwc, time_limit=time_limit), t_nwc),
                ("AccMODI_LCM", lambda: solve_accelerated_modi(C, s, d, init_basis=b_lcm, init_X=X_lcm, time_limit=time_limit), t_lcm),
            ]

            for m_name, runner, init_t in solvers_to_run:
                res = runner()
                opt_t = res.opt_time
                tot_t = init_t + opt_t
                rel_err = (
                    abs(res.obj - ref_obj) / max(1.0, abs(ref_obj))
                    if res.status == "optimal"
                    else float("nan")
                )
                raw_rows.append(
                    {
                        "size": n_size,
                        "seed": seed,
                        "method": m_name,
                        "status": res.status,
                        "obj": res.obj,
                        "rel_err": rel_err,
                        "iterations": res.iterations,
                        "init_time_s": init_t,
                        "opt_time_s": opt_t,
                        "total_time_s": tot_t,
                    }
                )

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(results_dir / "part_e_b_scalability_raw.csv", index=False)

    summary_rows = []
    method_order = ["RevisedSimplex_NWC", "MODI_NWC", "MODI_LCM", "AccMODI_NWC", "AccMODI_LCM", "CVXPY"]
    for n_size in sizes:
        for m_name in method_order:
            sub = df_raw[(df_raw["size"] == n_size) & (df_raw["method"] == m_name)]
            failures = int((sub["status"] != "optimal").sum())
            ok = sub[sub["status"] == "optimal"]

            def _med_iqr(series: pd.Series) -> tuple[float, float]:
                if series.empty:
                    return float("nan"), float("nan")
                q25, q50, q75 = np.percentile(series.to_numpy(dtype=float), [25, 50, 75])
                return float(q50), float(q75 - q25)

            init_med, _ = _med_iqr(sub["init_time_s"])
            opt_med, opt_iqr = _med_iqr(ok["opt_time_s"] if not ok.empty else sub["opt_time_s"])
            tot_med, tot_iqr = _med_iqr(ok["total_time_s"] if not ok.empty else sub["total_time_s"])
            iter_med, iter_iqr = _med_iqr(ok["iterations"] if not ok.empty else sub["iterations"])
            max_err = float(ok["rel_err"].max()) if not ok.empty else float("nan")

            summary_rows.append(
                {
                    "size": n_size,
                    "method": m_name,
                    "n_runs": len(sub),
                    "failures": failures,
                    "median_init_s": init_med,
                    "median_opt_s": opt_med,
                    "iqr_opt_s": opt_iqr,
                    "median_total_s": tot_med,
                    "iqr_total_s": tot_iqr,
                    "median_iters": iter_med,
                    "iqr_iters": iter_iqr,
                    "max_rel_err": max_err,
                }
            )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(results_dir / "part_e_b_scalability_summary.csv", index=False)

    # Generate plots
    colors = {
        "RevisedSimplex_NWC": "#d62728",
        "MODI_NWC": "#1f77b4",
        "MODI_LCM": "#17becf",
        "AccMODI_NWC": "#2ca02c",
        "AccMODI_LCM": "#9467bd",
        "CVXPY": "#333333",
    }
    markers = {
        "RevisedSimplex_NWC": "s",
        "MODI_NWC": "o",
        "MODI_LCM": "^",
        "AccMODI_NWC": "D",
        "AccMODI_LCM": "P",
        "CVXPY": "X",
    }

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=200)
    for m_name in method_order:
        sub = df_sum[(df_sum["method"] == m_name) & (df_sum["failures"] < df_sum["n_runs"])]
        ax.errorbar(
            sub["size"],
            sub["median_opt_s"],
            yerr=sub["iqr_opt_s"] / 2.0,
            label=m_name,
            color=colors[m_name],
            marker=markers[m_name],
            linewidth=2.0,
            capsize=3,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Problem dimension m = n")
    ax.set_ylabel("Median optimization time (s, log scale, error bar = IQR/2)")
    ax.set_title("Scalability: Optimization Time vs. Problem Size (Seeds 391-395)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "scalability_time.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=200)
    for m_name in ["RevisedSimplex_NWC", "MODI_NWC", "MODI_LCM", "AccMODI_NWC", "AccMODI_LCM"]:
        sub = df_sum[(df_sum["method"] == m_name) & (df_sum["failures"] < df_sum["n_runs"])]
        ax.plot(
            sub["size"],
            sub["median_iters"],
            label=m_name,
            color=colors[m_name],
            marker=markers[m_name],
            linewidth=2.0,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Problem dimension m = n")
    ax.set_ylabel("Median pivot iterations (log scale)")
    ax.set_title("Pivot Iteration Count vs. Problem Size (Seeds 391-395)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "scalability_iterations.png")
    plt.close(fig)

    # Init vs Opt breakdown at n=50 and n=100 (grouped log-scale bars for clarity across 3 orders of magnitude)
    sub_large = df_sum[df_sum["size"].isin([50, 100]) & (df_sum["method"] != "CVXPY")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    width = 0.36
    for ax, n_val in zip(axes, [50, 100]):
        s_n = sub_large[sub_large["size"] == n_val]
        x_pos = np.arange(len(s_n))
        ax.bar(x_pos - width / 2, s_n["median_init_s"], width=width, label="Initialization Time", color="#ff7f0e")
        ax.bar(x_pos + width / 2, s_n["median_opt_s"], width=width, label="Optimization Time", color="#1f77b4")
        ax.set_yscale("log")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(s_n["method"], rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel("Median Time (s, log scale)")
        ax.set_title(f"Init vs. Optimization Time (m = n = {n_val})")
        ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "scalability_init_vs_opt.png")
    plt.close(fig)


def run_part_e_c_sensitivity(results_dir: Path, figures_dir: Path) -> None:
    """Solve production-failure problem for p in {5,10,15,20,25,30,40} using MODI and CVXPY."""
    p_values = [5, 10, 15, 20, 25, 30, 40]
    rows = []
    for p in p_values:
        C_bal, s_bal, d_bal = build_production_failure_problem(C_NOMINAL, S_FAILURE, D_NOMINAL, float(p))
        r_modi = solve_modi(C_bal, s_bal, d_bal, init_method="lcm", pricing="bland")
        r_cvx = solve_cvxpy(C_bal, s_bal, d_bal)

        ext_modi = float(np.sum(r_modi.X[3, :4]))
        ext_cvx = float(np.sum(r_cvx.X[3, :4]))
        unused_modi = float(np.sum(r_modi.X[:3, 4]))
        unused_cvx = float(np.sum(r_cvx.X[:3, 4]))

        rows.append(
            {
                "p": p,
                "modi_obj": r_modi.obj,
                "cvxpy_obj": r_cvx.obj,
                "abs_obj_diff": abs(r_modi.obj - r_cvx.obj),
                "modi_ext_qty": ext_modi,
                "cvxpy_ext_qty": ext_cvx,
                "modi_unused_cap": unused_modi,
                "cvxpy_unused_cap": unused_cvx,
                "modi_ext_by_retailer": json.dumps(np.round(r_modi.X[3, :4], 4).tolist()),
                "cvxpy_ext_by_retailer": json.dumps(np.round(r_cvx.X[3, :4], 4).tolist()),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "part_e_c_sensitivity.csv", index=False)

    # Dense grid for continuous concave piecewise curve
    p_grid = np.linspace(0, 42, 85)
    j_grid = []
    e_grid = []
    for p_val in p_grid:
        C_b, s_b, d_b = build_production_failure_problem(C_NOMINAL, S_FAILURE, D_NOMINAL, float(p_val))
        r = solve_modi(C_b, s_b, d_b, init_method="lcm")
        j_grid.append(r.obj)
        e_grid.append(float(np.sum(r.X[3, :4])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200)
    ax1.plot(p_grid, j_grid, "-", color="#4c72b0", alpha=0.65, linewidth=1.8, label="Exact J*(p) envelope")
    ax1.plot(df["p"], df["modi_obj"], "o", color="#1f77b4", markersize=7, label="MODI")
    ax1.plot(df["p"], df["cvxpy_obj"], "x", color="#d62728", markersize=8, markeredgewidth=2, label="CVXPY")
    ax1.set_xlabel("External procurement unit cost p")
    ax1.set_ylabel("Optimal total cost J*(p)")
    ax1.set_title("Optimal Cost vs. External Unit Cost p")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.step(p_grid, e_grid, where="mid", color="#2ca02c", alpha=0.6, linewidth=1.6, label="Piecewise step")
    ax2.plot(df["p"], df["modi_ext_qty"], "o", color="#1f77b4", markersize=7, label="MODI")
    ax2.plot(df["p"], df["cvxpy_ext_qty"], "x", color="#d62728", markersize=8, markeredgewidth=2, label="CVXPY")
    ax2.set_xlabel("External procurement unit cost p")
    ax2.set_ylabel("External procurement quantity")
    ax2.set_title("External Procurement Quantity vs. p")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "operational_sensitivity.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Optimal Transportation Project 1 experiments.")
    parser.add_argument("--seed", type=int, default=391, help="Base seed q (default: 391)")
    parser.add_argument("--time-limit", type=float, default=60.0, help="Per-run limit in seconds")
    args = parser.parse_args()

    results_dir = ROOT / "results"
    figures_dir = ROOT / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    run_part_c_and_d_traces(results_dir)
    cvx_meta = run_part_e_a_validation(results_dir)
    run_part_e_b_scalability(results_dir, figures_dir, base_seed=args.seed, time_limit=args.time_limit)
    run_part_e_c_sensitivity(results_dir, figures_dir)

    env_info = {
        "base_seed_q": args.seed,
        "seeds": [args.seed + k for k in range(5)],
        "time_limit_s": args.time_limit,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "cvxpy_version": cp.__version__,
        "cvxpy_installed_solvers": cp.installed_solvers(),
        "cvxpy_reference_meta": cvx_meta,
    }
    with open(results_dir / "seeds_and_env.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)

    print("All experiments completed successfully. Outputs saved in results/ and figures/.")


if __name__ == "__main__":
    main()
