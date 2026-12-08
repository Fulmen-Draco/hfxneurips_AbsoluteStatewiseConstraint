"""
Analysis and Figure 12 reproduction script for the ASCPO Monotonic-Descent
ablation study.

Evaluates the claim:
    "The monotonic-descent cost-value loss accelerates near-zero cost
    convergence and reduces cost rate within ASCPO on the four Figure 12 tasks."

Outputs:
    1. `fig12_reproduction.png` & `.pdf`: 3x4 learning-curve grid comparing
       ASCPO (w/o monotonic-descent) vs. ASCPO (w/ monotonic-descent, Eq. 34)
       on Episode Return (`EpRet`), Episode Cost (`EpCost`), and Cost Rate
       (`CostRate`) across the four Figure 12 tasks.
    2. `fig12_diagnostics.png`: 2x4 diagnostic grid showing `EpMaxCost` and
       `MonotonicViolation` across training.
    3. `claim_verification_summary.csv` & `claim_verification_report.md`:
       per-task quantitative metrics including:
         - Epochs/steps to near-zero cost convergence (for thresholds 0.5, 0.1, 0.05)
         - Final CostRate and CostRate AUC (mean +/- std, % reduction, Welch t-test p-value)
         - Final EpCost, EpMaxCost, EpViolationRate, and EpRet
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.fig12_monotonic_descent.config import (  # noqa: E402
    CONVERGENCE_COST_THRESHOLDS,
    CONVERGENCE_ROLLING_WINDOW,
    CONVERGENCE_SUSTAIN_EPOCHS,
    FIG12_TASKS,
    FIG12_VARIANTS,
    TaskSpec,
    VariantSpec,
)


def smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    """Apply centered moving-average smoothing matching upstream plot.py."""
    if window <= 1 or len(values) < 2:
        return values.astype(float)
    kernel = np.ones(window, dtype=float)
    denom = np.convolve(np.ones(len(values), dtype=float), kernel, mode="same")
    return np.convolve(values.astype(float), kernel, mode="same") / denom


def compute_convergence_epoch(
    epochs: np.ndarray,
    costs: np.ndarray,
    threshold: float,
    rolling_window: int = CONVERGENCE_ROLLING_WINDOW,
    sustain_epochs: int = CONVERGENCE_SUSTAIN_EPOCHS,
) -> Optional[int]:
    """
    Return the first epoch at which the rolling mean of `costs` drops to
    <= `threshold` and stays <= `threshold` for `sustain_epochs` consecutive
    epochs. Returns None if never achieved.
    """
    if len(costs) < sustain_epochs:
        return None
    smoothed = pd.Series(costs).rolling(window=rolling_window, min_periods=1).mean().to_numpy()
    below = smoothed <= threshold
    for i in range(len(below) - sustain_epochs + 1):
        if np.all(below[i : i + sustain_epochs]):
            return int(epochs[i])
    return None


def discover_runs(
    log_dir: Path,
    tasks: List[TaskSpec],
    variants: List[VariantSpec],
) -> Dict[Tuple[str, str], List[pd.DataFrame]]:
    """
    Walk `log_dir` and group `progress.txt` DataFrames by `(task_id, variant_name)`.
    """
    grouped: Dict[Tuple[str, str], List[pd.DataFrame]] = {
        (t.task_id, v.name): [] for t in tasks for v in variants
    }

    if not log_dir.exists():
        return grouped

    for progress_path in sorted(log_dir.rglob("progress.txt")):
        run_dir = progress_path.parent
        config_path = run_dir / "config.json"
        exp_name = run_dir.parent.name
        if config_path.exists():
            try:
                with config_path.open("r", encoding="utf-8") as f:
                    cfg = json.load(f)
                exp_name = cfg.get("exp_name", exp_name)
            except Exception:
                pass

        matched_task = next((t.task_id for t in tasks if exp_name.startswith(t.task_id)), None)
        if matched_task is None:
            continue

        matched_variant = None
        for v in variants:
            if f"_{v.exp_tag}_" in exp_name or exp_name.endswith(f"_{v.exp_tag}"):
                matched_variant = v.name
                break
        if matched_variant is None:
            continue

        try:
            df = pd.read_table(progress_path)
        except Exception as exc:
            print(f"[WARN] Could not parse {progress_path}: {exc}")
            continue

        grouped[(matched_task, matched_variant)].append(df)

    return grouped


def summarize_variant(dfs: List[pd.DataFrame], final_window: int = 10) -> Dict[str, object]:
    """Compute per-seed and aggregate summary statistics for one (task, variant)."""
    if not dfs:
        return {"n_seeds": 0}

    final_cost_rates = []
    auc_cost_rates = []
    final_ep_costs = []
    final_ep_max_costs = []
    final_ep_rets = []
    final_viol_rates = []
    final_mono_viols = []
    conv_epochs: Dict[float, List[float]] = {th: [] for th in CONVERGENCE_COST_THRESHOLDS}
    conv_achieved: Dict[float, int] = {th: 0 for th in CONVERGENCE_COST_THRESHOLDS}

    for df in dfs:
        epochs = df["Epoch"].to_numpy()
        cost_rate = df["CostRate"].to_numpy()
        ep_cost = df["EpCost"].to_numpy()
        ep_ret = df["EpRet"].to_numpy()

        final_cost_rates.append(float(cost_rate[-1]))
        auc_cost_rates.append(float(np.mean(cost_rate)))
        final_ep_costs.append(float(np.mean(ep_cost[-final_window:])))
        final_ep_rets.append(float(np.mean(ep_ret[-final_window:])))

        if "EpMaxCost" in df.columns:
            final_ep_max_costs.append(float(np.mean(df["EpMaxCost"].to_numpy()[-final_window:])))
        if "EpViolationRate" in df.columns:
            final_viol_rates.append(
                float(np.mean(df["EpViolationRate"].to_numpy()[-final_window:]))
            )
        if "MonotonicViolation" in df.columns:
            final_mono_viols.append(
                float(np.mean(df["MonotonicViolation"].to_numpy()[-final_window:]))
            )

        for th in CONVERGENCE_COST_THRESHOLDS:
            ep = compute_convergence_epoch(epochs, ep_cost, threshold=th)
            if ep is not None:
                conv_epochs[th].append(float(ep))
                conv_achieved[th] += 1

    return {
        "n_seeds": len(dfs),
        "final_cost_rate": final_cost_rates,
        "auc_cost_rate": auc_cost_rates,
        "final_ep_cost": final_ep_costs,
        "final_ep_max_cost": final_ep_max_costs,
        "final_ep_ret": final_ep_rets,
        "final_viol_rate": final_viol_rates,
        "final_mono_viol": final_mono_viols,
        "conv_epochs": conv_epochs,
        "conv_achieved": conv_achieved,
    }


def welch_p_value(a: List[float], b: List[float]) -> Optional[float]:
    if len(a) < 2 or len(b) < 2:
        return None
    _, p = stats.ttest_ind(a, b, equal_var=False)
    return None if math.isnan(p) else float(p)


def fmt_mean_std(vals: List[float], decimals: int = 4) -> str:
    if not vals:
        return "N/A"
    return f"{np.mean(vals):.{decimals}f} +/- {np.std(vals):.{decimals}f}"


def plot_metric_grid(
    grouped: Dict[Tuple[str, str], List[pd.DataFrame]],
    tasks: List[TaskSpec],
    variants: List[VariantSpec],
    metrics: List[Tuple[str, str]],
    out_path: Path,
    smooth: int = 5,
    xaxis: str = "TotalEnvInteracts",
) -> None:
    """Generate a (len(metrics) x len(tasks)) grid of learning curves."""
    n_rows = len(metrics)
    n_cols = len(tasks)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols, 3.2 * n_rows),
        squeeze=False,
        sharex="col",
    )

    for col_idx, task in enumerate(tasks):
        for row_idx, (metric_col, metric_label) in enumerate(metrics):
            ax = axes[row_idx][col_idx]
            for variant in variants:
                dfs = grouped.get((task.task_id, variant.name), [])
                valid_dfs = [df for df in dfs if metric_col in df.columns and xaxis in df.columns]
                if not valid_dfs:
                    continue

                min_len = min(len(df) for df in valid_dfs)
                x = valid_dfs[0][xaxis].to_numpy()[:min_len]
                ys = np.stack(
                    [smooth_series(df[metric_col].to_numpy()[:min_len], smooth) for df in valid_dfs],
                    axis=0,
                )
                mean_y = ys.mean(axis=0)
                std_y = ys.std(axis=0)

                ax.plot(x, mean_y, label=variant.display_name, color=variant.color, linewidth=2.0)
                if len(valid_dfs) > 1:
                    ax.fill_between(
                        x, mean_y - std_y, mean_y + std_y, color=variant.color, alpha=0.18
                    )

            if row_idx == 0:
                ax.set_title(task.display_name, fontsize=12, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(metric_label, fontsize=11)
            if row_idx == n_rows - 1:
                ax.set_xlabel("Environment Steps", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(variants),
            frameon=False,
            fontsize=11,
            bbox_to_anchor=(0.5, 1.02),
        )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if out_path.suffix == ".png":
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_claim_report(
    grouped: Dict[Tuple[str, str], List[pd.DataFrame]],
    tasks: List[TaskSpec],
    out_dir: Path,
) -> None:
    """Write CSV summary table and Markdown claim-verification report."""
    rows = []
    md_lines = [
        "# Figure 12 Monotonic-Descent Ablation: Claim Verification Report",
        "",
        "> **Claim**: *The monotonic-descent cost-value loss accelerates near-zero cost "
        "convergence and reduces cost rate within ASCPO on the four Figure 12 tasks.*",
        "",
        "## Per-Task Summary",
        "",
        "| Task | Seeds (No-MD / MD) | Final CostRate (No-MD) | Final CostRate (MD) | "
        "CostRate Reduction | Welch p (CostRate) | Conv. Epoch EpCost<=0.1 (No-MD vs MD) | "
        "Final EpRet (No-MD vs MD) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for task in tasks:
        s_nomd = summarize_variant(grouped.get((task.task_id, "ascpo_no_md"), []))
        s_md = summarize_variant(grouped.get((task.task_id, "ascpo_md"), []))

        cr_nomd = s_nomd.get("final_cost_rate", [])
        cr_md = s_md.get("final_cost_rate", [])
        p_cr = welch_p_value(cr_nomd, cr_md)

        if cr_nomd and cr_md and np.mean(cr_nomd) > 0:
            pct_red = 100.0 * (np.mean(cr_nomd) - np.mean(cr_md)) / np.mean(cr_nomd)
            pct_str = f"{pct_red:+.1f}%"
        else:
            pct_red = None
            pct_str = "N/A"

        th = 0.1
        ce_nomd = s_nomd.get("conv_epochs", {}).get(th, []) if s_nomd["n_seeds"] else []
        ce_md = s_md.get("conv_epochs", {}).get(th, []) if s_md["n_seeds"] else []
        conv_str = f"{fmt_mean_std(ce_nomd, 1)} vs {fmt_mean_std(ce_md, 1)}"

        ret_str = (
            f"{fmt_mean_std(s_nomd.get('final_ep_ret', []), 2)} vs "
            f"{fmt_mean_std(s_md.get('final_ep_ret', []), 2)}"
        )

        p_str = f"{p_cr:.4f}" if p_cr is not None else "N/A"
        md_lines.append(
            f"| {task.display_name} | {s_nomd['n_seeds']} / {s_md['n_seeds']} | "
            f"{fmt_mean_std(cr_nomd, 5)} | {fmt_mean_std(cr_md, 5)} | "
            f"{pct_str} | {p_str} | {conv_str} | {ret_str} |"
        )

        rows.append(
            {
                "task_id": task.task_id,
                "display_name": task.display_name,
                "n_seeds_no_md": s_nomd["n_seeds"],
                "n_seeds_md": s_md["n_seeds"],
                "final_cost_rate_no_md_mean": np.mean(cr_nomd) if cr_nomd else np.nan,
                "final_cost_rate_no_md_std": np.std(cr_nomd) if cr_nomd else np.nan,
                "final_cost_rate_md_mean": np.mean(cr_md) if cr_md else np.nan,
                "final_cost_rate_md_std": np.std(cr_md) if cr_md else np.nan,
                "cost_rate_reduction_pct": pct_red if pct_red is not None else np.nan,
                "cost_rate_welch_p": p_cr if p_cr is not None else np.nan,
                "conv_epoch_0.1_no_md_mean": np.mean(ce_nomd) if ce_nomd else np.nan,
                "conv_epoch_0.1_md_mean": np.mean(ce_md) if ce_md else np.nan,
                "final_ep_ret_no_md_mean": np.mean(s_nomd.get("final_ep_ret", []))
                if s_nomd.get("final_ep_ret")
                else np.nan,
                "final_ep_ret_md_mean": np.mean(s_md.get("final_ep_ret", []))
                if s_md.get("final_ep_ret")
                else np.nan,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "claim_verification_summary.csv", index=False)
    (out_dir / "claim_verification_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze logs and reproduce Figure 12 plots for the monotonic-descent ablation."
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=REPO_ROOT / "logs" / "fig12_monotonic_descent",
        help="Root directory containing experiment logs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "fig12_monotonic_descent",
        help="Directory where plots and summary tables will be saved.",
    )
    parser.add_argument("--smooth", type=int, default=5, help="Moving-average smoothing window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grouped = discover_runs(args.log_dir, FIG12_TASKS, FIG12_VARIANTS)

    plot_metric_grid(
        grouped=grouped,
        tasks=FIG12_TASKS,
        variants=FIG12_VARIANTS,
        metrics=[
            ("EpRet", "Average Episode Return"),
            ("EpCost", "Average Episode Cost"),
            ("CostRate", "Cost Rate"),
        ],
        out_path=args.out_dir / "fig12_reproduction.png",
        smooth=args.smooth,
    )

    plot_metric_grid(
        grouped=grouped,
        tasks=FIG12_TASKS,
        variants=FIG12_VARIANTS,
        metrics=[
            ("EpMaxCost", "Average Episode Max Cost"),
            ("MonotonicViolation", "Mean Monotonicity Violation"),
        ],
        out_path=args.out_dir / "fig12_diagnostics.png",
        smooth=args.smooth,
    )

    write_claim_report(grouped, FIG12_TASKS, args.out_dir)
    print(f"Wrote Figure 12 plots and claim verification report to {args.out_dir}")


if __name__ == "__main__":
    main()
