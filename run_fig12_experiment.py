#!/usr/bin/env python3
"""
Single end-to-end script to run the complete ASCPO Figure 12 Monotonic-Descent
ablation experiment from start to finish:

    Stage 1 — Environment verification & exact version snapshot
    Stage 2 — Training all 4 Figure 12 tasks x 2 variants (w/o vs. w/ Eq. 34
              monotonic-descent loss) x 5 seeds
    Stage 3 — Quantitative claim verification (near-zero cost convergence speed,
              CostRate reduction + Welch t-test, EpRet, EpMaxCost,
              MonotonicViolation) and Figure 12 reproduction plots

Paper:
    Weiye Zhao et al., "Absolute State-wise Constrained Policy Optimization:
    High-Probability State-wise Constraints Satisfaction" (arXiv:2410.01212v1).

Claim under test:
    "The monotonic-descent cost-value loss accelerates near-zero cost
    convergence and reduces cost rate within ASCPO on the four Figure 12 tasks."

Usage:
    # Preview the full pipeline without running training or analysis
    python run_fig12_experiment.py --dry-run

    # Run the entire experiment from start to finish (default: 4 tasks x 2 variants x 5 seeds)
    python run_fig12_experiment.py

    # Run with parallel workers and custom output directories
    python run_fig12_experiment.py --max-parallel 4 --log-dir logs/fig12 --out-dir results/fig12
"""

import argparse
import concurrent.futures
import importlib
import importlib.metadata
import json
import os
import platform
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from experiments.fig12_monotonic_descent.analyze_and_plot import (  # noqa: E402
    discover_runs,
    plot_metric_grid,
    write_claim_report,
)
from experiments.fig12_monotonic_descent.config import (  # noqa: E402
    DEFAULT_TRAINING_CONFIG,
    FIG12_TASKS,
    FIG12_VARIANTS,
    TaskSpec,
    VariantSpec,
)
from experiments.fig12_monotonic_descent.run_experiment import (  # noqa: E402
    build_run_command,
    run_single_job,
)

REQUIRED_PACKAGES = [
    "torch",
    "gym",
    "mujoco",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "seaborn",
    "joblib",
    "xmltodict",
    "mpi4py",
    "safe_rl_envs",
]


def collect_environment_snapshot() -> Dict[str, object]:
    """Inspect installed Python and library versions without running training."""
    packages: Dict[str, str] = {}
    missing: List[str] = []

    for pkg in REQUIRED_PACKAGES:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            try:
                mod = importlib.import_module(pkg)
                packages[pkg] = getattr(mod, "__version__", "installed (version unknown)")
            except ImportError:
                packages[pkg] = "MISSING"
                missing.append(pkg)

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "missing_packages": missing,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end runner for the ASCPO Figure 12 Monotonic-Descent ablation."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[t.task_id for t in FIG12_TASKS],
        help="Task IDs to run (defaults to all four Figure 12 tasks).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[v.name for v in FIG12_VARIANTS],
        choices=[v.name for v in FIG12_VARIANTS],
        help="Ablation variants to compare.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_TRAINING_CONFIG["seeds"]),
        help="Random seeds per (task, variant).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(DEFAULT_TRAINING_CONFIG["epochs"]),
        help="Training epochs per run (default: 200).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=int(DEFAULT_TRAINING_CONFIG["steps_per_epoch"]),
        help="Environment interactions per epoch (default: 30000).",
    )
    parser.add_argument(
        "--cpu",
        type=int,
        default=int(DEFAULT_TRAINING_CONFIG["cpu"]),
        help="MPI workers per run.",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=None,
        help="Optional override for monotonic-descent penalty weight eta (default: 1.0).",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=1,
        help="Maximum number of concurrent training runs.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=REPO_ROOT / "logs" / "fig12_monotonic_descent",
        help="Directory for training logs, checkpoints, and run manifests.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "fig12_monotonic_descent",
        help="Directory for Figure 12 plots and claim verification tables.",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=5,
        help="Moving-average smoothing window for learning-curve plots.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training runs whose progress.txt already exists.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip Stage 2 (training) and run Stage 3 (analysis & plotting) on existing logs.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip Stage 3 (analysis & plotting) after training.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print scheduled commands and output paths without executing training or analysis.",
    )
    return parser.parse_args()


def resolve_tasks(task_ids: List[str]) -> List[TaskSpec]:
    task_map = {t.task_id: t for t in FIG12_TASKS}
    resolved: List[TaskSpec] = []
    for tid in task_ids:
        if tid in task_map:
            resolved.append(task_map[tid])
        else:
            resolved.append(TaskSpec(task_id=tid, display_name=tid, category="Custom"))
    return resolved


def run_training_stage(
    args: argparse.Namespace,
    selected_tasks: List[TaskSpec],
    selected_variants: List[VariantSpec],
) -> List[Dict[str, object]]:
    """Stage 2: Execute all scheduled ASCPO training runs."""
    jobs: List[Dict[str, object]] = []
    for task in selected_tasks:
        for variant in selected_variants:
            for seed in args.seeds:
                eta_override = args.eta if variant.use_monotonic_descent else None
                cmd, expected_progress = build_run_command(
                    python_exe=sys.executable,
                    task=task,
                    variant=variant,
                    seed=seed,
                    log_dir=args.log_dir,
                    epochs=args.epochs,
                    steps=args.steps,
                    cpu=args.cpu,
                    eta_override=eta_override,
                    model_save=bool(DEFAULT_TRAINING_CONFIG["model_save"]),
                )
                if args.skip_existing and expected_progress.exists():
                    print(f"[SKIP] Existing log found: {expected_progress}")
                    continue
                jobs.append(
                    {
                        "task": task.task_id,
                        "variant": variant.name,
                        "seed": seed,
                        "cmd": cmd,
                        "cmd_str": " ".join(shlex.quote(c) for c in cmd),
                        "expected_progress": expected_progress,
                    }
                )

    print(f"\n[Stage 2/3] Training — {len(jobs)} run(s) scheduled")
    for idx, job in enumerate(jobs, start=1):
        print(f"  [{idx}/{len(jobs)}] {job['task']} | {job['variant']} | seed={job['seed']}")
        if args.dry_run:
            print(f"      {job['cmd_str']}")

    if args.dry_run:
        return []

    args.log_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.log_dir / "experiment_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tasks": [t.task_id for t in selected_tasks],
                "variants": [v.name for v in selected_variants],
                "seeds": args.seeds,
                "epochs": args.epochs,
                "steps_per_epoch": args.steps,
                "jobs": [
                    {
                        "task": j["task"],
                        "variant": j["variant"],
                        "seed": j["seed"],
                        "cmd_str": j["cmd_str"],
                        "expected_progress": str(j["expected_progress"]),
                    }
                    for j in jobs
                ],
            },
            f,
            indent=2,
        )

    results: List[Dict[str, object]] = []
    if args.max_parallel <= 1:
        for job in jobs:
            res = run_single_job(job)
            results.append(res)
            status = "OK" if res["returncode"] == 0 else f"FAILED (rc={res['returncode']})"
            print(
                f"  [{status}] {res['task']} | {res['variant']} | seed={res['seed']} "
                f"({res['elapsed_sec']}s)"
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            future_map = {pool.submit(run_single_job, job): job for job in jobs}
            for fut in concurrent.futures.as_completed(future_map):
                res = fut.result()
                results.append(res)
                status = "OK" if res["returncode"] == 0 else f"FAILED (rc={res['returncode']})"
                print(
                    f"  [{status}] {res['task']} | {res['variant']} | seed={res['seed']} "
                    f"({res['elapsed_sec']}s)"
                )

    summary_path = args.log_dir / "run_results.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved run results to {summary_path}")
    return results


def run_analysis_stage(
    args: argparse.Namespace,
    selected_tasks: List[TaskSpec],
    selected_variants: List[VariantSpec],
) -> None:
    """Stage 3: Aggregate logs, compute claim-verification metrics, and plot Figure 12."""
    print(f"\n[Stage 3/3] Analysis & Plotting -> {args.out_dir}")
    if args.dry_run:
        print(f"  Would read logs from: {args.log_dir}")
        print(f"  Would write plots & report to: {args.out_dir}")
        return

    grouped = discover_runs(args.log_dir, selected_tasks, selected_variants)

    plot_metric_grid(
        grouped=grouped,
        tasks=selected_tasks,
        variants=selected_variants,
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
        tasks=selected_tasks,
        variants=selected_variants,
        metrics=[
            ("EpMaxCost", "Average Episode Max Cost"),
            ("MonotonicViolation", "Mean Monotonicity Violation"),
        ],
        out_path=args.out_dir / "fig12_diagnostics.png",
        smooth=args.smooth,
    )

    write_claim_report(grouped, selected_tasks, args.out_dir)
    print(f"  Wrote Figure 12 plots and claim verification report to {args.out_dir}")


def main() -> None:
    args = parse_args()
    selected_tasks = resolve_tasks(args.tasks)
    variant_map = {v.name: v for v in FIG12_VARIANTS}
    selected_variants = [variant_map[v] for v in args.variants]

    # Stage 1: Environment verification & version snapshot
    print("[Stage 1/3] Environment Verification")
    env_snapshot = collect_environment_snapshot()
    print(f"  Python: {env_snapshot['python_version']} ({env_snapshot['platform']})")
    missing = env_snapshot["missing_packages"]
    if missing and not args.dry_run and not args.skip_training:
        raise RuntimeError(
            "Missing required packages: "
            + ", ".join(missing)
            + ". Run `bash scripts/setup_env.sh` or `pip install -r requirements.txt` first."
        )
    if missing:
        print(f"  [WARN] Missing packages (ignored for --dry-run/--skip-training): {', '.join(missing)}")

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "environment_versions.json").open("w", encoding="utf-8") as f:
            json.dump(env_snapshot, f, indent=2)

    # Stage 2: Training
    if not args.skip_training:
        run_training_stage(args, selected_tasks, selected_variants)
    else:
        print("\n[Stage 2/3] Training skipped (--skip-training)")

    # Stage 3: Analysis & Plotting
    if not args.skip_analysis:
        run_analysis_stage(args, selected_tasks, selected_variants)
    else:
        print("\n[Stage 3/3] Analysis skipped (--skip-analysis)")

    print("\nEnd-to-end Figure 12 experiment pipeline finished.")


if __name__ == "__main__":
    main()
