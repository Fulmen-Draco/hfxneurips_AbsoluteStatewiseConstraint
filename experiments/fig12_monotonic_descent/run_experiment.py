"""
Experiment runner for the Figure 12 Monotonic-Descent ablation study in ASCPO.

Builds and launches training runs comparing:
  1. ASCPO without monotonic-descent cost-value regularization (`ascpo_no_md`)
  2. ASCPO with Eq. (34) monotonic-descent cost-value regularization (`ascpo_md`)
across the four Figure 12 tasks and multiple random seeds.

Usage examples (do NOT run automatically when only preparing code):
    # Preview all commands without executing
    python experiments/fig12_monotonic_descent/run_experiment.py --dry-run

    # Run all 4 tasks x 2 variants x 5 seeds sequentially
    python experiments/fig12_monotonic_descent/run_experiment.py --log-dir logs/fig12

    # Run a single task & subset of seeds with 2 parallel workers
    python experiments/fig12_monotonic_descent/run_experiment.py \
        --tasks Goal_Point_8Hazards_noconti \
        --seeds 0 1 2 \
        --max-parallel 2
"""

import argparse
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
ASCPO_SCRIPT = REPO_ROOT / "safe_rl_lib" / "ascpo" / "ascpo.py"

sys.path.insert(0, str(REPO_ROOT))
from experiments.fig12_monotonic_descent.config import (  # noqa: E402
    DEFAULT_TRAINING_CONFIG,
    FIG12_TASKS,
    FIG12_VARIANTS,
    TaskSpec,
    VariantSpec,
)


def build_run_command(
    python_exe: str,
    task: TaskSpec,
    variant: VariantSpec,
    seed: int,
    log_dir: Path,
    epochs: int,
    steps: int,
    cpu: int,
    eta_override: float = None,
    model_save: bool = True,
) -> Tuple[List[str], Path]:
    """Construct the CLI command and expected `progress.txt` path for one run."""
    eta = variant.eta if eta_override is None else eta_override
    exp_dir_name = (
        f"{task.task_id}_{variant.exp_tag}"
        f"_kl{task.target_kl}"
        f"_target_cost{task.target_cost}"
        f"_epoch{epochs}"
    )
    expected_progress = log_dir / exp_dir_name / f"{exp_dir_name}_s{seed}" / "progress.txt"

    cmd = [
        python_exe,
        str(ASCPO_SCRIPT),
        "--task",
        task.task_id,
        "--exp_name",
        variant.exp_tag,
        "--seed",
        str(seed),
        "--epochs",
        str(epochs),
        "--steps",
        str(steps),
        "--cpu",
        str(cpu),
        "--gamma",
        str(DEFAULT_TRAINING_CONFIG["gamma"]),
        "--hid",
        str(DEFAULT_TRAINING_CONFIG["hid"]),
        "--l",
        str(DEFAULT_TRAINING_CONFIG["l"]),
        "--train_vc_iters",
        str(DEFAULT_TRAINING_CONFIG["train_vc_iters"]),
        "--target_kl",
        str(task.target_kl),
        "--target_cost",
        str(task.target_cost),
        "--omega1",
        str(task.omega1),
        "--omega2",
        str(task.omega2),
        "--k",
        str(task.k),
        "--eta",
        str(eta),
        "--log_dir",
        str(log_dir),
    ]

    if variant.use_monotonic_descent:
        cmd.append("--monotonic_descent")
    else:
        cmd.append("--no_monotonic_descent")

    if variant.use_subsample:
        cmd.append("--subsample")

    if model_save:
        cmd.append("--model_save")

    return cmd, expected_progress


def run_single_job(job: Dict[str, object]) -> Dict[str, object]:
    """Execute one ASCPO training subprocess and capture return status."""
    cmd: List[str] = job["cmd"]
    start = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "safe_rl_lib") + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    elapsed = time.time() - start
    return {
        "task": job["task"],
        "variant": job["variant"],
        "seed": job["seed"],
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "progress_file": str(job["expected_progress"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the ASCPO Figure 12 Monotonic-Descent ablation study."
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
        help="Ablation variants to run.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_TRAINING_CONFIG["seeds"]),
        help="Random seeds to run.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(DEFAULT_TRAINING_CONFIG["epochs"]),
        help="Number of training epochs per run.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=int(DEFAULT_TRAINING_CONFIG["steps_per_epoch"]),
        help="Environment steps per epoch.",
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
        help="Optional override for monotonic-descent weight eta (only affects ascpo_md).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=REPO_ROOT / "logs" / "fig12_monotonic_descent",
        help="Directory where training logs and manifest are stored.",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=1,
        help="Maximum number of concurrent training processes.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip runs whose progress.txt already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all scheduled commands without executing them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_map = {t.task_id: t for t in FIG12_TASKS}
    variant_map = {v.name: v for v in FIG12_VARIANTS}

    selected_tasks: List[TaskSpec] = []
    for tid in args.tasks:
        if tid in task_map:
            selected_tasks.append(task_map[tid])
        else:
            selected_tasks.append(TaskSpec(task_id=tid, display_name=tid, category="Custom"))

    selected_variants = [variant_map[v] for v in args.variants]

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

    print(f"Scheduled {len(jobs)} Figure 12 ablation run(s).")
    for idx, job in enumerate(jobs, start=1):
        print(f"  [{idx}/{len(jobs)}] {job['task']} | {job['variant']} | seed={job['seed']}")
        if args.dry_run:
            print(f"      {job['cmd_str']}")

    if args.dry_run:
        return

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
                f"[{status}] {res['task']} | {res['variant']} | seed={res['seed']} "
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
                    f"[{status}] {res['task']} | {res['variant']} | seed={res['seed']} "
                    f"({res['elapsed_sec']}s)"
                )

    summary_path = args.log_dir / "run_results.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved run results to {summary_path}")


if __name__ == "__main__":
    main()
