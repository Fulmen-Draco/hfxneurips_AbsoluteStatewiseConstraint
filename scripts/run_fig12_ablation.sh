#!/usr/bin/env bash
# Convenience wrapper around the single end-to-end experiment script:
#   run_fig12_experiment.py
# NOTE: Run this script manually on your target training machine after setup_env.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/fig12_monotonic_descent}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/fig12_monotonic_descent}"
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-200}"
STEPS="${STEPS:-30000}"
CPU="${CPU:-1}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

# shellcheck disable=SC2086
python "${REPO_ROOT}/run_fig12_experiment.py" \
    --seeds ${SEEDS} \
    --epochs "${EPOCHS}" \
    --steps "${STEPS}" \
    --cpu "${CPU}" \
    --max-parallel "${MAX_PARALLEL}" \
    --log-dir "${LOG_DIR}" \
    --out-dir "${OUT_DIR}" \
    --skip-existing
