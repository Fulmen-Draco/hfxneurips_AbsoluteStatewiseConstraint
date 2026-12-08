#!/usr/bin/env bash
# Environment setup script for ASCPO Figure 12 Monotonic-Descent Ablation.
# NOTE: Run this script manually on your target training machine.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-ascpo_fig12}"
PYTHON_VERSION="${PYTHON_VERSION:-3.8}"
UPSTREAM_REPO="https://github.com/intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization.git"
THIRD_PARTY_DIR="${REPO_ROOT}/third_party/ascpo_upstream"

echo "[1/4] Setting up Python environment (${ENV_NAME})..."
if command -v conda >/dev/null 2>&1; then
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" || true
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${ENV_NAME}"
else
    echo "conda not found; creating local Python venv at ${REPO_ROOT}/.venv"
    python3 -m venv "${REPO_ROOT}/.venv"
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
fi

echo "[2/4] Installing Python dependencies..."
pip install --upgrade pip
pip install -r "${REPO_ROOT}/requirements.txt"

echo "[3/4] Fetching GUARD MuJoCo environments (safe_rl_envs) from upstream..."
mkdir -p "$(dirname "${THIRD_PARTY_DIR}")"
if [ ! -d "${THIRD_PARTY_DIR}" ]; then
    git clone --depth=1 "${UPSTREAM_REPO}" "${THIRD_PARTY_DIR}"
fi

echo "[4/4] Installing safe_rl_envs in editable mode..."
pip install -e "${THIRD_PARTY_DIR}/safe_rl_envs"

echo "Environment setup complete."
echo "Next steps:"
echo "  1. Preview commands: python experiments/fig12_monotonic_descent/run_experiment.py --dry-run"
echo "  2. Launch training:  bash scripts/run_fig12_ablation.sh"
