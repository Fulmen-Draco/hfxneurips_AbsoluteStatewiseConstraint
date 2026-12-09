#!/usr/bin/env bash
# Environment setup script for ASCPO Figure 12 Monotonic-Descent Ablation.
# Uses exact pinned versions from environment.yml and requirements.txt.
# NOTE: Run this script manually on your target training machine.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-ascpo_fig12}"
PYTHON_VERSION="${PYTHON_VERSION:-3.8.18}"
UPSTREAM_REPO="https://github.com/intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization.git"
THIRD_PARTY_DIR="${REPO_ROOT}/third_party/ascpo_upstream"

echo "[1/4] Setting up Python ${PYTHON_VERSION} environment (${ENV_NAME})..."
if command -v conda >/dev/null 2>&1; then
    conda env create -f "${REPO_ROOT}/environment.yml" -n "${ENV_NAME}" || \
        conda env update -f "${REPO_ROOT}/environment.yml" -n "${ENV_NAME}"
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${ENV_NAME}"
else
    echo "conda not found; creating local Python venv at ${REPO_ROOT}/.venv"
    python3 -m venv "${REPO_ROOT}/.venv"
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
    echo "[2/4] Installing exact pinned Python dependencies from requirements.txt..."
    pip install --upgrade pip==23.3.1
    pip install setuptools==65.5.0 wheel==0.38.4
    pip install -r "${REPO_ROOT}/requirements.txt"
fi

echo "[3/4] Fetching GUARD MuJoCo environments (safe_rl_envs) from upstream..."
mkdir -p "$(dirname "${THIRD_PARTY_DIR}")"
if [ ! -d "${THIRD_PARTY_DIR}" ]; then
    git clone --depth=1 "${UPSTREAM_REPO}" "${THIRD_PARTY_DIR}"
fi

echo "[4/4] Installing safe_rl_envs in editable mode (--no-deps to use DeepMind mujoco==2.3.7)..."
pip install --no-deps -e "${THIRD_PARTY_DIR}/safe_rl_envs"

echo "Environment setup complete."
echo "Next steps:"
echo "  1. Preview pipeline: python run_fig12_experiment.py --dry-run"
echo "  2. Run end-to-end:   python run_fig12_experiment.py"
