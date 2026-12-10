# ASCPO — Figure 12 Monotonic-Descent Ablation Reproduction

A self-contained reproduction codebase and documentation for **Figure 12 (Research Question Q3)** of:

> **Absolute State-wise Constrained Policy Optimization: High-Probability State-wise Constraints Satisfaction**  
> Weiye Zhao, Feihan Li, Yifan Sun, Rui Chen, Tairan He, Changliu Liu (Carnegie Mellon University)  
> **Paper**: [arXiv:2410.01212v1](https://arxiv.org/pdf/2410.01212v1) · **Official Repo**: [intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization](https://github.com/intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization)

> [!IMPORTANT]
> **Claim Under Investigation:**  
> *The monotonic-descent cost-value loss accelerates near-zero cost convergence and reduces cost rate within ASCPO on the four Figure 12 tasks.*

---

## Contents

1. [Quick Start: Clone, Install (`pip`) & Run](#1-quick-start-clone-install-pip--run)
2. [About the Paper (Abstract, Explanation & Significance)](#2-about-the-paper-abstract-explanation--significance)
3. [The Figure 12 Experiment (Monotonic-Descent Ablation)](#3-the-figure-12-experiment-monotonic-descent-ablation)
4. [Exact Software Versions](#4-exact-software-versions)
5. [Repository Structure & Key Improvements](#5-repository-structure--key-improvements)

---

## 1. Quick Start: Clone, Install (`pip`) & Run

> [!NOTE]
> Per instructions, **no training or installation commands have been executed** in this repo. Follow the four steps below on your local machine or compute cluster to run the full Figure 12 ablation from start to finish.

### Prerequisites
- **Python `3.8.18`** (check with `python3.8 --version`)
- **System MPI library** (e.g., OpenMPI `4.1.6` for `mpi4py`: `sudo apt-get install -y openmpi-bin libopenmpi-dev` on Ubuntu/Debian, or `brew install open-mpi` on macOS)
- **Git**

### Step 1 — Clone This Repository Locally

```bash
git clone https://github.com/Fulmen-Draco/hfxneurips_AbsoluteStatewiseConstraint.git
cd hfxneurips_AbsoluteStatewiseConstraint
```

### Step 2 — Create a Virtual Environment & Install Pinned Packages with `pip`

```bash
# Create and activate a Python 3.8 virtual environment
python3.8 -m venv .venv
source .venv/bin/activate

# Install exact build tools required by gym==0.21.0
pip install pip==23.3.1 setuptools==65.5.0 wheel==0.38.4

# Install all exact pinned dependencies
pip install -r requirements.txt
```

### Step 3 — Clone & Install the GUARD MuJoCo Environments (`safe_rl_envs`)

```bash
mkdir -p third_party
git clone --depth=1 \
  https://github.com/intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization.git \
  third_party/ascpo_upstream

# Install with --no-deps so pip uses DeepMind mujoco==2.3.7 instead of legacy mujoco_py
pip install --no-deps -e third_party/ascpo_upstream/safe_rl_envs
```

*(Shortcut: `bash scripts/setup_env.sh` automates Steps 2–3.)*

### Step 4 — Run the Entire Experiment from Start to Finish (One Script)

The single entry-point script [`run_fig12_experiment.py`](run_fig12_experiment.py) runs the full workflow end-to-end: **environment version snapshot → training (4 tasks × 2 variants × 5 seeds) → claim-verification report & Figure 12 plots**.

```bash
# 1. Dry-run first to inspect all scheduled commands without executing
python run_fig12_experiment.py --dry-run

# 2. Run the complete Figure 12 ablation from start to finish
python run_fig12_experiment.py
```

**Useful optional flags:**
- `--max-parallel 4` — run up to 4 training jobs in parallel
- `--skip-existing` — resume an interrupted sweep without re-running completed seeds
- `--tasks Goal_Point_8Hazards_noconti --seeds 0 1 2` — run a subset of tasks or seeds
- `--skip-training` — regenerate plots and tables from existing logs

**Outputs** (saved under `results/fig12_monotonic_descent/`):
- `environment_versions.json` — exact runtime snapshot of Python and package versions
- `fig12_reproduction.png` / `.pdf` — 3×4 learning-curve grid (`EpRet`, `EpCost`, `CostRate`, mean ± 1 std)
- `fig12_diagnostics.png` — 2×4 diagnostic grid (`EpMaxCost`, `MonotonicViolation`)
- `claim_verification_summary.csv` & `claim_verification_report.md` — near-zero cost convergence epochs, `CostRate` reduction %, and Welch's t-test p-values

---

## 2. About the Paper (Abstract, Explanation & Significance)

### Abstract Excerpt (`arXiv:2410.01212v1`)

> *"Enforcing state-wise safety constraints is critical for the application of reinforcement learning (RL) in real-world problems, such as autonomous driving and robot manipulation. However, existing safe RL methods only enforce state-wise constraints in expectation or enforce hard state-wise constraints with strong assumptions. The former does not exclude the probability of safety violations, while the latter is impractical. Our insight is that although it is intractable to guarantee hard state-wise constraints in a model-free setting, we can enforce state-wise safety with high probability while excluding strong assumptions. To accomplish the goal, we propose Absolute State-wise Constrained Policy Optimization (ASCPO), a novel general-purpose policy search algorithm that guarantees high-probability state-wise constraint satisfaction for stochastic systems."*

### Paper Explanation

Standard Constrained MDPs (e.g., CPO, TRPO-Lagrangian) constrain *cumulative expected cost*, which still allows severe single-step safety failures. **State-wise Constrained MDPs (SCMDPs)** instead require the instantaneous cost at *every* timestep $`t`$ to stay below a threshold $`w`$.

To make state-wise constraints tractable for model-free RL, prior work (**SCPO**) introduced the **Maximum Markov Decision Process (MMDP)**:

- **Augmented state**: Track the running maximum cost along the episode, $`\hat{s}_t = (s_t, M_t)`$:

```math
M_t = \max_{0 \le j \le t} C(s_j, a_j, s_{j+1})
```

- **Non-negative cost increments**: Define the per-step MMDP cost with no discounting ($`\gamma_c = 1`$):

```math
D_t = \max(C_t - M_{t-1},\, 0)
```

  Summing $`D_t`$ over an episode recovers the episode's maximum instantaneous cost: $`\sum_t D_t = \max_t C_t`$.

**Why SCPO is not enough:** SCPO only bounds the *expected* maximum cost, $`\mathbb{E}[\max_t C_t] \le w`$. Because of stochastic transitions, random initial states, and stochastic policies, heavy upper tails can still cause frequent safety violations.

**How ASCPO solves this:** ASCPO bounds an upper-tail quantity combining both the **mean** and **variance** of the maximum state-wise cost using a distribution-free concentration inequality (requiring finite variance, without assuming Gaussian or unimodal cost distributions):

- Total variance decomposes into **Mean-of-Variance** ($`\mathrm{MV}`$) and **Variance-of-Mean** ($`\mathrm{VM}`$).
- ASCPO solves a trust-region (CPO-style) quadratic program with the surrogate constraint `surr_cost + k * (mean_var_surr + var_mean_surr)`, controlled by confidence multiplier $`k`$ and envelope parameters $`\omega_1 = \|\mu^\top\|_\infty`$ and $`\omega_2 = K_{\max}`$.

### Significance of the Paper

- **Bridges theory and practice**: Avoids both the strong model/dynamics assumptions required by hard safety filters and the safety blind spot of expectation-only safe RL.
- **Distribution-free guarantees**: Provides a formal high-probability state-wise safety certificate for exact updates without assuming specific cost distributions.
- **Scales to high-dimensional robotics**: Demonstrates end-to-end neural policy learning across continuous control locomotion and navigation suites in the GUARD benchmark.

---

## 3. The Figure 12 Experiment (Monotonic-Descent Ablation)

### What Figure 12 Tests (Research Question Q3)

Paper Research Question **Q3** asks: *"How does the monotonic-descent trick of ASCPO in Eq. (34) impact its performance?"*

Figure 12 compares two variants of ASCPO across **four representative GUARD tasks** (configured in [`experiments/fig12_monotonic_descent/config.py`](experiments/fig12_monotonic_descent/config.py)):

| Variant | CLI Flag | Cost-Critic Loss |
| --- | --- | --- |
| **ASCPO (w/o Monotonic-Descent)** | `--no_monotonic_descent` ($`\eta = 0`$) | Standard MSE regression on max-cost return targets |
| **ASCPO (w/ Monotonic-Descent)** | `--monotonic_descent` ($`\eta = 1.0`$) | MSE + Eq. (34) monotonic-descent regularization penalty |

**Default Figure 12 Tasks** (`_noconti` enables finite-horizon episodic mode):
- `Goal_Point_8Hazards_noconti` (`Point-8-Hazards`)
- `Goal_Point_8Ghosts_noconti` (`Point-8-Ghosts`)
- `Goal_Ant_8Hazards_noconti` (`Ant-8-Hazards`)
- `Goal_Walker_8Hazards_noconti` (`Walker-8-Hazards`)

*(To substitute another GUARD task from the paper—such as `Goal_Swimmer_1Hazards_noconti`, `Goal_Humanoid_8Hazards_noconti`, or `Goal_Drone_8Hazards_noconti`—edit `FIG12_TASKS` in [`config.py`](experiments/fig12_monotonic_descent/config.py) or pass `--tasks` to `run_fig12_experiment.py`.)*

### Mathematical Intuition Behind Eq. (34)

Because every MMDP cost increment is non-negative ($`D_t \ge 0`$) and undiscounted ($`\gamma_c = 1`$), the true future max-cost value function satisfies:

```math
V_c^{\pi}(\hat{s}_t) = \mathbb{E}\left[ D_t + V_c^{\pi}(\hat{s}_{t+1}) \mid \hat{s}_t \right] \ge \mathbb{E}\left[ V_c^{\pi}(\hat{s}_{t+1}) \mid \hat{s}_t \right]
```

In plain English: **as an episode progresses and the running maximum cost $`M_t`$ ratchets upward, the remaining future increase in max cost can only decrease or stay flat in expectation.**

When a neural critic $`V_{c,\phi}`$ is trained with plain MSE on sparse, zero-heavy MMDP targets, it frequently violates this monotonicity, producing spurious positive jumps $`V_{c,\phi}(\hat{s}_{t+1}) > V_{c,\phi}(\hat{s}_t)`$ that corrupt cost advantages and inflate ASCPO's variance surrogate.

The **monotonic-descent cost-value loss (Eq. 34)** directly penalizes positive step-to-step increases within each episode:

```math
\mathcal{L}_{V_c}(\phi) = \frac{1}{N} \sum_{t=0}^{N-1} \left( V_{c,\phi}(\hat{s}_t) - \hat{D}_t \right)^2 + \eta \, \frac{1}{N-1} \sum_{t=0}^{N-2} m_t \left( \max\left(0,\, V_{c,\phi}(\hat{s}_{t+1}) - V_{c,\phi}(\hat{s}_t)\right) \right)^2
```

where:
- $`\hat{D}_t`$ is the empirical future max-cost return-to-go at step $`t`$,
- $`m_t \in \{0, 1\}`$ masks out episode boundaries so transitions across different episodes are not penalized, and
- $`\eta = 1.0`$ weights the monotonicity penalty.

### Significance of the Figure 12 Experiment

- **Addresses the primary neural-approximation bottleneck**: ASCPO's practical safety depends on accurate max-cost critic estimates, which are hard to learn from sparse MMDP cost increments.
- **Directly tests training-time safety gains**: Confirming this claim demonstrates that encoding MMDP monotonicity into the critic loss drives **faster convergence to near-zero episodic cost** and a **lower cumulative cost rate** without sacrificing task return.

For deeper derivations and claim-verification criteria, see [`docs/PAPER_AND_EXPERIMENT_NOTES.md`](docs/PAPER_AND_EXPERIMENT_NOTES.md).

---

## 4. Exact Software Versions

All package versions are strictly pinned in [`requirements.txt`](requirements.txt) (and mirrored in [`environment.yml`](environment.yml)):

| Category | Package | Exact Version |
| --- | --- | --- |
| Runtime | Python | `3.8.18` |
| Packaging | `pip` / `setuptools` / `wheel` | `23.3.1` / `65.5.0` / `0.38.4` |
| System MPI | OpenMPI | `4.1.6` |
| Core RL & Sim | `torch` | Generic (`>=1.10.0`, CPU/CUDA build for your hardware) |
| Core RL & Sim | `gym` | `0.21.0` |
| Core RL & Sim | `mujoco` | `2.3.7` |
| Core RL & Sim | `mpi4py` | `3.1.5` |
| Core RL & Sim | `xmltodict` | `0.13.0` |
| Analysis & Plots | `numpy` | `1.24.4` |
| Analysis & Plots | `scipy` | `1.10.1` |
| Analysis & Plots | `pandas` | `2.0.3` |
| Analysis & Plots | `matplotlib` | `3.7.5` |
| Analysis & Plots | `seaborn` | `0.13.2` |
| Utilities | `joblib` / `mediapy` | `1.3.2` / `1.1.9` |

> [!NOTE]
> Upstream `safe_rl_envs/setup.py` lists legacy `mujoco_py==2.1.2.14` in `install_requires`, even though `engine.py` and `world.py` import DeepMind `mujoco` and `mujoco.viewer`. Installing with `pip install --no-deps -e third_party/ascpo_upstream/safe_rl_envs` avoids building legacy `mujoco_py` and uses the pinned `mujoco==2.3.7`.

---

## 5. Repository Structure & Key Improvements

```text
.
├── README.md                                  # Project overview, math intuition, and setup guide
├── run_fig12_experiment.py                    # Single end-to-end script (env check -> train -> analyze -> plot)
├── requirements.txt                           # Exact pinned pip dependencies
├── environment.yml                            # Optional Conda mirror of requirements.txt
├── docs/
│   └── PAPER_AND_EXPERIMENT_NOTES.md          # Detailed mathematical & experimental notes
├── scripts/
│   ├── setup_env.sh                           # Automated environment + safe_rl_envs installer
│   └── run_fig12_ablation.sh                  # Shell wrapper invoking run_fig12_experiment.py
├── safe_rl_lib/
│   ├── ascpo/
│   │   ├── ascpo.py                           # Instrumented ASCPO with explicit MD flags & bugfixes
│   │   └── ascpo_core.py                      # MLPActorCritic & Softplus MLPMaxCostCritic
│   └── utils/                                 # Logging, MPI helpers, GUARD task configs, plotting
└── experiments/
    └── fig12_monotonic_descent/
        ├── config.py                          # Figure 12 tasks, variants, seeds, hyperparameters
        ├── run_experiment.py                  # Training command builder & subprocess runner
        └── analyze_and_plot.py                # Claim-verification metrics, Welch t-tests & Figure 12 plots
```

### Key Improvements Over Upstream `ascpo.py`

1. **Explicit ablation flags**: Added `--monotonic_descent` / `--no_monotonic_descent`, `--eta`, `--subsample`, and `--log_dir` (while keeping backward compatibility with upstream `'delta'`/`'sub'` naming).
2. **Accurate episode-boundary masking**: Fixed an upstream bug where `path_start_idx_buf` reset to `[]` instead of `[0]` after epoch 0, and replaced in-place masking with autograd-safe `torch.clamp(..., min=0.0) * same_ep_mask`.
3. **Diagnostic logging**: Logs `LossVC`, `MonotonicViolation` (mean positive step-to-step critic jump), and `EpViolationRate` (fraction of episodes with `EpMaxCost > 0`) alongside all standard metrics.
4. **Cleaner logs**: Removed the per-step `print(t)` debug statement inside the rollout loop.