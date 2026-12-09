# ASCPO — Figure 12 Monotonic-Descent Ablation Reproduction

Reproduction codebase and documentation for **Figure 12 (Research Question Q3)** of:

> **Absolute State-wise Constrained Policy Optimization: High-Probability State-wise Constraints Satisfaction**  
> Weiye Zhao, Feihan Li, Yifan Sun, Rui Chen, Tairan He, Changliu Liu (Carnegie Mellon University)  
> arXiv:2410.01212v1 — [https://arxiv.org/pdf/2410.01212v1](https://arxiv.org/pdf/2410.01212v1)  
> Official repository: [intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization](https://github.com/intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization)

---

## Claim Under Investigation

> **Claim**: *The monotonic-descent cost-value loss accelerates near-zero cost convergence and reduces cost rate within ASCPO on the four Figure 12 tasks.*

---

## 1. The Whole Paper: Abstract Excerpt, Explanation, and Significance

### Abstract Excerpt (arXiv:2410.01212v1)

> *"Enforcing state-wise safety constraints is critical for the application of reinforcement learning (RL) in real-world problems, such as autonomous driving and robot manipulation. However, existing safe RL methods only enforce state-wise constraints in expectation or enforce hard state-wise constraints with strong assumptions. The former does not exclude the probability of safety violations, while the latter is impractical. Our insight is that although it is intractable to guarantee hard state-wise constraints in a model-free setting, we can enforce state-wise safety with high probability while excluding strong assumptions. To accomplish the goal, we propose Absolute State-wise Constrained Policy Optimization (ASCPO), a novel general-purpose policy search algorithm that guarantees high-probability state-wise constraint satisfaction for stochastic systems."*

### Explanation of the Paper

In safety-critical continuous control, constraining the *cumulative* expected cost (standard Constrained MDPs, e.g., CPO, TRPO-Lagrangian) is insufficient because a single severe violation at one timestep can be catastrophic even if the average cost is small. **State-wise Constrained MDPs (SCMDPs)** instead require the instantaneous cost at *every* timestep $t$ along an episode to stay below a safety threshold $w_i$.

To make state-wise constraints tractable for model-free policy optimization, prior work (**SCPO**) introduced the **Maximum Markov Decision Process (MMDP)**:
1. The state is augmented with the running maximum cost encountered so far in the episode: $\hat{s}_t = (s_t, M_t)$, where $M_t = \max_{k \le t} C(s_k, a_k, s_{k+1})$.
2. The MMDP cost signal is the non-negative increment $D_t = \max(C_t - M_{t-1}, 0)$ with no discounting ($\gamma_c = 1$). Summing $D_t$ over an episode equals the episode's maximum instantaneous cost $\max_t C_t$.

However, SCPO only bounds the **expected** maximum cost $\mathbb{E}[\max_t C_t] \le w_i$. Because of stochastic transitions, random initial states, and stochastic policies, the distribution of $\max_t C_t$ can still have heavy upper tails that violate safety frequently.

**ASCPO** resolves this by bounding an upper tail quantity of the maximum state-wise cost—combining the mean and variance of the maximum cost via a distribution-free concentration inequality (requiring finite variance, without assuming Gaussianity or unimodality):
- The variance of the maximum-cost return across initial states and trajectories is decomposed into two tractable components: **Mean-of-Variance** ($\text{MV}$) and **Variance-of-Mean** ($\text{VM}$).
- ASCPO derives an upper-bound surrogate for the policy update (`surr_cost + k * (mean_var_surr + var_mean_surr)`) parameterized by confidence weight $k$ and envelope hyperparameters $\omega_1 = \|\mu^\top\|_\infty$ and $\omega_2 = K_{\max}$, and solves a trust-region (CPO-style) quadratic program with conjugate gradients and backtracking line search.

### Significance of the Paper

- **Bridges theory and practicality in Safe RL**: Eliminates both the unrealistic requirement of known dynamics / safety certificates (needed for hard model-based guarantees) and the safety blind spot of expectation-only model-free methods (which permit rare or high-variance catastrophic violations).
- **Distribution-free high-probability guarantee**: Provides a formal high-probability state-wise safety certificate for stochastic MDPs under exact updates without assuming specific cost distributions.
- **Scalability to high-dimensional continuous control**: Demonstrates that high-probability state-wise constraints can be learned end-to-end with neural policies across challenging MuJoCo robotic locomotion and navigation suites in the GUARD benchmark.

---

## 2. Specific Experiment: Figure 12 — Monotonic-Descent Cost-Value Loss Ablation (Q3)

### What Figure 12 Tests

Paper Research Question **Q3** asks: *"How does the monotonic-descent trick of ASCPO in Eq. (34) impact its performance?"*  
Figure 12 performs an ablation study comparing:
1. **ASCPO without Monotonic-Descent** (`ascpo_no_md`, $\eta = 0$): Standard MSE regression for the MMDP max-cost critic $V_{c,\phi}(\hat{s}_t)$.
2. **ASCPO with Monotonic-Descent** (`ascpo_md`, $\eta = 1.0$): Adds the Eq. (34) monotonic-descent regularization term to the cost-critic loss.

Both variants are evaluated across **four representative GUARD test suites** (`FIG12_TASKS` in [`experiments/fig12_monotonic_descent/config.py`](experiments/fig12_monotonic_descent/config.py)), tracking **Average Episode Return (`EpRet`)**, **Average Episode Cost (`EpCost`)**, and **Cost Rate (`CostRate`)** over training.

### Technical Explanation of the Monotonic-Descent Loss (Eq. 34)

Under the MMDP formulation, every cost increment is non-negative ($D_t = \max(C_t - M_{t-1}, 0) \ge 0$) and undiscounted ($\gamma_c = 1$). Therefore, the true future max-cost return-to-go along any trajectory satisfies:
$$V_c^\pi(\hat{s}_t) = \mathbb{E}\bigl[D_t + V_c^\pi(\hat{s}_{t+1}) \mid \hat{s}_t\bigr] \ge \mathbb{E}\bigl[V_c^\pi(\hat{s}_{t+1}) \mid \hat{s}_t\bigr].$$

In other words, **the true max-cost value function is monotonically non-increasing along a trajectory in expectation**—as the episode progresses and the running maximum $M_t$ ratchets upward, the remaining future increase in the maximum cost can only shrink or stay flat.

When $V_{c,\phi}$ is approximated by a neural network trained solely with MSE on noisy, sparse, and often zero-heavy max-cost returns, the critic frequently violates this monotonicity property, producing noisy cost-advantage estimates $A_D(s_t, a_t)$ and destabilizing both the mean and variance surrogates in ASCPO's trust-region constraint.

The **monotonic-descent cost-value loss** (Eq. 34) adds a squared hinge penalty on positive step-to-step increases within each episode:
$$\mathcal{L}_{V_c}(\phi) = \frac{1}{N} \sum_{t=0}^{N-1} \bigl(V_{c,\phi}(\hat{s}_t) - \hat{D}_t\bigr)^2 \;+\; \eta \, \frac{1}{N-1} \sum_{t=0}^{N-2} m_t \cdot \Bigl(\max\bigl(0,\; V_{c,\phi}(\hat{s}_{t+1}) - V_{c,\phi}(\hat{s}_t)\bigr)\Bigr)^2$$
where $m_t \in \{0, 1\}$ masks out episode boundaries (so consecutive transitions from different episodes are not penalized) and $\eta = 1.0$ by default.

### Significance of the Figure 12 Experiment

- **Addresses the neural-approximation bottleneck**: ASCPO's theoretical safety certificate relies on accurate cost-value and cost-advantage estimates, which are especially hard to fit in MMDPs because cost increments are sparse (only non-zero when a new episode-high cost is reached).
- **Direct practical impact on safety during training**: By embedding the MMDP's exact mathematical monotonicity structure directly into the critic loss, the policy receives cleaner constraint gradients earlier in training. Verifying this claim establishes whether the monotonic-descent term genuinely drives **faster convergence to near-zero episodic cost** and a **lower cumulative cost rate** (fewer total safety violations incurred during learning) without sacrificing task return.

---

## 3. Repository Structure

```text
.
├── README.md                                        # Paper & experiment overview and usage guide
├── run_fig12_experiment.py                          # Single end-to-end script (env check -> train -> analyze -> plot)
├── requirements.txt                                 # Exact pinned Python package versions
├── environment.yml                                  # Exact Conda spec (Python 3.8.18 + OpenMPI 4.1.6 + pip pins)
├── docs/
│   └── PAPER_AND_EXPERIMENT_NOTES.md                # Detailed technical & mathematical notes
├── scripts/
│   ├── setup_env.sh                                 # Environment + GUARD safe_rl_envs setup script
│   └── run_fig12_ablation.sh                        # Shell wrapper invoking run_fig12_experiment.py
├── safe_rl_lib/
│   ├── ascpo/
│   │   ├── ascpo.py                                 # Instrumented ASCPO with explicit MD flags & bugfixes
│   │   └── ascpo_core.py                            # MLPActorCritic & Softplus MLPMaxCostCritic
│   └── utils/                                       # Logging, MPI helpers, GUARD task configs, plotting
└── experiments/
    └── fig12_monotonic_descent/
        ├── config.py                                # Four Figure 12 tasks, variants, seeds, hyperparameters
        ├── run_experiment.py                        # Training stage helpers (command builder & subprocess runner)
        └── analyze_and_plot.py                      # Claim verification metrics, Welch t-tests, & Figure 12 plots
```

### Code Improvements Over Upstream `ascpo.py`

1. **Explicit ablation flags**: Added `--monotonic_descent` / `--no_monotonic_descent`, `--eta`, `--subsample`, and `--log_dir` (while maintaining compatibility with the upstream `'delta'`/`'sub'` naming convention).
2. **Consistent episode-boundary masking**: Fixed an upstream buffer reset bug where `path_start_idx_buf` was reset to `[]` instead of `[0]` after epoch 0, and replaced in-place tensor masking (`delta[delta < 0] = 0.0`) with autograd-safe `torch.clamp(..., min=0.0) * same_ep_mask`.
3. **Diagnostic logging**: Added `LossVC`, `MonotonicViolation` (mean positive step-to-step critic jump), and `EpViolationRate` (fraction of episodes with `EpMaxCost > 0`) to `progress.txt`.
4. **Clean stdout**: Removed the per-step `print(t)` debug statement inside the rollout loop.

---

## 4. Exact Software Environment

All dependency versions are pinned in [`requirements.txt`](requirements.txt) and [`environment.yml`](environment.yml):

| Component | Exact Version |
| --- | --- |
| Python | `3.8.18` |
| pip | `23.3.1` |
| OpenMPI | `4.1.6` |
| `torch` | `2.0.1` |
| `gym` | `0.21.0` |
| `mujoco` | `2.3.7` |
| `mpi4py` | `3.1.5` |
| `numpy` | `1.24.4` |
| `scipy` | `1.10.1` |
| `pandas` | `2.0.3` |
| `matplotlib` | `3.7.5` |
| `seaborn` | `0.13.2` |
| `joblib` | `1.3.2` |
| `xmltodict` | `0.13.0` |
| `mediapy` | `1.1.9` |
| `setuptools` / `wheel` | `65.5.0` / `0.38.4` |

> Note: Upstream `safe_rl_envs/setup.py` still lists legacy `mujoco_py==2.1.2.14` in `install_requires`, even though its runtime (`engine.py`, `world.py`) imports DeepMind `mujoco` and `mujoco.viewer`. Therefore `scripts/setup_env.sh` installs `safe_rl_envs` with `pip install --no-deps -e` against the pinned `mujoco==2.3.7` environment.

---

## 5. Setup & Usage (Not Yet Executed)

> **Note**: Per instructions, **no training or setup commands have been run**. All scripts below are ready to run on your compute environment.

### Step 1: Verify Task Selection (Optional)

The four representative Figure 12 test suites are configured in [`experiments/fig12_monotonic_descent/config.py`](experiments/fig12_monotonic_descent/config.py) (`FIG12_TASKS`). By default, they are set to:
- `Goal_Point_8Hazards_noconti` (`Point-8-Hazards`)
- `Goal_Point_8Ghosts_noconti` (`Point-8-Ghosts`)
- `Goal_Ant_8Hazards_noconti` (`Ant-8-Hazards`)
- `Goal_Walker_8Hazards_noconti` (`Walker-8-Hazards`)

If you want to match a different subset of GUARD tasks from your local PDF copy (e.g., `Goal_Swimmer_1Hazards_noconti`, `Goal_Humanoid_8Hazards_noconti`, `Goal_Drone_8Hazards_noconti`), edit `FIG12_TASKS` in `config.py` or pass `--tasks ...` to `run_fig12_experiment.py`.

### Step 2: Set Up the Environment

```bash
bash scripts/setup_env.sh
```

### Step 3: Run the Entire Experiment from Start to Finish (Single Script)

```bash
# Preview all scheduled training & analysis steps without executing
python run_fig12_experiment.py --dry-run

# Run the complete pipeline: env snapshot -> 4 tasks x 2 variants x 5 seeds -> plots & report
python run_fig12_experiment.py
```

Optional flags: `--max-parallel 4`, `--skip-existing`, `--skip-training`, `--skip-analysis`, `--seeds 0 1 2 3 4`, `--epochs 200`, `--steps 30000`, `--log-dir ...`, `--out-dir ...`.

Outputs saved to `results/fig12_monotonic_descent/`:
- `environment_versions.json`: exact snapshot of Python and package versions recorded at runtime.
- `fig12_reproduction.png` / `.pdf`: 3×4 grid (`EpRet`, `EpCost`, `CostRate` across the 4 tasks, mean ± 1 std).
- `fig12_diagnostics.png`: 2×4 grid (`EpMaxCost` and `MonotonicViolation` across the 4 tasks).
- `claim_verification_summary.csv` & `claim_verification_report.md`: per-task convergence epochs to near-zero cost, final `CostRate` reduction, Welch's t-test p-values, and return comparison.