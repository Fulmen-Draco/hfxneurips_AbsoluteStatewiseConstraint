# Technical Notes: ASCPO & Figure 12 Monotonic-Descent Ablation

This document provides the mathematical formulation, implementation mapping, and evaluation protocol behind our reproduction of **Figure 12** from *Absolute State-wise Constrained Policy Optimization: High-Probability State-wise Constraints Satisfaction* (Zhao et al., arXiv:2410.01212v1).

---

## 1. From SCMDP to MMDP to High-Probability State-wise Safety (ASCPO)

### 1.1 State-wise Constrained Markov Decision Process (SCMDP)

Consider a finite-horizon episodic MDP $`(\mathcal{S}, \mathcal{A}, R, C, P, \mu_0, \gamma, H)`$ with horizon $`H \in \mathbb{N}`$ and instantaneous cost $`C(s_t, a_t, s_{t+1})`$. A **state-wise constraint** requires:

```math
C(s_t, a_t, s_{t+1}) \le w, \quad \forall t \in \{0, 1, \dots, H-1\}
```

Equivalently, the **maximum instantaneous cost** along a trajectory $`\tau`$,

```math
M(\tau) = \max_{0 \le t < H} C(s_t, a_t, s_{t+1})
```

must satisfy $`M(\tau) \le w`$.

### 1.2 Maximum Markov Decision Process (MMDP)

To express $`M(\tau)`$ as an additive return compatible with standard actor-critic RL, the state is augmented with the running maximum cost:

```math
\hat{s}_t = (s_t, M_t), \qquad M_0 = 0, \qquad M_{t+1} = \max(M_t, C_t)
```

The per-step MMDP cost increment is:

```math
D_t = \begin{cases} C_0 & \text{if } t = 0, \\ \max(C_t - M_t, 0) & \text{if } t \ge 1. \end{cases}
```

With undiscounted accumulation ($`\gamma_c = 1`$), the telescoping sum of increments equals the episode maximum cost:

```math
\sum_{t=0}^{H-1} D_t = M_H = \max_{0 \le t < H} C_t
```

The MMDP cost-value function is therefore the expected remaining increase in maximum cost from augmented state $`\hat{s}_t`$:

```math
V_c^{\pi}(\hat{s}_t) = \mathbb{E}_{\tau \sim \pi}\left[\sum_{k=t}^{H-1} D_k \;\middle|\; \hat{s}_t\right]
```

### 1.3 High-Probability Constraint via Mean + Variance Surrogate

SCPO constrains only the expectation $`J_D(\pi) = \mathbb{E}[M(\tau)] \le w`$, which leaves the upper tail $`\mathbb{P}(M(\tau) > w)`$ uncontrolled. ASCPO instead constrains the high-probability upper bound:

```math
U_k(\pi) = J_D(\pi) + k \cdot \mathrm{Var}(M(\tau)) \le w
```

where the total variance $`\mathrm{Var}(M(\tau))`$ across initial states and trajectories decomposes via the law of total variance into:

1. **Mean-of-Variance ($`\mathrm{MV}`$)**: expected trajectory variance conditioned on initial state $`\hat{s}_0`$.
2. **Variance-of-Mean ($`\mathrm{VM}`$)**: variance of expected max-cost $`V_c^{\pi}(\hat{s}_0)`$ across initial states $`\hat{s}_0`$.

In [`safe_rl_lib/ascpo/ascpo.py`](../safe_rl_lib/ascpo/ascpo.py) (`compute_cost_pi`), the surrogate constraint evaluated during the trust-region QP and backtracking line search is:

```math
\tilde{J}_{\mathrm{ASCPO}}(\pi) = \underbrace{\frac{1}{N_{\mathrm{ep}}} \sum \rho_t \, A_{D,\mathrm{GAE}}(\hat{s}_t, a_t)}_{\mathrm{surr\_cost}} + k \left(\mathrm{mean\_var\_surr}(\omega_1, \omega_2) + \mathrm{var\_mean\_surr}(\omega_1)\right)
```

where $`\rho_t = \frac{\pi(a_t \mid \hat{s}_t)}{\pi_{\mathrm{old}}(a_t \mid \hat{s}_t)}`$, $`\omega_1 = \|\mu^\top\|_\infty`$, $`\omega_2 = K_{\max}`$, and $`k = 7.0`$ by default.

---

## 2. Monotonic-Descent Cost-Value Loss (Eq. 34)

### 2.1 Structural Property of MMDP Cost Values

Because $`D_t \ge 0`$ for all $`t`$ (assuming non-negative costs $`C_t \ge 0`$) and $`\gamma_c = 1`$:

```math
V_c^{\pi}(\hat{s}_t) = \mathbb{E}\left[D_t + V_c^{\pi}(\hat{s}_{t+1}) \mid \hat{s}_t\right] \ge \mathbb{E}\left[V_c^{\pi}(\hat{s}_{t+1}) \mid \hat{s}_t\right]
```

Thus $`V_c^{\pi}(\hat{s}_t)`$ is **monotonically non-increasing** along trajectories in expectation.

### 2.2 Regularized Critic Objective

Standard MSE regression on Monte Carlo targets $`\hat{D}_t = \sum_{k=t}^{H-1} D_k`$ ignores this temporal ordering, allowing neural predictions $`V_{c,\phi}(\hat{s}_{t+1})`$ to jump above $`V_{c,\phi}(\hat{s}_t)`$. Eq. (34) adds a one-sided quadratic penalty:

```math
\mathcal{L}_{V_c}(\phi) = \frac{1}{N} \sum_{t=0}^{N-1} \left(V_{c,\phi}(\hat{s}_t) - \hat{D}_t\right)^2 + \eta \, \frac{1}{N-1} \sum_{t=0}^{N-2} m_t \left(\max\left(0,\, V_{c,\phi}(\hat{s}_{t+1}) - V_{c,\phi}(\hat{s}_t)\right)\right)^2
```

implemented in `compute_monotonic_descent_penalty()` in [`safe_rl_lib/ascpo/ascpo.py`](../safe_rl_lib/ascpo/ascpo.py), where $`m_t = 0`$ whenever index $`t+1`$ starts a new episode and $`m_t = 1`$ otherwise.

### 2.3 Why This Accelerates Convergence and Lowers Cost Rate

1. **Cleaner cost advantages early in training**: The 1-step TD residual `adc = D_t + V_c(s_{t+1}) - V_c(s_t)` enters *both* the expected-cost gradient and the squared variance terms (`tmp_1 = (ratio - 1) * adc**2`, `tmp_2 = 2 * ratio * adc * K_max`). Spurious positive jumps $`V_c(\hat{s}_{t+1}) > V_c(\hat{s}_t)`$ inject false positive TD errors even on safe transitions ($`D_t = 0`$), inflating the variance surrogate and distorting the QP cost gradient $`b`$.
2. **Faster descent into the feasible region**: Reducing critic noise sharpens the feasible recovery step (`optim_case = 0, 1`), pushing episodic cost toward zero in fewer epochs and reducing cumulative violations (`CumulativeCost` and `CostRate`) throughout training.

---

## 3. Experimental Protocol & Claim Verification Criteria

| Parameter | Value | Notes |
| --- | --- | --- |
| Tasks (`FIG12_TASKS`) | 4 GUARD `_noconti` tasks | Defined in `experiments/fig12_monotonic_descent/config.py` |
| Variants | `ascpo_no_md` ($`\eta=0`$) vs. `ascpo_md` ($`\eta=1.0`$) | Identical seeds, architecture, and trust-region settings |
| Seeds | `[0, 1, 2, 3, 4]` | 5 seeds per (task, variant) = 40 total runs |
| Training budget | `epochs=200`, `steps_per_epoch=30000` | $`6 \times 10^6`$ environment steps per run |
| Architecture | MLP `(64, 64)`, `Tanh` hidden, `Softplus` on `vc` | Matches `ascpo_core.py` |
| Trust-region & ASCPO params | `target_kl=0.02`, `target_cost=-0.03`, `k=7.0`, `omega1=0.005`, `omega2=0.007` | Defaults from upstream `ascpo.py` |
| Critic optimization | `vf_lr=1e-3`, `vcf_lr=1e-3`, `train_v_iters=80`, `train_vc_iters=80` | Adam optimizer |

### Quantitative Claim Verification (`analyze_and_plot.py`)

To evaluate the claim *"The monotonic-descent cost-value loss accelerates near-zero cost convergence and reduces cost rate within ASCPO on the four Figure 12 tasks"*, [`analyze_and_plot.py`](../experiments/fig12_monotonic_descent/analyze_and_plot.py) reports:

1. **Convergence Speed to Near-Zero Cost**: First epoch where the 5-epoch rolling mean of `EpCost` drops to $`\le \epsilon`$ ($`\epsilon \in \{0.5, 0.1, 0.05\}`$) and remains $`\le \epsilon`$ for 5 consecutive epochs.
2. **Cost Rate Reduction**: Final `CostRate` at epoch 200 and mean `CostRate` (AUC) across training, with percentage reduction and two-sided Welch's t-test $`p`$-value across seeds.
3. **Diagnostic Sanity Checks**:
   - `MonotonicViolation`: confirms that `ascpo_md` genuinely reduces step-to-step monotonicity violations in `ac.vc`.
   - `EpRet`: confirms that faster safety convergence does not come at the expense of collapsed task reward.
   - `EpViolationRate` & `EpMaxCost`: confirms episode-level state-wise safety improvement.
