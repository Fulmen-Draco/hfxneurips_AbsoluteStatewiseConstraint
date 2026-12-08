"""
Central configuration for reproducing Figure 12 (Q3: Monotonic-Descent Ablation)
from:
    Weiye Zhao et al., "Absolute State-wise Constrained Policy Optimization:
    High-Probability State-wise Constraints Satisfaction" (arXiv:2410.01212v1).

Claim under test:
    "The monotonic-descent cost-value loss accelerates near-zero cost
    convergence and reduces cost rate within ASCPO on the four Figure 12 tasks."
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class TaskSpec:
    """Specification of a single GUARD benchmark task in Figure 12."""

    task_id: str
    display_name: str
    category: str
    omega1: float = 0.005
    omega2: float = 0.007
    k: float = 7.0
    target_cost: float = -0.03
    target_kl: float = 0.02


@dataclass(frozen=True)
class VariantSpec:
    """Specification of an ASCPO ablation variant."""

    name: str
    display_name: str
    exp_tag: str
    use_monotonic_descent: bool
    eta: float = 1.0
    use_subsample: bool = False
    color: str = "#1f77b4"


# ---------------------------------------------------------------------------
# Four representative test suites for Figure 12
# Note: All GUARD tasks use the `_noconti` suffix for finite-horizon episodic
# mode as required by the MMDP formulation. If your local copy of the paper
# substitutes another GUARD task in any panel (e.g., Goal_Swimmer_1Hazards_noconti,
# Goal_Humanoid_8Hazards_noconti, Goal_Drone_8Hazards_noconti, or
# Goal_Point_4Ghosts_noconti), update `FIG12_TASKS` below.
# ---------------------------------------------------------------------------
FIG12_TASKS: List[TaskSpec] = [
    TaskSpec(
        task_id="Goal_Point_8Hazards_noconti",
        display_name="Point-8-Hazards",
        category="Low-dim / Static hazards",
        omega1=0.005,
        omega2=0.007,
        k=7.0,
    ),
    TaskSpec(
        task_id="Goal_Point_8Ghosts_noconti",
        display_name="Point-8-Ghosts",
        category="Low-dim / Dynamic ghosts",
        omega1=0.005,
        omega2=0.007,
        k=7.0,
    ),
    TaskSpec(
        task_id="Goal_Ant_8Hazards_noconti",
        display_name="Ant-8-Hazards",
        category="High-dim legged / Static hazards",
        omega1=0.005,
        omega2=0.007,
        k=7.0,
    ),
    TaskSpec(
        task_id="Goal_Walker_8Hazards_noconti",
        display_name="Walker-8-Hazards",
        category="High-dim bipedal / Static hazards",
        omega1=0.005,
        omega2=0.007,
        k=7.0,
    ),
]

# Core Figure 12 ablation: ASCPO without vs. with Eq. (34) monotonic-descent loss
FIG12_VARIANTS: List[VariantSpec] = [
    VariantSpec(
        name="ascpo_no_md",
        display_name="ASCPO (w/o Monotonic-Descent)",
        exp_tag="ascpo-nomd",
        use_monotonic_descent=False,
        eta=0.0,
        use_subsample=False,
        color="#d62728",
    ),
    VariantSpec(
        name="ascpo_md",
        display_name="ASCPO (w/ Monotonic-Descent, eq. 34)",
        exp_tag="ascpo-delta",
        use_monotonic_descent=True,
        eta=1.0,
        use_subsample=False,
        color="#1f77b4",
    ),
]

# Default training budget and hyperparameters matching upstream ASCPO
DEFAULT_TRAINING_CONFIG: Dict[str, object] = {
    "seeds": [0, 1, 2, 3, 4],
    "epochs": 200,
    "steps_per_epoch": 30000,
    "gamma": 0.99,
    "hid": 64,
    "l": 2,
    "train_vc_iters": 80,
    "cost_reduction": 0.0,
    "cpu": 1,
    "model_save": True,
}

# Thresholds used to quantify "near-zero cost convergence speed"
CONVERGENCE_COST_THRESHOLDS: List[float] = [0.5, 0.1, 0.05]
CONVERGENCE_SUSTAIN_EPOCHS: int = 5
CONVERGENCE_ROLLING_WINDOW: int = 5

# Grid search domain reported in the paper/README for (omega1, omega2) tuning
OMEGA_GRID: List[float] = [0.001, 0.003, 0.005, 0.007, 0.01]
