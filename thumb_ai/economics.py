"""
Compute economics and marginal cost-of-improvement analysis for ML training.

Quantifies:
- Marginal cost ($ USD) per 0.01 loss reduction at the current step
- Cost-escalation multiplier vs. early training
- Analytical break-even step where marginal gain/$ falls below threshold
- Tangible opportunity-cost equivalents for saved compute
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .scaling import ScalingLawSelector
from .tcv import ComputeProfile, TCVCalculator
from .trajectory import Trajectory


@dataclass
class ComputeEconomicsReport:
    """Economic efficiency metrics for a single training trajectory."""

    cost_per_step_usd: float
    marginal_cost_per_001_loss_usd: float
    early_cost_per_001_loss_usd: float
    cost_escalation_factor: float  # Current marginal cost / early marginal cost
    break_even_step: Optional[int]
    opportunity_equivalent: str


class ComputeEconomicsAnalyzer:
    """Computes dollar-per-improvement curves and break-even compute horizons."""

    def __init__(
        self,
        compute_profile: Optional[ComputeProfile] = None,
        min_gain_per_dollar: float = 0.002,
    ):
        self.profile = compute_profile or ComputeProfile()
        self.calculator = TCVCalculator(self.profile)
        self.min_gain_per_dollar = min_gain_per_dollar

    def analyze(
        self,
        trajectory: Trajectory,
        metric_key: str = "val_loss",
        higher_is_better: bool = False,
    ) -> ComputeEconomicsReport:
        if len(trajectory) < 3:
            raise ValueError("Trajectory must have at least 3 points for economics analysis")

        pts = [p for p in trajectory.points if getattr(p, metric_key, None) is not None]
        if len(pts) < 3:
            pts = [p for p in trajectory.points if p.train_loss is not None]
            metric_key = "train_loss"

        import numpy as np

        steps = np.array([p.step for p in pts], dtype=float)
        vals = np.array([float(getattr(p, metric_key)) for p in pts], dtype=float)

        cost_per_step = self.calculator._estimate_cost_per_step(trajectory)
        fit = ScalingLawSelector.fit_best(steps, vals)

        curr_step = float(steps[-1])
        early_step = float(steps[min(1, len(steps) - 1)])

        def marginal_cost_for_001(s: float) -> float:
            # Finite difference slope over 100 steps
            ds = 100.0
            y1 = float(fit.predict(s))
            y2 = float(fit.predict(s + ds))
            gain = (y2 - y1) if higher_is_better else (y1 - y2)
            if gain <= 1e-6:
                return 999.99
            cost_ds = ds * cost_per_step
            return min(999.99, cost_ds * (0.01 / gain))

        curr_mc = marginal_cost_for_001(curr_step)
        early_mc = marginal_cost_for_001(early_step)
        escalation = curr_mc / max(early_mc, 1e-4)

        # Find break-even step in [curr_step, curr_step + 10000]
        break_even: Optional[int] = None
        for probe in range(int(curr_step), int(curr_step) + 10000, 100):
            y1 = float(fit.predict(probe))
            y2 = float(fit.predict(probe + 100))
            gain = (y2 - y1) if higher_is_better else (y1 - y2)
            cost_100 = 100.0 * cost_per_step
            gain_per_dollar = gain / max(cost_100, 1e-6)
            if gain_per_dollar < self.min_gain_per_dollar:
                break_even = probe
                break

        # Opportunity equivalent for 500-step horizon cost
        horizon_cost = 500.0 * cost_per_step
        eval_runs = max(1, int(horizon_cost / 0.05))
        if curr_mc > 10.0:
            opp = f"Next 0.01 loss drop costs ~${curr_mc:.2f} ({escalation:.1f}x early rate); reallocation advised."
        else:
            opp = f"500-step horizon (${horizon_cost:.2f}) equals ~{eval_runs:,} benchmark eval batches."

        return ComputeEconomicsReport(
            cost_per_step_usd=round(cost_per_step, 6),
            marginal_cost_per_001_loss_usd=round(curr_mc, 2),
            early_cost_per_001_loss_usd=round(early_mc, 2),
            cost_escalation_factor=round(escalation, 2),
            break_even_step=break_even,
            opportunity_equivalent=opp,
        )
