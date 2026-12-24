"""
Counterfactual strategy simulator for compute-aware training decisions.

Compares three actionable strategies over a target horizon:
1. CONTINUE_AS_IS: Maintain current hyperparameters and LR schedule.
2. LR_COOLDOWN_NOW: Trigger immediate cosine/WSD learning-rate decay to harvest
   annealing gains before stopping.
3. STOP_NOW: Halt training immediately and deploy the best observed checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .hardware import CarbonTracker
from .regime import RegimeDetector, TrainingRegime
from .tcv import ComputeProfile, TCVCalculator
from .trajectory import Trajectory


@dataclass
class StrategyOutcome:
    """Projected outcome for a single counterfactual training strategy."""

    strategy_id: str  # "CONTINUE_AS_IS", "LR_COOLDOWN_NOW", "STOP_NOW"
    label: str
    horizon_steps: int
    projected_metric: float
    expected_gain: float
    marginal_cost_usd: float
    marginal_co2_grams: float
    efficiency_score: float  # Gain per USD (higher is better)
    recommended: bool = False
    rationale: str = ""


@dataclass
class CounterfactualAnalysis:
    """Comparison across all candidate training continuation strategies."""

    best_strategy: str
    current_regime: TrainingRegime
    current_metric: float
    best_checkpoint_step: Optional[int]
    strategies: List[StrategyOutcome] = field(default_factory=list)


class CounterfactualSimulator:
    """
    Evaluates counterfactual interventions ('Continue' vs 'LR Cooldown' vs 'Stop')
    using trajectory scaling fits, regime state, and hardware cost/carbon models.
    """

    def __init__(
        self,
        compute_profile: Optional[ComputeProfile] = None,
        region: str = "global-average",
    ):
        self.profile = compute_profile or ComputeProfile()
        self.calculator = TCVCalculator(self.profile)
        self.regime_detector = RegimeDetector()
        self.carbon_tracker = CarbonTracker(
            hardware_name=self.profile.hardware_name,
            num_devices=self.profile.num_gpus,
            region=region,
        )

    def simulate(
        self,
        trajectory: Trajectory,
        horizon_steps: int = 500,
        metric_key: str = "val_loss",
        higher_is_better: bool = False,
    ) -> CounterfactualAnalysis:
        if len(trajectory) < 3:
            raise ValueError("Trajectory must have at least 3 points for counterfactual simulation")

        regime_report = self.regime_detector.detect(trajectory, metric_key=metric_key)
        tcv_est = self.calculator.calculate_tcv(
            trajectory=trajectory,
            horizon_steps=horizon_steps,
            metric_key=metric_key,
            higher_is_better=higher_is_better,
        )

        best_pt = trajectory.best_checkpoint(key=metric_key, higher_is_better=higher_is_better)
        best_step = best_pt.step if best_pt else trajectory[-1].step
        curr_val = tcv_est.current_performance

        # Estimate marginal cost & CO2 for horizon_steps
        cost_usd = tcv_est.expected_delta_compute_cost
        sec_per_step = self.profile.seconds_per_step or 0.5
        valid_times = [
            (p.step, p.time_seconds) for p in trajectory.points if p.time_seconds is not None
        ]
        if len(valid_times) >= 2:
            dt = valid_times[-1][1] - valid_times[0][1]
            ds = valid_times[-1][0] - valid_times[0][0]
            if ds > 0 and dt > 0:
                sec_per_step = dt / ds

        horizon_hours = (horizon_steps * sec_per_step) / 3600.0
        co2_grams = self.carbon_tracker.compute_impact(horizon_hours).carbon_emissions_kg * 1000.0

        # Strategy 1: Continue As-Is
        gain_continue = max(0.0, tcv_est.expected_delta_performance)
        eff_continue = gain_continue / max(cost_usd, 1e-4)

        # Strategy 2: Trigger LR Cooldown / Annealing Now
        # In WSD/cosine schedules, decaying LR harvests ~1.25x-1.6x of remaining
        # local curvature gain if currently in PLATEAU or SCALING with high LR,
        # but yields 0 benefit if already OVERFITTING or UNSTABLE.
        last_lr = trajectory[-1].learning_rate
        cooldown_cost = cost_usd * 0.6  # Cooldown typically uses shorter horizon (60%)
        cooldown_co2 = co2_grams * 0.6

        if regime_report.current_regime in (TrainingRegime.OVERFITTING, TrainingRegime.UNSTABLE):
            gain_cooldown = 0.0
            proj_cooldown = curr_val
            cooldown_rationale = "Cooldown cannot fix generalization divergence or instability; rollback recommended."
        elif regime_report.current_regime == TrainingRegime.PLATEAU and (last_lr is None or last_lr > 5e-5):
            # Plateau with non-trivial LR: annealing unlocks step-down gain
            base_gap = max(gain_continue, abs(curr_val) * 0.025)
            gain_cooldown = base_gap * 1.5
            proj_cooldown = (curr_val + gain_cooldown) if higher_is_better else max(0.0, curr_val - gain_cooldown)
            cooldown_rationale = "Loss plateaued at elevated LR; immediate annealing harvests sharp convergence drop."
        elif regime_report.current_regime == TrainingRegime.COOLDOWN:
            gain_cooldown = gain_continue * 1.05
            proj_cooldown = tcv_est.projected_performance
            cooldown_rationale = "Already in LR cooldown; maintain decay until horizon completion."
        else:
            gain_cooldown = gain_continue * 1.15
            proj_cooldown = (curr_val + gain_cooldown) if higher_is_better else max(0.0, curr_val - gain_cooldown)
            cooldown_rationale = "Early LR decay trades long-term ceiling for faster short-horizon convergence."

        eff_cooldown = gain_cooldown / max(cooldown_cost, 1e-4)

        # Strategy 3: Stop Now & Deploy Best Checkpoint
        best_val = getattr(best_pt, metric_key, curr_val) if best_pt else curr_val
        if best_val is None:
            best_val = curr_val

        stop_rationale = (
            f"Zero additional compute cost (${0.0:.2f}) and zero extra CO2; "
            f"deploy checkpoint from step {best_step}."
        )

        # Select optimal strategy
        if regime_report.current_regime in (TrainingRegime.OVERFITTING, TrainingRegime.UNSTABLE):
            best_id = "STOP_NOW"
        elif tcv_est.normalized_tcv < 0.10 and regime_report.current_regime == TrainingRegime.PLATEAU:
            # If plateaued and cooldown efficiency clearly beats threshold, recommend cooldown; else stop
            if eff_cooldown > eff_continue * 1.25 and gain_cooldown > 0.005:
                best_id = "LR_COOLDOWN_NOW"
            else:
                best_id = "STOP_NOW"
        elif regime_report.current_regime == TrainingRegime.PLATEAU and (last_lr is None or last_lr > 1e-4):
            best_id = "LR_COOLDOWN_NOW"
        elif tcv_est.normalized_tcv >= 0.20:
            best_id = "CONTINUE_AS_IS"
        else:
            best_id = "STOP_NOW"

        strategies = [
            StrategyOutcome(
                strategy_id="CONTINUE_AS_IS",
                label="Continue Training As-Is",
                horizon_steps=horizon_steps,
                projected_metric=round(tcv_est.projected_performance, 5),
                expected_gain=round(gain_continue, 5),
                marginal_cost_usd=round(cost_usd, 2),
                marginal_co2_grams=round(co2_grams, 2),
                efficiency_score=round(eff_continue, 5),
                recommended=(best_id == "CONTINUE_AS_IS"),
                rationale=(
                    f"Projected {tcv_est.model_name} improvement of {gain_continue:.4f} "
                    f"over {horizon_steps} steps."
                ),
            ),
            StrategyOutcome(
                strategy_id="LR_COOLDOWN_NOW",
                label="Trigger LR Cooldown Now",
                horizon_steps=int(horizon_steps * 0.6),
                projected_metric=round(proj_cooldown, 5),
                expected_gain=round(gain_cooldown, 5),
                marginal_cost_usd=round(cooldown_cost, 2),
                marginal_co2_grams=round(cooldown_co2, 2),
                efficiency_score=round(eff_cooldown, 5),
                recommended=(best_id == "LR_COOLDOWN_NOW"),
                rationale=cooldown_rationale,
            ),
            StrategyOutcome(
                strategy_id="STOP_NOW",
                label="Stop & Deploy Best Checkpoint",
                horizon_steps=0,
                projected_metric=round(float(best_val), 5),
                expected_gain=0.0,
                marginal_cost_usd=0.0,
                marginal_co2_grams=0.0,
                efficiency_score=0.0,
                recommended=(best_id == "STOP_NOW"),
                rationale=stop_rationale,
            ),
        ]

        return CounterfactualAnalysis(
            best_strategy=best_id,
            current_regime=regime_report.current_regime,
            current_metric=round(curr_val, 5),
            best_checkpoint_step=best_step,
            strategies=strategies,
        )
