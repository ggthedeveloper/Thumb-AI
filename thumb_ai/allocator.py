"""
Fleet Capital Allocator: Portfolio-level GPU budget reallocation across concurrent runs.

Treats concurrent training experiments as competing compute investments:
- Scores each run by marginal Gain-per-Dollar (ROCI) and Regime health
- Recommends TERMINATE / REALLOCATE for overfitting, spiking, or plateaued runs
- Reallocates freed GPU budget to the highest-ROI scaling runs
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .recommendation import Decision, RecommendationEngine
from .regime import RegimeDetector, TrainingRegime
from .tcv import ComputeProfile, TCVCalculator
from .trajectory import Trajectory


@dataclass
class RunAllocation:
    """Capital allocation decision for a single training run in a fleet."""

    run_name: str
    current_step: int
    current_loss: float
    regime: str
    decision: str
    normalized_tcv: float
    gain_per_dollar: float
    allocation_action: str  # "BOOST", "MAINTAIN", "REALLOCATE"
    assigned_budget_usd: float
    budget_share_pct: float
    rationale: str


@dataclass
class FleetAllocationReport:
    """Portfolio-level compute reallocation summary across all active runs."""

    total_budget_usd: float
    freed_budget_usd: float
    runs_stopped: int
    runs_boosted: int
    expected_portfolio_gain: float
    allocations: List[RunAllocation] = field(default_factory=list)


class FleetAllocator:
    """Allocates shared GPU budgets across multiple concurrent training runs."""

    def __init__(
        self,
        compute_profile: Optional[ComputeProfile] = None,
        horizon_steps: int = 500,
    ):
        self.profile = compute_profile or ComputeProfile()
        self.horizon_steps = horizon_steps
        self.calculator = TCVCalculator(self.profile)
        self.engine = RecommendationEngine(calculator=self.calculator)
        self.regime_detector = RegimeDetector()

    def allocate(
        self,
        runs: Dict[str, Trajectory],
        total_budget_usd: float = 100.0,
        metric_key: str = "val_loss",
    ) -> FleetAllocationReport:
        if not runs:
            return FleetAllocationReport(
                total_budget_usd=total_budget_usd,
                freed_budget_usd=0.0,
                runs_stopped=0,
                runs_boosted=0,
                expected_portfolio_gain=0.0,
            )

        equal_share = total_budget_usd / len(runs)
        scored = []
        freed_budget = 0.0
        runs_stopped = 0

        for name, traj in runs.items():
            eff_metric = metric_key
            if eff_metric == "val_loss" and sum(1 for p in traj.points if p.val_loss is not None) < 3:
                eff_metric = "train_loss"
            rec = self.engine.evaluate(traj, horizon_steps=self.horizon_steps, metric_key=eff_metric)
            reg = self.regime_detector.detect(traj, metric_key=eff_metric)
            cost = max(rec.tcv.expected_delta_compute_cost, 1e-4)
            gain = max(0.0, rec.tcv.expected_delta_performance)
            gain_per_dollar = gain / cost

            should_stop = (
                rec.action in (Decision.STOP, Decision.CHECKPOINT_NOW)
                or reg.current_regime in (TrainingRegime.OVERFITTING, TrainingRegime.UNSTABLE)
            )
            if should_stop:
                freed_budget += equal_share
                runs_stopped += 1

            scored.append(
                {
                    "name": name,
                    "traj": traj,
                    "rec": rec,
                    "reg": reg,
                    "gain": gain,
                    "gain_per_dollar": gain_per_dollar,
                    "should_stop": should_stop,
                }
            )

        # Compute weights for active (non-stopped) runs proportional to gain_per_dollar
        active = [s for s in scored if not s["should_stop"]]
        total_weight = sum(max(s["gain_per_dollar"], 1e-6) for s in active)

        allocations: List[RunAllocation] = []
        runs_boosted = 0
        expected_portfolio_gain = 0.0

        for s in scored:
            rec = s["rec"]
            reg = s["reg"]
            traj = s["traj"]

            if s["should_stop"]:
                assigned = 0.0
                action = "REALLOCATE"
                rationale = f"Stopped ({reg.current_regime.value}); freed ${equal_share:.2f} for higher-ROI runs."
            else:
                w = max(s["gain_per_dollar"], 1e-6) / max(total_weight, 1e-6)
                assigned = total_budget_usd * w
                if assigned > equal_share * 1.1:
                    action = "BOOST"
                    runs_boosted += 1
                    rationale = f"High marginal return ({s['gain_per_dollar']:.4f} ΔLoss/$); boosted +${assigned - equal_share:.2f}."
                else:
                    action = "MAINTAIN"
                    rationale = f"Steady scaling ({reg.current_regime.value}); maintain compute allocation."
                expected_portfolio_gain += s["gain"] * (assigned / max(equal_share, 1e-4))

            allocations.append(
                RunAllocation(
                    run_name=s["name"],
                    current_step=traj[-1].step,
                    current_loss=round(rec.tcv.current_performance, 4),
                    regime=reg.current_regime.value,
                    decision=rec.action.value,
                    normalized_tcv=round(rec.tcv.normalized_tcv, 3),
                    gain_per_dollar=round(s["gain_per_dollar"], 4),
                    allocation_action=action,
                    assigned_budget_usd=round(assigned, 2),
                    budget_share_pct=round((assigned / max(total_budget_usd, 1e-6)) * 100.0, 1),
                    rationale=rationale,
                )
            )

        # Sort boosted first, then maintain, then reallocate
        order = {"BOOST": 0, "MAINTAIN": 1, "REALLOCATE": 2}
        allocations.sort(key=lambda a: (order.get(a.allocation_action, 3), -a.gain_per_dollar))

        return FleetAllocationReport(
            total_budget_usd=round(total_budget_usd, 2),
            freed_budget_usd=round(freed_budget, 2),
            runs_stopped=runs_stopped,
            runs_boosted=runs_boosted,
            expected_portfolio_gain=round(expected_portfolio_gain, 4),
            allocations=allocations,
        )
