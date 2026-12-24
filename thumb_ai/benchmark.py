"""
Reproducible benchmark suite comparing Thumb-AI TCV stopping against standard baselines
(Full-Run / Fixed-Schedule and Patience Early Stopping) across realistic training runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .hardware import CarbonTracker
from .integrations.parsers import load_auto
from .recommendation import Decision, RecommendationEngine
from .tcv import ComputeProfile, TCVCalculator
from .trajectory import Trajectory, TrajectoryPoint


@dataclass
class BenchmarkScenarioResult:
    """Comparison metrics for a single benchmark trajectory."""

    scenario_name: str
    total_steps: int
    tcv_stop_step: int
    patience_stop_step: int
    tcv_val_loss: float
    patience_val_loss: float
    oracle_best_val_loss: float
    tcv_regret: float
    patience_regret: float
    compute_saved_pct: float
    cost_saved_usd: float
    co2_saved_grams: float


@dataclass
class BenchmarkSummary:
    """Aggregate benchmark report across all scenarios."""

    scenarios: List[BenchmarkScenarioResult] = field(default_factory=list)
    avg_compute_saved_pct: float = 0.0
    total_cost_saved_usd: float = 0.0
    total_co2_saved_grams: float = 0.0
    avg_tcv_regret: float = 0.0
    avg_patience_regret: float = 0.0


def _build_benchmark_scenarios() -> Dict[str, Trajectory]:
    """Load real-world trained neural network trajectories from examples/."""
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    return {
        "UCI Breast Cancer (MLP)": load_auto(examples_dir / "real_mlp_breast_cancer.csv"),
        "UCI Digits (MLP)": load_auto(examples_dir / "real_mlp_digits.csv"),
        "UCI Digits (Overfit)": load_auto(examples_dir / "real_mlp_digits_overfit.csv"),
        "UCI Digits (High-LR)": load_auto(examples_dir / "real_mlp_digits_unstable.csv"),
    }


def _simulate_patience_stop(trajectory: Trajectory, patience: int = 4, min_delta: float = 0.002) -> int:
    """Standard early-stopping baseline with fixed patience window."""
    best = float("inf")
    wait = 0
    for pt in trajectory.points:
        val = pt.val_loss
        if val is None:
            continue
        if val < best - min_delta:
            best = val
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                return pt.step
    return trajectory[-1].step


def run_benchmark(
    hardware_name: str = "NVIDIA A100 SXM4 80GB",
    gpu_cost_per_hour: float = 2.50,
    num_gpus: int = 8,
    horizon_steps: int = 500,
    region: str = "global-average",
) -> BenchmarkSummary:
    """
    Execute the stopping benchmark across all scenarios and return quantitative savings.
    """
    scenarios = _build_benchmark_scenarios()
    profile = ComputeProfile(
        hardware_name=hardware_name,
        cost_per_gpu_hour=gpu_cost_per_hour,
        num_gpus=num_gpus,
    )
    calc = TCVCalculator(profile)
    engine = RecommendationEngine(calculator=calc)
    tracker = CarbonTracker(hardware_name=hardware_name, num_devices=num_gpus, region=region)

    results: List[BenchmarkScenarioResult] = []
    for name, traj in scenarios.items():
        total_steps = traj[-1].step
        val_losses = [p.val_loss for p in traj.points if p.val_loss is not None]
        oracle_best = min(val_losses)

        # Simulate online streaming evaluation for Thumb-AI
        tcv_stop_step = total_steps
        for idx in range(4, len(traj) + 1):
            prefix = Trajectory(points=traj.points[:idx])
            rec = engine.evaluate(prefix, horizon_steps=horizon_steps, metric_key="val_loss")
            if rec.action in (Decision.STOP, Decision.CHECKPOINT_NOW):
                tcv_stop_step = prefix[-1].step
                break

        patience_stop_step = _simulate_patience_stop(traj, patience=4)

        tcv_best_pt = Trajectory(points=[p for p in traj.points if p.step <= tcv_stop_step]).best_checkpoint("val_loss")
        pat_best_pt = Trajectory(points=[p for p in traj.points if p.step <= patience_stop_step]).best_checkpoint("val_loss")

        tcv_val = tcv_best_pt.val_loss if tcv_best_pt and tcv_best_pt.val_loss is not None else val_losses[-1]
        pat_val = pat_best_pt.val_loss if pat_best_pt and pat_best_pt.val_loss is not None else val_losses[-1]

        saved_steps = max(0, total_steps - tcv_stop_step)
        compute_saved_pct = (saved_steps / max(total_steps, 1)) * 100.0

        cost_per_step = calc._estimate_cost_per_step(traj)
        cost_saved_usd = saved_steps * cost_per_step

        dt = (traj[-1].time_seconds - traj[0].time_seconds) if (traj[-1].time_seconds and traj[0].time_seconds) else total_steps * 0.5
        sec_per_step = dt / max(total_steps - traj[0].step, 1)
        saved_hours = (saved_steps * sec_per_step) / 3600.0
        co2_saved_grams = tracker.compute_impact(saved_hours).carbon_emissions_kg * 1000.0

        results.append(
            BenchmarkScenarioResult(
                scenario_name=name,
                total_steps=total_steps,
                tcv_stop_step=tcv_stop_step,
                patience_stop_step=patience_stop_step,
                tcv_val_loss=round(tcv_val, 4),
                patience_val_loss=round(pat_val, 4),
                oracle_best_val_loss=round(oracle_best, 4),
                tcv_regret=round(max(0.0, tcv_val - oracle_best), 4),
                patience_regret=round(max(0.0, pat_val - oracle_best), 4),
                compute_saved_pct=round(compute_saved_pct, 1),
                cost_saved_usd=round(cost_saved_usd, 2),
                co2_saved_grams=round(co2_saved_grams, 2),
            )
        )

    n = max(len(results), 1)
    return BenchmarkSummary(
        scenarios=results,
        avg_compute_saved_pct=round(sum(r.compute_saved_pct for r in results) / n, 1),
        total_cost_saved_usd=round(sum(r.cost_saved_usd for r in results), 2),
        total_co2_saved_grams=round(sum(r.co2_saved_grams for r in results), 2),
        avg_tcv_regret=round(sum(r.tcv_regret for r in results) / n, 4),
        avg_patience_regret=round(sum(r.patience_regret for r in results) / n, 4),
    )
