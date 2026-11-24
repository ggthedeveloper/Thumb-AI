#!/usr/bin/env python3
"""
Advanced demonstration of Thumb-AI optimal stopping frontier, uncertainty intervals,
and carbon tracking for an LLM pretraining run.
"""

from pathlib import Path
from thumb_ai import (
    CarbonTracker,
    FrontierAnalyzer,
    RecommendationEngine,
    TCVCalculator,
    Trajectory,
    TrajectoryDiagnostics,
)
from thumb_ai.hardware import HARDWARE_PRESETS


def main():
    csv_path = Path(__file__).parent / "llama3_pretrain_7b.csv"
    print(f"Loading LLM 7B pretraining trajectory from: {csv_path}")
    traj = Trajectory.from_csv(csv_path)

    hw = HARDWARE_PRESETS["NVIDIA H100 SXM5 80GB"]
    cost_per_gpu_hour = hw.typical_cost_per_hour
    num_gpus = 8

    calc = TCVCalculator()
    engine = RecommendationEngine(calculator=calc)
    rec = engine.evaluate(traj, horizon_steps=2000, metric_key="val_loss")

    # Analyze optimal stopping frontier
    frontier_analyzer = FrontierAnalyzer()
    cost_per_step = (0.8 / 3600.0) * cost_per_gpu_hour * num_gpus  # ~0.8s per step
    frontier = frontier_analyzer.analyze_frontier(
        trajectory=traj,
        cost_per_step=cost_per_step,
        max_horizon=10000,
    )

    # Carbon tracking
    tracker = CarbonTracker(hardware_name="NVIDIA H100 SXM5 80GB", num_devices=8, region="us-west-oregon")
    impact = tracker.compute_impact(duration_hours=frontier.recommended_horizon * (0.8 / 3600.0))

    # Diagnostics
    diag = TrajectoryDiagnostics()
    health = diag.analyze(traj)

    print("\n" + "=" * 60)
    print("🧠 THUMB-AI ADVANCED FRONTIER REPORT")
    print("=" * 60)
    print(f"Current Step            : {traj[-1].step}")
    print(f"Current Validation Loss : {rec.tcv.current_performance:.4f}")
    print(f"Neural Scaling Model    : {rec.tcv.model_name} (R² = {rec.tcv.fit_r2:.3f})")
    print(f"Pareto Optimal Stop     : Step {frontier.optimal_stop_step} (+{frontier.recommended_horizon} steps)")
    print(f"Expected Gain at Stop   : ΔLoss = {frontier.expected_gain:.4f}")
    print(f"Projected Cost to Stop  : ${frontier.estimated_cost_usd:.2f} USD")
    print(f"Return on Compute Inv.  : {frontier.return_on_compute_investment:.4f} loss/dollar")
    print(f"Decision Recommendation : [{rec.action.value}] (Confidence: {rec.confidence * 100:.1f}%)")
    print(f"Environmental Impact    : {impact.carbon_emissions_kg:.2f} kg CO2eq ({impact.energy_kwh:.1f} kWh)")
    print(f"Trajectory Health       : {health.overall_health}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
