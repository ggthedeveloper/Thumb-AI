"""
Command-line interface for Thumb-AI trajectory evaluation, simulation, and interactive dashboard.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .dashboard import run_dashboard
from .diagnostics import TrajectoryDiagnostics
from .frontier import FrontierAnalyzer
from .hardware import HARDWARE_PRESETS, REGIONAL_CARBON_INTENSITY, CarbonTracker
from .plot import render_ascii_chart, sparkline
from .recommendation import Decision, RecommendationEngine
from .tcv import ComputeProfile, TCVCalculator
from .trajectory import Trajectory, TrajectoryPoint


def _create_synthetic_trajectory(scenario: str = "converging") -> Trajectory:
    """Generate a realistic training trajectory for testing and demonstration."""
    import math

    traj = Trajectory()
    steps = list(range(100, 2100, 100))

    if scenario == "converging":
        for s in steps:
            train = 2.5 * (s / 100.0) ** (-0.35)
            val = train * 1.08 + 0.02
            traj.add_point(
                TrajectoryPoint(
                    step=s,
                    train_loss=round(train, 4),
                    val_loss=round(val, 4),
                    time_seconds=round(s * 0.4, 2),
                    learning_rate=3e-4,
                )
            )
    elif scenario == "overfitting":
        for s in steps:
            train = 2.5 * (s / 100.0) ** (-0.4)
            val = 2.5 * (s / 100.0) ** (-0.4) if s <= 800 else 1.2 + (s - 800) * 0.0006
            traj.add_point(
                TrajectoryPoint(
                    step=s,
                    train_loss=round(train, 4),
                    val_loss=round(val, 4),
                    time_seconds=round(s * 0.4, 2),
                    learning_rate=1e-4,
                )
            )
    else:  # plateau
        for s in steps:
            train = 0.45 + 0.001 * math.sin(s)
            val = 0.48 + 0.001 * math.cos(s)
            traj.add_point(
                TrajectoryPoint(
                    step=s,
                    train_loss=round(train, 4),
                    val_loss=round(val, 4),
                    time_seconds=round(s * 0.4, 2),
                    learning_rate=5e-4,
                )
            )
    return traj


def _load_trajectory(path: Path) -> Trajectory:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() == ".csv":
        return Trajectory.from_csv(path)
    return Trajectory.from_json(path)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="thumb-ai",
        description="Compute-Aware Training Continuation Intelligence for ML/DL/LLM models.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze training curve from CSV or JSON")
    analyze_parser.add_argument("file", type=Path, help="Path to training logs (CSV or JSON)")
    analyze_parser.add_argument("--metric", default="val_loss", help="Metric key to evaluate (default: val_loss)")
    analyze_parser.add_argument("--horizon", type=int, default=500, help="Future steps horizon (default: 500)")
    analyze_parser.add_argument("--higher-is-better", action="store_true", help="Set if metric improves when increasing")
    analyze_parser.add_argument("--gpu-cost", type=float, default=2.50, help="Dollar cost per GPU hour")
    analyze_parser.add_argument("--hardware", default="NVIDIA A100 SXM4 80GB", help="Hardware accelerator name")
    analyze_parser.add_argument("--num-gpus", type=int, default=1, help="Number of accelerator devices")
    analyze_parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    # Simulate command
    sim_parser = subparsers.add_parser("simulate", help="Run simulation on synthetic training curves")
    sim_parser.add_argument(
        "--scenario",
        choices=["converging", "overfitting", "plateau"],
        default="converging",
        help="Scenario to simulate",
    )
    sim_parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    # Plot command
    plot_parser = subparsers.add_parser("plot", help="Render ASCII trajectory curve in terminal")
    plot_parser.add_argument("file", type=Path, help="Path to training logs (CSV or JSON)")
    plot_parser.add_argument("--metric", default="val_loss", help="Metric to plot (default: val_loss)")
    plot_parser.add_argument("--horizon", type=int, default=500, help="Future horizon steps to project")

    # Diagnose command
    diag_parser = subparsers.add_parser("diagnose", help="Run deep pathology and anomaly diagnostics")
    diag_parser.add_argument("file", type=Path, help="Path to training logs (CSV or JSON)")
    diag_parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    # Hardware command
    subparsers.add_parser("hardware", help="List supported GPU/TPU accelerator profiles")

    # Compare command
    comp_parser = subparsers.add_parser("compare", help="Compare multiple training runs side-by-side")
    comp_parser.add_argument("files", nargs="+", type=Path, help="List of trajectory log files")

    # Dashboard command
    dash_parser = subparsers.add_parser("dashboard", help="Launch interactive web studio")
    dash_parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    dash_parser.add_argument("--port", type=int, default=8501, help="Server port (default: 8501)")

    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    if args.command == "dashboard":
        run_dashboard(host=args.host, port=args.port)
        return 0

    if args.command == "hardware":
        print("\n⚡ Supported Accelerator Hardware Profiles:")
        print("─" * 78)
        print(f"{'Hardware Model':<28} {'TDP (W)':<10} {'TFLOPS (FP16)':<16} {'Cost ($/hr)':<12} {'Cloud'}")
        print("─" * 78)
        for name, spec in HARDWARE_PRESETS.items():
            cloud_str = "Yes" if spec.is_cloud else "Local"
            print(f"{name:<28} {spec.tdp_watts:<10.0f} {spec.tflops_fp16:<16.1f} ${spec.typical_cost_per_hour:<11.2f} {cloud_str}")
        print("─" * 78 + "\n")
        return 0

    if args.command == "plot":
        try:
            traj = _load_trajectory(args.file)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        steps = [p.step for p in traj.points]
        vals = [getattr(p, args.metric, None) or p.train_loss for p in traj.points]
        valid = [(s, v) for s, v in zip(steps, vals) if v is not None]
        if not valid:
            print(f"No valid data points for metric {args.metric}")
            return 1
        v_steps, v_vals = zip(*valid)

        # Compute projected curve
        calc = TCVCalculator()
        est = calc.calculate_tcv(traj, horizon_steps=args.horizon, metric_key=args.metric)
        proj_steps = [v_steps[-1], v_steps[-1] + args.horizon]
        proj_vals = [est.current_performance, est.projected_performance]

        chart_str = render_ascii_chart(
            steps=v_steps,
            values=v_vals,
            projected_steps=proj_steps,
            projected_values=proj_vals,
            title=f"Thumb-AI Curve: {args.file.name}",
        )
        print("\n" + chart_str + "\n")
        return 0

    if args.command == "diagnose":
        try:
            traj = _load_trajectory(args.file)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        diag = TrajectoryDiagnostics()
        rep = diag.analyze(traj)
        if args.json:
            payload = {
                "overall_health": rep.overall_health,
                "is_safe_to_continue": rep.is_safe_to_continue,
                "rollback_step": rep.recommended_rollback_step,
                "suggested_lr_multiplier": rep.suggested_lr_multiplier,
                "findings": [
                    {
                        "pathology": f.pathology.value,
                        "severity": f.severity.value,
                        "title": f.title,
                        "detail": f.detail,
                        "mitigation": f.mitigation,
                    }
                    for f in rep.findings
                ],
            }
            print(json.dumps(payload, indent=2))
            return 0

        print(f"\n🔍 Health Status: [{rep.overall_health}] (Safe to continue: {rep.is_safe_to_continue})")
        if rep.recommended_rollback_step:
            print(f"Recommended Rollback Checkpoint: Step {rep.recommended_rollback_step}")
        if rep.suggested_lr_multiplier:
            print(f"Suggested LR Adjustment: Multiply by {rep.suggested_lr_multiplier}x")
        print("\nFindings:")
        for f in rep.findings:
            print(f"  • [{f.severity.value}] {f.title}: {f.detail}")
            if f.mitigation:
                print(f"    Action: {f.mitigation}")
        print()
        return 0

    if args.command == "compare":
        print(f"\n{'Run File':<24} {'Steps':<10} {'Current Loss':<14} {'TCV Score':<12} {'Gain/Cost':<12} {'Decision'}")
        print("─" * 84)
        for f in args.files:
            try:
                traj = _load_trajectory(f)
                engine = RecommendationEngine()
                rec = engine.evaluate(traj)
                last_loss = rec.tcv.current_performance
                gain_cost = rec.tcv.expected_delta_performance / max(rec.tcv.expected_delta_compute_cost, 0.01)
                print(
                    f"{f.name[:22]:<24} {len(traj):<10} {last_loss:<14.4f} {rec.tcv.normalized_tcv:<12.2f} "
                    f"{gain_cost:<12.2f} [{rec.action.value}]"
                )
            except Exception as e:
                print(f"{f.name[:22]:<24} Error: {e}")
        print("─" * 84 + "\n")
        return 0

    # Simulate / Analyze
    if args.command == "simulate":
        traj = _create_synthetic_trajectory(args.scenario)
        metric_key = "val_loss"
        higher_is_better = False
        horizon = 500
        gpu_cost = 2.50
        num_gpus = 1
        hw_name = "NVIDIA A100 SXM4 80GB"
    else:
        path = args.file
        try:
            traj = _load_trajectory(path)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        metric_key = args.metric
        higher_is_better = args.higher_is_better
        horizon = args.horizon
        gpu_cost = args.gpu_cost
        num_gpus = args.num_gpus
        hw_name = args.hardware

    profile = ComputeProfile(
        hardware_name=hw_name,
        cost_per_gpu_hour=gpu_cost,
        num_gpus=num_gpus,
    )
    calc = TCVCalculator(compute_profile=profile)
    engine = RecommendationEngine(calculator=calc)

    rec = engine.evaluate(
        trajectory=traj,
        horizon_steps=horizon,
        metric_key=metric_key,
        higher_is_better=higher_is_better,
    )

    frontier_analyzer = FrontierAnalyzer()
    cost_per_step = calc._estimate_cost_per_step(traj)
    frontier = frontier_analyzer.analyze_frontier(
        trajectory=traj,
        cost_per_step=cost_per_step,
        metric_key=metric_key,
        higher_is_better=higher_is_better,
    )

    carbon_tracker = CarbonTracker(hardware_name=hw_name, num_devices=num_gpus)
    dur_hours = (len(traj) * 0.5) / 3600.0
    impact = carbon_tracker.compute_impact(dur_hours)

    if args.json:
        payload = {
            "action": rec.action.value,
            "headline": rec.headline,
            "confidence": round(rec.confidence, 4),
            "suggested_action": rec.suggested_action,
            "best_checkpoint_step": rec.best_checkpoint_step,
            "reasons": rec.reasons,
            "tcv": {
                "raw_tcv": round(rec.tcv.raw_tcv, 4),
                "normalized_tcv": round(rec.tcv.normalized_tcv, 4),
                "expected_delta_performance": round(rec.tcv.expected_delta_performance, 6),
                "expected_delta_compute_cost": round(rec.tcv.expected_delta_compute_cost, 4),
                "current_performance": round(rec.tcv.current_performance, 6),
                "projected_performance": round(rec.tcv.projected_performance, 6),
                "fit_r2": round(rec.tcv.fit_r2, 4),
                "model_name": rec.tcv.model_name,
            },
            "frontier": {
                "optimal_stop_step": frontier.optimal_stop_step,
                "recommended_horizon": frontier.recommended_horizon,
                "expected_gain": frontier.expected_gain,
                "estimated_cost_usd": frontier.estimated_cost_usd,
                "roci": frontier.return_on_compute_investment,
            },
            "environmental": impact.to_dict(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    # Human-readable formatted output
    action_colors = {
        Decision.CONTINUE: "\033[92m",  # Green
        Decision.CHECKPOINT_NOW: "\033[93m",  # Yellow
        Decision.ADJUST_LR: "\033[94m",  # Blue
        Decision.STOP: "\033[91m",  # Red
    }
    reset = "\033[0m"
    bold = "\033[1m"
    color = action_colors.get(rec.action, "")

    recent_losses = [getattr(p, metric_key, None) or p.train_loss for p in traj.points[-15:]]
    recent_losses = [v for v in recent_losses if v is not None]
    loss_spark = sparkline(recent_losses)

    print(f"\n{bold}======================================================================{reset}")
    print(f"{bold}🧠 THUMB-AI — TRAINING CONTINUATION REPORT{reset}")
    print(f"{bold}======================================================================{reset}")
    print(f"Evaluated Checkpoints : {len(traj)} points (Steps {traj[0].step} -> {traj[-1].step})")
    print(f"Loss Trajectory Spark : {loss_spark}")
    print(f"Target Metric         : {metric_key} (higher is better: {higher_is_better})")
    print(f"Current Performance   : {rec.tcv.current_performance:.4f}")
    print(f"Projected Performance : {rec.tcv.projected_performance:.4f} (at +{rec.tcv.horizon_steps} steps)")
    print(f"Expected Gain         : {rec.tcv.expected_delta_performance:.4f}")
    print(f"Expected Compute Cost : ${rec.tcv.expected_delta_compute_cost:.2f} USD")
    print(f"Optimal Frontier Stop : Step {frontier.optimal_stop_step} (ROCI: {frontier.return_on_compute_investment:.4f} / $)")
    print(f"Curve Fit Model       : {rec.tcv.model_name} (R² = {rec.tcv.fit_r2:.2f})")
    print(f"Normalized TCV Score  : {rec.tcv.normalized_tcv:.2f} / 1.00")
    print("----------------------------------------------------------------------")
    print(f"DECISION              : {bold}{color}[ {rec.action.value} ]{reset} (Confidence: {rec.confidence * 100:.1f}%)")
    print(f"SUMMARY               : {rec.headline}")
    print(f"RECOMMENDED ACTION    : {rec.suggested_action}")
    if rec.best_checkpoint_step:
        print(f"BEST CHECKPOINT       : Step {rec.best_checkpoint_step}")
    if rec.reasons:
        print("\nAnalysis Rationale:")
        for r in rec.reasons:
            print(f"  • {r}")
    print(f"{bold}======================================================================{reset}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
