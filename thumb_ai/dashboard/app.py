"""
Interactive web dashboard and live studio for Thumb-AI training continuation intelligence.
Zero-external-dependency HTTP server with interactive visual charts, reactive sliders,
hardware selection, carbon tracking, and scenario simulators.
"""

from __future__ import annotations

import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from ..alerts import WebhookAlerter
from ..allocator import FleetAllocator
from ..benchmark import run_benchmark
from ..copilot import GeminiCopilot
from ..counterfactual import CounterfactualSimulator
from ..diagnostics import TrajectoryDiagnostics
from ..economics import ComputeEconomicsAnalyzer
from ..frontier import FrontierAnalyzer
from ..hardware import HARDWARE_PRESETS, REGIONAL_CARBON_INTENSITY, CarbonTracker
from ..integrations.parsers import load_auto
from ..recommendation import RecommendationEngine
from ..regime import RegimeDetector
from ..tcv import ComputeProfile, TCVCalculator
from ..trajectory import Trajectory, TrajectoryPoint


def get_synthetic_scenario(name: str) -> Trajectory:
    examples_dir = Path(__file__).resolve().parents[2] / "examples"
    dataset_map = {
        "hf_vit_cifar10": examples_dir / "hf_vit_cifar10.json",
        "hf_distilbert_ner": examples_dir / "hf_distilbert_conll03.json",
        "breast_cancer": examples_dir / "real_mlp_breast_cancer.csv",
        "digits_overfit": examples_dir / "real_mlp_digits_overfit.csv",
        # Backward-compatible aliases
        "mlp_digits": examples_dir / "real_mlp_digits.csv",
        "digits_unstable": examples_dir / "real_mlp_digits_unstable.csv",
        "llama": examples_dir / "hf_vit_cifar10.json",
        "overfitting": examples_dir / "real_mlp_digits_overfit.csv",
        "loss_spike": examples_dir / "real_mlp_digits_unstable.csv",
        "plateau": examples_dir / "hf_distilbert_conll03.json",
    }
    target = dataset_map.get(name) or (examples_dir / "real_mlp_breast_cancer.csv")
    return load_auto(target)


def evaluate_trajectory_payload(
    trajectory: Trajectory,
    horizon_steps: int = 500,
    gpu_cost_per_hour: float = 2.50,
    num_gpus: int = 1,
    hardware_name: str = "NVIDIA A100 SXM4 80GB",
    region: str = "global-average",
    max_budget_usd: Optional[float] = None,
    metric_key: str = "val_loss",
) -> dict:
    # Auto-fallback to train_loss if trajectory has fewer than 3 val_loss points (common in real HF logs)
    if metric_key == "val_loss":
        val_count = sum(1 for p in trajectory.points if p.val_loss is not None)
        if val_count < 3:
            metric_key = "train_loss"

    profile = ComputeProfile(
        hardware_name=hardware_name,
        cost_per_gpu_hour=gpu_cost_per_hour,
        num_gpus=num_gpus,
        max_budget_usd=max_budget_usd,
    )
    calc = TCVCalculator(profile)
    engine = RecommendationEngine(calculator=calc)
    rec = engine.evaluate(trajectory, horizon_steps=horizon_steps, metric_key=metric_key)

    cost_per_step = calc._estimate_cost_per_step(trajectory)
    frontier_analyzer = FrontierAnalyzer()
    frontier = frontier_analyzer.analyze_frontier(
        trajectory=trajectory,
        cost_per_step=cost_per_step,
        metric_key=metric_key,
        max_horizon=horizon_steps * 2,
    )

    diagnostics = TrajectoryDiagnostics()
    health = diagnostics.analyze(trajectory)

    regime_report = RegimeDetector().detect(trajectory, metric_key=metric_key)
    counterfactual = CounterfactualSimulator(profile, region=region).simulate(
        trajectory=trajectory,
        horizon_steps=horizon_steps,
        metric_key=metric_key,
    )
    economics = ComputeEconomicsAnalyzer(profile).analyze(trajectory, metric_key=metric_key)

    tracker = CarbonTracker(
        hardware_name=hardware_name,
        num_devices=num_gpus,
        region=region,
    )

    # Estimate training duration
    dur_hours = (len(trajectory) * 0.5) / 3600.0
    if len(trajectory) >= 2 and trajectory[0].time_seconds is not None and trajectory[-1].time_seconds is not None:
        dur_hours = (trajectory[-1].time_seconds - trajectory[0].time_seconds) / 3600.0

    dur_hours = max(dur_hours, 0.01)
    impact_now = tracker.compute_impact(duration_hours=dur_hours)
    projected_additional_hours = (horizon_steps * (dur_hours / max(len(trajectory), 1)))
    impact_projected = tracker.compute_impact(duration_hours=projected_additional_hours)

    historical_steps = [p.step for p in trajectory.points]
    train_losses = [p.train_loss for p in trajectory.points]
    val_losses = [p.val_loss for p in trajectory.points]

    return {
        "status": "success",
        "decision": rec.action.value,
        "headline": rec.headline,
        "confidence": round(rec.confidence * 100, 1),
        "suggested_action": rec.suggested_action,
        "best_checkpoint_step": rec.best_checkpoint_step,
        "reasons": rec.reasons,
        "tcv": {
            "expected_gain": round(rec.tcv.expected_delta_performance, 5),
            "expected_cost_usd": round(rec.tcv.expected_delta_compute_cost, 2),
            "raw_tcv": round(rec.tcv.raw_tcv, 4),
            "normalized_tcv": round(rec.tcv.normalized_tcv, 4),
            "model_name": rec.tcv.model_name,
            "fit_r2": round(rec.tcv.fit_r2, 4),
            "current_loss": round(rec.tcv.current_performance, 5),
            "projected_loss": round(rec.tcv.projected_performance, 5),
        },
        "frontier": {
            "optimal_stop_step": frontier.optimal_stop_step,
            "recommended_horizon": frontier.recommended_horizon,
            "expected_gain": frontier.expected_gain,
            "estimated_cost_usd": frontier.estimated_cost_usd,
            "roci": frontier.return_on_compute_investment,
            "curve": [
                {
                    "step": p.step,
                    "projected": p.projected_metric,
                    "cost": p.cumulative_cost_usd,
                    "is_optimal": p.is_optimal_stop,
                }
                for p in frontier.frontier_curve
            ],
            "confidence_interval": {
                "steps": frontier.confidence_interval.steps if frontier.confidence_interval else [],
                "median": frontier.confidence_interval.median if frontier.confidence_interval else [],
                "lower_95": frontier.confidence_interval.lower_95 if frontier.confidence_interval else [],
                "upper_95": frontier.confidence_interval.upper_95 if frontier.confidence_interval else [],
                "prob_improvement": round(frontier.confidence_interval.probability_of_improvement * 100, 1)
                if frontier.confidence_interval
                else 50.0,
            },
        },
        "health": {
            "overall_health": health.overall_health,
            "is_safe_to_continue": health.is_safe_to_continue,
            "recommended_rollback_step": health.recommended_rollback_step,
            "suggested_lr_multiplier": health.suggested_lr_multiplier,
            "findings": [
                {
                    "pathology": f.pathology.value,
                    "severity": f.severity.value,
                    "title": f.title,
                    "detail": f.detail,
                    "mitigation": f.mitigation,
                    "step": f.step_detected,
                }
                for f in health.findings
            ],
        },
        "environmental": {
            "historical": impact_now.to_dict(),
            "projected_additional": impact_projected.to_dict(),
        },
        "trajectory_data": {
            "steps": historical_steps,
            "train_loss": train_losses,
            "val_loss": val_losses,
        },
        "regime": {
            "current": regime_report.current_regime.value,
            "confidence": round(regime_report.regime_confidence * 100, 1),
            "scaling_start_step": regime_report.scaling_start_step,
            "change_points": regime_report.change_points,
            "lr_decay_detected": regime_report.lr_decay_detected,
            "summary": regime_report.summary,
        },
        "counterfactuals": {
            "best_strategy": counterfactual.best_strategy,
            "strategies": [
                {
                    "id": s.strategy_id,
                    "label": s.label,
                    "horizon_steps": s.horizon_steps,
                    "projected_metric": s.projected_metric,
                    "expected_gain": s.expected_gain,
                    "marginal_cost_usd": s.marginal_cost_usd,
                    "marginal_co2_grams": s.marginal_co2_grams,
                    "efficiency_score": s.efficiency_score,
                    "recommended": s.recommended,
                    "rationale": s.rationale,
                }
                for s in counterfactual.strategies
            ],
        },
        "economics": {
            "marginal_cost_per_001_loss_usd": economics.marginal_cost_per_001_loss_usd,
            "early_cost_per_001_loss_usd": economics.early_cost_per_001_loss_usd,
            "cost_escalation_factor": economics.cost_escalation_factor,
            "break_even_step": economics.break_even_step,
            "opportunity_equivalent": economics.opportunity_equivalent,
        },
    }


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """Handles static files and API requests for the interactive studio."""

    server_dir = Path(__file__).parent / "static"

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._serve_file(self.server_dir / "index.html", "text/html")
        elif path == "/api/hardware":
            data = {
                "hardware": [
                    {
                        "name": k,
                        "tdp": v.tdp_watts,
                        "cost": v.typical_cost_per_hour,
                        "tflops": v.tflops_fp16,
                        "memory": v.memory_gb,
                    }
                    for k, v in HARDWARE_PRESETS.items()
                ],
                "regions": list(REGIONAL_CARBON_INTENSITY.keys()),
            }
            self._send_json(data)
        elif path == "/api/compare":
            query = parse_qs(parsed.query)
            horizon = int(query.get("horizon", [500])[0])
            gpu_cost = float(query.get("gpu_cost", [2.50])[0])
            num_gpus = int(query.get("num_gpus", [1])[0])
            hw = query.get("hardware", ["NVIDIA A100 SXM4 80GB"])[0]
            region = query.get("region", ["global-average"])[0]
            runs = {
                "HF ViT CIFAR10": get_synthetic_scenario("hf_vit_cifar10"),
                "HF DistilBERT NER": get_synthetic_scenario("hf_distilbert_ner"),
                "UCI Breast Cancer": get_synthetic_scenario("breast_cancer"),
                "UCI Digits Overfit": get_synthetic_scenario("digits_overfit"),
            }
            compared = []
            for label, traj in runs.items():
                payload = evaluate_trajectory_payload(
                    traj,
                    horizon_steps=horizon,
                    gpu_cost_per_hour=gpu_cost,
                    num_gpus=num_gpus,
                    hardware_name=hw,
                    region=region,
                )
                compared.append(
                    {
                        "name": label,
                        "decision": payload["decision"],
                        "regime": payload["regime"]["current"],
                        "normalized_tcv": payload["tcv"]["normalized_tcv"],
                        "current_loss": payload["tcv"]["current_loss"],
                        "expected_gain": payload["tcv"]["expected_gain"],
                        "expected_cost_usd": payload["tcv"]["expected_cost_usd"],
                        "optimal_stop_step": payload["frontier"]["optimal_stop_step"],
                        "cost_per_001": payload["economics"]["marginal_cost_per_001_loss_usd"],
                        "steps": payload["trajectory_data"]["steps"],
                        "losses": [
                            v if v is not None else payload["trajectory_data"]["train_loss"][i]
                            for i, v in enumerate(payload["trajectory_data"]["val_loss"])
                        ],
                    }
                )
            self._send_json({"status": "success", "runs": compared})
        elif path == "/api/fleet":
            query = parse_qs(parsed.query)
            budget = float(query.get("budget", [100.0])[0])
            horizon = int(query.get("horizon", [500])[0])
            runs = {
                "HF ViT-Base (CIFAR-10)": get_synthetic_scenario("hf_vit_cifar10"),
                "HF DistilBERT (CoNLL-03)": get_synthetic_scenario("hf_distilbert_ner"),
                "UCI-Breast-Cancer (MLP)": get_synthetic_scenario("breast_cancer"),
                "UCI-Digits (Overfit)": get_synthetic_scenario("digits_overfit"),
            }
            report = FleetAllocator(horizon_steps=horizon).allocate(runs, total_budget_usd=budget)
            self._send_json(
                {
                    "total_budget_usd": report.total_budget_usd,
                    "freed_budget_usd": report.freed_budget_usd,
                    "runs_stopped": report.runs_stopped,
                    "runs_boosted": report.runs_boosted,
                    "expected_portfolio_gain": report.expected_portfolio_gain,
                    "allocations": [
                        {
                            "run_name": a.run_name,
                            "current_step": a.current_step,
                            "current_loss": a.current_loss,
                            "regime": a.regime,
                            "decision": a.decision,
                            "normalized_tcv": a.normalized_tcv,
                            "gain_per_dollar": a.gain_per_dollar,
                            "allocation_action": a.allocation_action,
                            "assigned_budget_usd": a.assigned_budget_usd,
                            "budget_share_pct": a.budget_share_pct,
                            "rationale": a.rationale,
                        }
                        for a in report.allocations
                    ],
                }
            )
        elif path == "/api/benchmark":
            summary = run_benchmark()
            self._send_json(
                {
                    "avg_compute_saved_pct": summary.avg_compute_saved_pct,
                    "total_cost_saved_usd": summary.total_cost_saved_usd,
                    "total_co2_saved_grams": summary.total_co2_saved_grams,
                    "avg_tcv_regret": summary.avg_tcv_regret,
                    "avg_patience_regret": summary.avg_patience_regret,
                    "scenarios": [
                        {
                            "name": s.scenario_name,
                            "total_steps": s.total_steps,
                            "tcv_stop_step": s.tcv_stop_step,
                            "patience_stop_step": s.patience_stop_step,
                            "compute_saved_pct": s.compute_saved_pct,
                            "cost_saved_usd": s.cost_saved_usd,
                            "tcv_regret": s.tcv_regret,
                            "patience_regret": s.patience_regret,
                        }
                        for s in summary.scenarios
                    ],
                }
            )
        elif path.startswith("/api/scenario/"):
            scenario_name = path.replace("/api/scenario/", "")
            query = parse_qs(parsed.query)
            horizon = int(query.get("horizon", [500])[0])
            gpu_cost = float(query.get("gpu_cost", [2.50])[0])
            num_gpus = int(query.get("num_gpus", [1])[0])
            hw = query.get("hardware", ["NVIDIA A100 SXM4 80GB"])[0]
            region = query.get("region", ["global-average"])[0]
            max_budget_raw = query.get("max_budget", [""])[0]
            max_budget = float(max_budget_raw) if max_budget_raw else None
            metric_key = query.get("metric", ["val_loss"])[0]

            traj = get_synthetic_scenario(scenario_name)
            res = evaluate_trajectory_payload(
                traj,
                horizon_steps=horizon,
                gpu_cost_per_hour=gpu_cost,
                num_gpus=num_gpus,
                hardware_name=hw,
                region=region,
                max_budget_usd=max_budget,
                metric_key=metric_key,
            )
            self._send_json(res)
        else:
            file_path = self.server_dir / path.lstrip("/")
            if file_path.is_file():
                mime, _ = mimetypes.guess_type(str(file_path))
                self._serve_file(file_path, mime or "application/octet-stream")
            else:
                self.send_error(404, "File not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/analyze":
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                body = json.loads(raw_body)
                records = body.get("records", [])
                traj = Trajectory.from_records(records)
                horizon = int(body.get("horizon", 500))
                gpu_cost = float(body.get("gpu_cost", 2.50))
                num_gpus = int(body.get("num_gpus", 1))
                hw = body.get("hardware", "NVIDIA A100 SXM4 80GB")
                region = body.get("region", "global-average")
                max_budget = float(body["max_budget"]) if body.get("max_budget") else None
                metric_key = body.get("metric", "val_loss")

                res = evaluate_trajectory_payload(
                    traj,
                    horizon_steps=horizon,
                    gpu_cost_per_hour=gpu_cost,
                    num_gpus=num_gpus,
                    hardware_name=hw,
                    region=region,
                    max_budget_usd=max_budget,
                    metric_key=metric_key,
                )
                self._send_json(res)
            except Exception as e:
                self._send_json({"status": "error", "message": str(e)}, status=400)
        elif parsed.path == "/api/copilot":
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                body = json.loads(raw_body)
                telemetry = body.get("telemetry", {})
                question = body.get("question", "Diagnose this training run and give concrete next steps.")
                role = body.get("role", "engineer")
                res = GeminiCopilot().analyze(telemetry=telemetry, question=question, role=role)
                self._send_json(
                    {
                        "status": "success",
                        "available": res.available,
                        "model": res.model,
                        "answer": res.answer,
                        "error": res.error,
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "message": str(e)}, status=400)
        elif parsed.path == "/api/alert-test":
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                body = json.loads(raw_body)
                webhook_url = (body.get("webhook_url") or "").strip()
                scenario_name = body.get("scenario", "hf_vit_cifar10")
                traj = get_synthetic_scenario(scenario_name)
                eff_metric = "train_loss" if sum(1 for p in traj.points if p.val_loss is not None) < 3 else "val_loss"
                rec = RecommendationEngine().evaluate(traj, metric_key=eff_metric)
                reg = RegimeDetector().detect(traj, metric_key=eff_metric)
                alerter = WebhookAlerter(webhook_url=webhook_url or None, run_name=scenario_name)
                payload = alerter.build_payload(traj[-1].step, rec, reg)
                delivered = alerter.send(payload) if webhook_url else False
                self._send_json(
                    {
                        "status": "success",
                        "delivered": delivered,
                        "slack_message": alerter.format_slack_message(payload),
                    }
                )
            except Exception as e:
                self._send_json({"status": "error", "message": str(e)}, status=400)
        else:
            self.send_error(404, "Endpoint not found")

    def _serve_file(self, path: Path, content_type: str):
        try:
            with open(path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500, f"Error reading file: {e}")

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Silence standard HTTP access logging to keep terminal tidy
        pass


def run_dashboard(host: str = "127.0.0.1", port: int = 8501) -> None:
    server = ThreadingHTTPServer((host, port), DashboardRequestHandler)
    print(f"\n🧠 Thumb-AI Interactive Studio running at http://{host}:{port}/")
    print("Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Thumb-AI Dashboard.")
        server.shutdown()
