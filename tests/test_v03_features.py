"""Tests for reproducible benchmark suite, alerts, and universal log parsers."""

import json
from pathlib import Path

from thumb_ai.alerts import WebhookAlerter
from thumb_ai.benchmark import run_benchmark
from thumb_ai.integrations.parsers import load_auto, load_jsonl
from thumb_ai.recommendation import RecommendationEngine
from thumb_ai.regime import RegimeDetector
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def test_benchmark_runs_and_saves_compute():
    summary = run_benchmark(num_gpus=4)
    assert len(summary.scenarios) == 4
    assert summary.avg_compute_saved_pct > 0.0
    assert summary.total_cost_saved_usd >= 0.0
    assert summary.total_co2_saved_grams > 0.0


def test_load_jsonl_and_load_auto(tmp_path: Path):
    log_file = tmp_path / "train.jsonl"
    lines = [
        json.dumps({"step": 100, "loss": 2.1, "eval_loss": 2.2, "lr": 3e-4}),
        json.dumps({"step": 200, "loss": 1.7, "eval_loss": 1.8, "lr": 3e-4}),
        json.dumps({"step": 300, "loss": 1.4, "eval_loss": 1.5, "lr": 2e-4}),
    ]
    log_file.write_text("\n".join(lines), encoding="utf-8")

    traj_jsonl = load_jsonl(log_file)
    assert len(traj_jsonl) == 3
    assert traj_jsonl[-1].val_loss == 1.5

    traj_auto = load_auto(log_file)
    assert len(traj_auto) == 3


def test_webhook_alerter_receipt(tmp_path: Path):
    traj = Trajectory()
    for s in range(100, 1000, 100):
        traj.add_point(TrajectoryPoint(step=s, train_loss=2.0 * (s / 100.0) ** -0.4, val_loss=2.1 * (s / 100.0) ** -0.4))

    rec = RecommendationEngine().evaluate(traj)
    reg = RegimeDetector().detect(traj)
    alerter = WebhookAlerter(run_name="unit-test-run")
    payload = alerter.build_payload(traj[-1].step, rec, reg)
    slack_msg = alerter.format_slack_message(payload)
    assert "unit-test-run" in slack_msg["text"]

    receipt_path = tmp_path / "receipt.json"
    alerter.write_receipt(payload, receipt_path)
    assert receipt_path.is_file()
    loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert loaded["run_name"] == "unit-test-run"
    assert loaded["step"] == 900
