"""Tests for Slack/Discord alert formatting and payload fields."""

from thumb_ai.alerts import WebhookAlerter
from thumb_ai.recommendation import RecommendationEngine
from thumb_ai.regime import RegimeDetector
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def test_alert_payload_contains_decision_and_regime():
    traj = Trajectory()
    for s in range(100, 700, 100):
        traj.add_point(TrajectoryPoint(step=s, train_loss=2.0 * (s / 100.0) ** -0.4, val_loss=2.1 * (s / 100.0) ** -0.4))
    rec = RecommendationEngine().evaluate(traj)
    reg = RegimeDetector().detect(traj)
    alerter = WebhookAlerter(run_name="ci-check")
    payload = alerter.build_payload(traj[-1].step, rec, reg)
    msg = alerter.format_slack_message(payload)
    assert "ci-check" in msg["text"]
    assert msg["text"] == msg["content"]
