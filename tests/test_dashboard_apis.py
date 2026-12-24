"""Tests for dashboard payload economics, budget cap, and metric fallback."""

from thumb_ai.dashboard.app import evaluate_trajectory_payload, get_synthetic_scenario


def test_payload_includes_economics_and_regime():
    traj = get_synthetic_scenario("hf_vit_cifar10")
    res = evaluate_trajectory_payload(traj, horizon_steps=500)
    assert res["status"] == "success"
    assert "economics" in res
    assert "regime" in res
    assert "counterfactuals" in res
    assert res["economics"]["marginal_cost_per_001_loss_usd"] >= 0


def test_payload_enforces_max_budget_stop():
    traj = get_synthetic_scenario("hf_vit_cifar10")
    res = evaluate_trajectory_payload(traj, horizon_steps=500, max_budget_usd=0.01)
    assert res["decision"] == "STOP"
