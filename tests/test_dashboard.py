import json
from thumb_ai.dashboard.app import evaluate_trajectory_payload, get_synthetic_scenario
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def test_dashboard_evaluate_payload():
    traj = get_synthetic_scenario("llama")
    payload = evaluate_trajectory_payload(
        trajectory=traj,
        horizon_steps=500,
        gpu_cost_per_hour=2.50,
        num_gpus=1,
    )

    assert payload["status"] == "success"
    assert "decision" in payload
    assert payload["confidence"] > 0
    assert payload["frontier"]["optimal_stop_step"] >= traj[-1].step
    assert "environmental" in payload
    assert "confidence_interval" in payload["frontier"]
    assert len(payload["trajectory_data"]["steps"]) == len(traj)
