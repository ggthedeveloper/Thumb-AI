import pytest
from thumb_ai.frontier import FrontierAnalyzer
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def test_confidence_intervals_and_optimal_stop():
    traj = Trajectory()
    # Power law trajectory: loss drops from 2.0 to 0.70
    for s in range(100, 1100, 100):
        loss = 2.0 * ((s / 100.0) ** -0.4)
        traj.add_point(TrajectoryPoint(step=s, val_loss=loss, time_seconds=s * 0.2))

    analyzer = FrontierAnalyzer(marginal_gain_threshold=0.001)
    cost_per_step = 0.0005  # $0.50 per 1000 steps

    frontier = analyzer.analyze_frontier(
        trajectory=traj,
        cost_per_step=cost_per_step,
        max_horizon=3000,
        num_eval_points=10,
    )

    assert frontier.current_step == 1000
    assert frontier.optimal_stop_step >= 1000
    assert frontier.recommended_horizon >= 0
    assert frontier.expected_gain >= 0.0
    assert frontier.confidence_interval is not None
    assert len(frontier.confidence_interval.median) == len(frontier.confidence_interval.steps)
    # Check interval ordering
    for low, med, up in zip(
        frontier.confidence_interval.lower_95,
        frontier.confidence_interval.median,
        frontier.confidence_interval.upper_95,
    ):
        assert low <= med <= up or pytest.approx(low, abs=1e-4) == med
