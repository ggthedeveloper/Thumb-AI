"""Tests for counterfactual strategy simulation."""

from thumb_ai.counterfactual import CounterfactualSimulator
from thumb_ai.regime import TrainingRegime
from thumb_ai.tcv import ComputeProfile
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def test_counterfactual_recommends_stop_on_overfitting():
    traj = Trajectory()
    for s in range(100, 1500, 100):
        tr = 2.5 * (s / 100.0) ** (-0.45)
        vl = tr if s <= 700 else 1.0 + (s - 700) * 0.001
        traj.add_point(TrajectoryPoint(step=s, train_loss=tr, val_loss=vl, learning_rate=1e-4, time_seconds=s * 0.5))

    sim = CounterfactualSimulator(ComputeProfile(num_gpus=4))
    res = sim.simulate(traj, horizon_steps=500)
    assert res.current_regime == TrainingRegime.OVERFITTING
    assert res.best_strategy == "STOP_NOW"
    assert len(res.strategies) == 3
    assert any(s.recommended and s.strategy_id == "STOP_NOW" for s in res.strategies)


def test_counterfactual_recommends_cooldown_on_plateau_with_high_lr():
    traj = Trajectory()
    for s in range(100, 1500, 100):
        vl = 1.5 * (s / 100.0) ** (-0.5) if s <= 600 else 0.612
        traj.add_point(TrajectoryPoint(step=s, train_loss=vl * 0.95, val_loss=vl, learning_rate=5e-4, time_seconds=s * 0.5))

    sim = CounterfactualSimulator(ComputeProfile(num_gpus=2))
    res = sim.simulate(traj, horizon_steps=500)
    assert res.current_regime == TrainingRegime.PLATEAU
    assert res.best_strategy == "LR_COOLDOWN_NOW"
