"""Tests for online regime classification and change-point detection."""

from thumb_ai.regime import RegimeDetector, TrainingRegime
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def test_regime_detects_scaling():
    traj = Trajectory()
    for s in range(100, 1500, 100):
        val = 3.0 * (s / 100.0) ** (-0.45)
        traj.add_point(TrajectoryPoint(step=s, train_loss=val * 0.95, val_loss=val, learning_rate=3e-4))
    rep = RegimeDetector().detect(traj)
    assert rep.current_regime == TrainingRegime.SCALING
    assert rep.scaling_start_step >= 100


def test_regime_detects_overfitting():
    traj = Trajectory()
    for s in range(100, 1500, 100):
        tr = 2.5 * (s / 100.0) ** (-0.45)
        vl = tr if s <= 700 else 1.0 + (s - 700) * 0.001
        traj.add_point(TrajectoryPoint(step=s, train_loss=tr, val_loss=vl, learning_rate=1e-4))
    rep = RegimeDetector().detect(traj)
    assert rep.current_regime == TrainingRegime.OVERFITTING


def test_regime_detects_plateau():
    traj = Trajectory()
    for s in range(100, 1500, 100):
        vl = 1.5 * (s / 100.0) ** (-0.5) if s <= 600 else 0.612
        traj.add_point(TrajectoryPoint(step=s, train_loss=vl * 0.95, val_loss=vl, learning_rate=5e-4))
    rep = RegimeDetector().detect(traj)
    assert rep.current_regime == TrainingRegime.PLATEAU


def test_regime_detects_cooldown():
    traj = Trajectory()
    for idx, s in enumerate(range(100, 1300, 100)):
        lr = 3e-4 if idx < 7 else 3e-4 * (0.5 ** (idx - 6))
        vl = 2.0 * (s / 100.0) ** (-0.4)
        traj.add_point(TrajectoryPoint(step=s, train_loss=vl * 0.95, val_loss=vl, learning_rate=lr))
    rep = RegimeDetector().detect(traj)
    assert rep.lr_decay_detected is True
    assert rep.current_regime == TrainingRegime.COOLDOWN
