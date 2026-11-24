import pytest
from thumb_ai.diagnostics import (
    PathologyType,
    Severity,
    TrajectoryDiagnostics,
)
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def test_detect_loss_spike():
    traj = Trajectory()
    # Baseline steady descent, then sudden spike at step 700
    for s, l in [
        (100, 2.5),
        (200, 2.1),
        (300, 1.8),
        (400, 1.6),
        (500, 1.4),
        (600, 1.3),
        (700, 4.2),  # Spike!
    ]:
        traj.add_point(TrajectoryPoint(step=s, val_loss=l))

    diag = TrajectoryDiagnostics(loss_spike_z_score=2.5)
    report = diag.analyze(traj)

    assert not report.is_safe_to_continue or report.overall_health in ["WARNING", "CRITICAL"]
    spike_findings = [f for f in report.findings if f.pathology == PathologyType.LOSS_SPIKE]
    assert len(spike_findings) == 1
    assert spike_findings[0].step_detected == 700
    assert report.recommended_rollback_step == 600
    assert report.suggested_lr_multiplier == 0.5


def test_detect_overfitting_divergence():
    traj = Trajectory()
    # Minimum validation loss at step 400 (1.0), then worsening to 1.35 while training loss drops
    points = [
        (100, 2.0, 2.1),
        (200, 1.6, 1.7),
        (300, 1.3, 1.4),
        (400, 1.0, 1.1),  # Best val_loss
        (600, 0.8, 1.18),
        (800, 0.6, 1.25),
        (1000, 0.4, 1.35),
    ]
    for s, tr, vl in points:
        traj.add_point(TrajectoryPoint(step=s, train_loss=tr, val_loss=vl))

    diag = TrajectoryDiagnostics(overfitting_patience_steps=300)
    report = diag.analyze(traj)

    overfit_findings = [f for f in report.findings if f.pathology == PathologyType.OVERFITTING]
    assert len(overfit_findings) == 1
    assert report.recommended_rollback_step == 400


def test_healthy_trajectory():
    traj = Trajectory()
    for s in range(100, 1000, 100):
        traj.add_point(TrajectoryPoint(step=s, val_loss=2.5 * (s / 100.0) ** -0.3))

    diag = TrajectoryDiagnostics()
    report = diag.analyze(traj)
    assert report.is_safe_to_continue is True
    assert report.overall_health == "HEALTHY"
