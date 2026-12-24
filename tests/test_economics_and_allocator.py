"""Tests for compute economics and multi-run fleet capital allocator."""

from thumb_ai.allocator import FleetAllocator
from thumb_ai.economics import ComputeEconomicsAnalyzer
from thumb_ai.tcv import ComputeProfile
from thumb_ai.trajectory import Trajectory, TrajectoryPoint


def _make_scaling_traj() -> Trajectory:
    t = Trajectory()
    for s in range(100, 1500, 100):
        vl = 3.0 * (s / 100.0) ** (-0.45)
        t.add_point(TrajectoryPoint(step=s, train_loss=vl * 0.95, val_loss=vl, time_seconds=s * 0.5))
    return t


def _make_overfit_traj() -> Trajectory:
    t = Trajectory()
    for s in range(100, 1500, 100):
        tr = 2.5 * (s / 100.0) ** (-0.45)
        vl = tr if s <= 700 else 1.0 + (s - 700) * 0.001
        t.add_point(TrajectoryPoint(step=s, train_loss=tr, val_loss=vl, time_seconds=s * 0.5))
    return t


def test_compute_economics_escalation():
    traj = _make_scaling_traj()
    rep = ComputeEconomicsAnalyzer(ComputeProfile(num_gpus=4)).analyze(traj)
    assert rep.marginal_cost_per_001_loss_usd > 0
    assert rep.cost_escalation_factor >= 1.0
    assert isinstance(rep.opportunity_equivalent, str)


def test_fleet_allocator_reallocates_from_overfitting():
    runs = {
        "scaling_run": _make_scaling_traj(),
        "overfit_run": _make_overfit_traj(),
    }
    report = FleetAllocator().allocate(runs, total_budget_usd=100.0)
    assert report.runs_stopped == 1
    assert report.freed_budget_usd == 50.0
    by_name = {a.run_name: a for a in report.allocations}
    assert by_name["overfit_run"].allocation_action == "REALLOCATE"
    assert by_name["overfit_run"].assigned_budget_usd == 0.0
    assert by_name["scaling_run"].assigned_budget_usd == 100.0
    assert by_name["scaling_run"].allocation_action == "BOOST"
