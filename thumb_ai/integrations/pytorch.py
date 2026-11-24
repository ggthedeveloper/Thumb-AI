"""
Framework-agnostic PyTorch and custom training loop monitor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from ..diagnostics import TrajectoryDiagnostics, TrajectoryHealthReport
from ..recommendation import Decision, Recommendation, RecommendationEngine
from ..tcv import ComputeProfile, TCVCalculator
from ..trajectory import Trajectory, TrajectoryPoint


@dataclass
class StepEvaluation:
    """Outcome of step evaluation in custom training loop."""

    decision: Decision
    should_stop: bool
    recommendation: Recommendation
    health: TrajectoryHealthReport


class ThumbAITracker:
    """
    Lightweight, zero-overhead tracker for native PyTorch training loops.

    Usage:
        tracker = ThumbAITracker(horizon_steps=500, gpu_cost=2.50)
        for step, batch in enumerate(dataloader):
            loss = model(batch)
            loss.backward()
            optimizer.step()

            if step % 50 == 0:
                eval_res = tracker.step(step=step, train_loss=loss.item())
                if eval_res and eval_res.should_stop:
                    break
    """

    def __init__(
        self,
        horizon_steps: int = 500,
        gpu_cost_per_hour: float = 2.50,
        num_gpus: int = 1,
        auto_stop: bool = False,
    ):
        self.horizon_steps = horizon_steps
        self.auto_stop = auto_stop
        self.trajectory = Trajectory()
        self.profile = ComputeProfile(cost_per_gpu_hour=gpu_cost_per_hour, num_gpus=num_gpus)
        self.calculator = TCVCalculator(self.profile)
        self.engine = RecommendationEngine(calculator=self.calculator)
        self.diagnostics = TrajectoryDiagnostics()
        self._start_time = time.time()

    def log(
        self,
        step: int,
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        val_metric: Optional[float] = None,
        learning_rate: Optional[float] = None,
    ) -> Optional[StepEvaluation]:
        """Record a training step and return recommendation if enough data exists."""
        elapsed = time.time() - self._start_time
        pt = TrajectoryPoint(
            step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            val_metric=val_metric,
            learning_rate=learning_rate,
            time_seconds=elapsed,
        )
        self.trajectory.add_point(pt)

        if len(self.trajectory) < 3:
            return None

        metric_key = "val_loss" if val_loss is not None else "train_loss"
        rec = self.engine.evaluate(
            trajectory=self.trajectory,
            horizon_steps=self.horizon_steps,
            metric_key=metric_key,
        )
        health = self.diagnostics.analyze(self.trajectory)

        should_stop = self.auto_stop and (
            rec.action in (Decision.STOP, Decision.CHECKPOINT_NOW) or not health.is_safe_to_continue
        )

        return StepEvaluation(
            decision=rec.action,
            should_stop=should_stop,
            recommendation=rec,
            health=health,
        )

    def step(self, *args, **kwargs) -> Optional[StepEvaluation]:
        """Alias for log()."""
        return self.log(*args, **kwargs)
