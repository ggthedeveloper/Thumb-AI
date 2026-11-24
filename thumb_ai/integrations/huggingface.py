"""
HuggingFace Transformers Trainer integration for real-time training continuation decisions.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..recommendation import Decision, RecommendationEngine
from ..tcv import ComputeProfile, TCVCalculator
from ..trajectory import Trajectory, TrajectoryPoint

logger = logging.getLogger("thumb_ai.huggingface")


class ThumbAICallback:
    """
    Hugging Face TrainerCallback that monitors loss trajectories, evaluates TCV,
    and optionally halts training when compute returns diminish or overfitting occurs.

    Works directly with `transformers.Trainer(..., callbacks=[ThumbAICallback()])`.
    """

    def __init__(
        self,
        horizon_steps: int = 500,
        gpu_cost_per_hour: float = 2.50,
        num_gpus: int = 1,
        auto_stop: bool = False,
        check_interval_steps: int = 100,
        save_report_path: Optional[str | Path] = None,
    ):
        self.horizon_steps = horizon_steps
        self.gpu_cost_per_hour = gpu_cost_per_hour
        self.num_gpus = num_gpus
        self.auto_stop = auto_stop
        self.check_interval_steps = check_interval_steps
        self.save_report_path = Path(save_report_path) if save_report_path else None

        self.trajectory = Trajectory()
        self.profile = ComputeProfile(
            cost_per_gpu_hour=self.gpu_cost_per_hour,
            num_gpus=self.num_gpus,
        )
        self.calculator = TCVCalculator(self.profile)
        self.engine = RecommendationEngine(calculator=self.calculator)

        self._start_time = 0.0
        self._last_step = -1

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs) -> None:
        self._start_time = time.time()
        logger.info("Thumb-AI training continuation intelligence monitor activated.")

    def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        if not logs or "loss" not in logs:
            return

        step = state.global_step
        if step == self._last_step:
            return
        self._last_step = step

        now = time.time()
        elapsed = now - self._start_time if self._start_time > 0 else 0.0

        pt = TrajectoryPoint(
            step=step,
            epoch=float(logs.get("epoch", 0.0)),
            train_loss=float(logs["loss"]),
            val_loss=float(logs["eval_loss"]) if "eval_loss" in logs else None,
            learning_rate=float(logs["learning_rate"]) if "learning_rate" in logs else None,
            time_seconds=elapsed,
        )
        self.trajectory.add_point(pt)

        # Run TCV check at designated interval
        if len(self.trajectory) >= 3 and (step % self.check_interval_steps == 0 or "eval_loss" in logs):
            self._evaluate(control)

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        if metrics and "eval_loss" in metrics and self.trajectory.points:
            # Update last checkpoint with validation metric
            last_pt = self.trajectory.points[-1]
            last_pt.val_loss = float(metrics["eval_loss"])
            if len(self.trajectory) >= 3:
                self._evaluate(control)

    def _evaluate(self, control: Any) -> None:
        metric_key = "val_loss" if any(p.val_loss is not None for p in self.trajectory.points) else "train_loss"
        rec = self.engine.evaluate(
            trajectory=self.trajectory,
            horizon_steps=self.horizon_steps,
            metric_key=metric_key,
        )

        logger.info(
            f"[Thumb-AI] Step {self.trajectory[-1].step} | Decision: {rec.action.value} | "
            f"Gain: {rec.tcv.expected_delta_performance:.4f} | "
            f"Cost: ${rec.tcv.expected_delta_compute_cost:.2f} | Confidence: {rec.confidence * 100:.1f}%"
        )

        if self.auto_stop and rec.action in (Decision.STOP, Decision.CHECKPOINT_NOW):
            logger.warning(
                f"[Thumb-AI AUTO-STOP] Halting training. Reason: {rec.headline}. "
                f"Suggested action: {rec.suggested_action}"
            )
            if hasattr(control, "should_training_stop"):
                control.should_training_stop = True

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs) -> None:
        if self.save_report_path and len(self.trajectory) > 0:
            self.save_report_path.parent.mkdir(parents=True, exist_ok=True)
            self.trajectory.to_json(self.save_report_path)
            logger.info(f"[Thumb-AI] Saved complete training trajectory to {self.save_report_path}")
