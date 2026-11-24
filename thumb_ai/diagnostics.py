"""
Diagnostic engine for deep learning training instabilities and curve pathologies.

Detects loss spikes, gradient explosion, generalization divergence, learning rate
stagnation, and produces actionable rollback and mitigation steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import numpy as np

from .trajectory import Trajectory, TrajectoryPoint


class PathologyType(str, Enum):
    HEALTHY = "HEALTHY"
    LOSS_SPIKE = "LOSS_SPIKE"
    OVERFITTING = "OVERFITTING"
    PLATEAU = "PLATEAU"
    NUMERICAL_INSTABILITY = "NUMERICAL_INSTABILITY"
    EARLY_DIVERGENCE = "EARLY_DIVERGENCE"


class Severity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class DiagnosticFinding:
    """An identified issue or pathology in the training trajectory."""

    pathology: PathologyType
    severity: Severity
    title: str
    detail: str
    step_detected: Optional[int] = None
    metric_value: Optional[float] = None
    mitigation: str = ""


@dataclass
class TrajectoryHealthReport:
    """Complete diagnostic health assessment of a training run."""

    overall_health: str  # "EXCELLENT", "HEALTHY", "WARNING", "CRITICAL"
    findings: List[DiagnosticFinding] = field(default_factory=list)
    recommended_rollback_step: Optional[int] = None
    suggested_lr_multiplier: Optional[float] = None
    is_safe_to_continue: bool = True

    def summary(self) -> str:
        if not self.findings:
            return "Training dynamics are normal and healthy."
        return f"Detected {len(self.findings)} condition(s): " + ", ".join(f.title for f in self.findings)


class TrajectoryDiagnostics:
    """
    Performs algorithmic anomaly and pathology detection across training trajectories.
    """

    def __init__(
        self,
        loss_spike_z_score: float = 3.0,
        overfitting_patience_steps: int = 400,
        plateau_relative_delta: float = 0.005,
    ):
        self.loss_spike_z_score = loss_spike_z_score
        self.overfitting_patience_steps = overfitting_patience_steps
        self.plateau_relative_delta = plateau_relative_delta

    def analyze(self, trajectory: Trajectory) -> TrajectoryHealthReport:
        findings: List[DiagnosticFinding] = []
        rollback_step: Optional[int] = None
        lr_multiplier: Optional[float] = None

        if len(trajectory) < 3:
            return TrajectoryHealthReport(
                overall_health="HEALTHY",
                findings=[
                    DiagnosticFinding(
                        pathology=PathologyType.HEALTHY,
                        severity=Severity.INFO,
                        title="Early Training Stage",
                        detail="Warmup in progress. Not enough checkpoints to detect statistical anomalies.",
                        mitigation="Continue training through initial warmup checkpoints.",
                    )
                ],
                is_safe_to_continue=True,
            )

        steps = [pt.step for pt in trajectory.points]
        train_losses = [pt.train_loss for pt in trajectory.points if pt.train_loss is not None]
        val_losses = [pt.val_loss for pt in trajectory.points if pt.val_loss is not None]

        # 1. Check for Loss Spikes
        spike_finding, spike_rollback = self._detect_loss_spikes(trajectory)
        if spike_finding:
            findings.append(spike_finding)
            rollback_step = spike_rollback
            lr_multiplier = 0.5  # Standard recommendation: half the LR after spike

        # 2. Check for Overfitting / Generalization Gap
        overfit_finding, overfit_rollback = self._detect_overfitting(trajectory)
        if overfit_finding:
            findings.append(overfit_finding)
            if rollback_step is None:
                rollback_step = overfit_rollback

        # 3. Check for Plateau / LR Stagnation
        plateau_finding = self._detect_plateau(trajectory)
        if plateau_finding:
            findings.append(plateau_finding)
            if lr_multiplier is None:
                lr_multiplier = 0.2  # Step down LR to break plateau

        # Determine overall health and continuation safety
        has_critical = any(f.severity == Severity.CRITICAL for f in findings)
        has_warning = any(f.severity == Severity.WARNING for f in findings)

        if has_critical:
            overall = "CRITICAL"
            safe = False
        elif has_warning:
            overall = "WARNING"
            safe = True
        else:
            overall = "HEALTHY"
            safe = True

        return TrajectoryHealthReport(
            overall_health=overall,
            findings=findings,
            recommended_rollback_step=rollback_step,
            suggested_lr_multiplier=lr_multiplier,
            is_safe_to_continue=safe,
        )

    def _detect_loss_spikes(
        self, trajectory: Trajectory
    ) -> tuple[Optional[DiagnosticFinding], Optional[int]]:
        """Detects sudden uncharacteristic surges in loss."""
        pts = trajectory.points
        losses = []
        steps = []
        for p in pts:
            v = p.val_loss if p.val_loss is not None else p.train_loss
            if v is not None and not math.isnan(v):
                losses.append(v)
                steps.append(p.step)

        if len(losses) < 5:
            return None, None

        arr = np.array(losses, dtype=float)
        # Compute rolling baseline and local deltas
        for i in range(3, len(arr)):
            baseline = np.median(arr[:i])
            iqr = np.percentile(arr[:i], 75) - np.percentile(arr[:i], 25)
            spread = max(iqr, float(np.std(arr[:i])), 0.01)

            delta = arr[i] - baseline
            # Spike condition: jump > z_score standard deviations and relative increase > 25%
            if delta / spread > self.loss_spike_z_score and arr[i] > baseline * 1.25:
                # Safe rollback step is the checkpoint immediately preceding the spike
                safe_step = steps[max(0, i - 1)]
                return (
                    DiagnosticFinding(
                        pathology=PathologyType.LOSS_SPIKE,
                        severity=Severity.CRITICAL if arr[i] > baseline * 2.0 else Severity.WARNING,
                        title=f"Loss Spike Detected at Step {steps[i]}",
                        detail=f"Loss surged from baseline {baseline:.4f} to {arr[i]:.4f} (+{((arr[i]/baseline)-1)*100:.1f}%).",
                        step_detected=steps[i],
                        metric_value=float(arr[i]),
                        mitigation=f"Roll back to checkpoint at step {safe_step}, reduce learning rate by 2x, or inspect training data shard around step {steps[i]}.",
                    ),
                    safe_step,
                )

        return None, None

    def _detect_overfitting(
        self, trajectory: Trajectory
    ) -> tuple[Optional[DiagnosticFinding], Optional[int]]:
        """Detects sustained divergence between training and validation loss."""
        val_points = [(p.step, p.val_loss, p.train_loss) for p in trajectory.points if p.val_loss is not None]
        if len(val_points) < 4:
            return None, None

        # Find minimum validation loss checkpoint
        min_val_idx = 0
        min_val = val_points[0][1]
        for idx, (_, v, _) in enumerate(val_points):
            if v < min_val:
                min_val = v
                min_val_idx = idx

        # Check if validation loss has been rising since min_val for multiple steps
        steps_since_best = val_points[-1][0] - val_points[min_val_idx][0]
        points_since_best = len(val_points) - 1 - min_val_idx

        curr_val = val_points[-1][1]
        if points_since_best >= 3 and steps_since_best >= self.overfitting_patience_steps:
            rel_increase = (curr_val - min_val) / max(min_val, 1e-6)
            if rel_increase >= 0.05:  # Validation loss worsened by >= 5%
                best_step = val_points[min_val_idx][0]
                return (
                    DiagnosticFinding(
                        pathology=PathologyType.OVERFITTING,
                        severity=Severity.CRITICAL if rel_increase > 0.15 else Severity.WARNING,
                        title=f"Generalization Divergence / Overfitting",
                        detail=f"Validation loss bottomed at {min_val:.4f} (Step {best_step}) and has deteriorated to {curr_val:.4f} over {steps_since_best} steps.",
                        step_detected=val_points[-1][0],
                        metric_value=float(curr_val),
                        mitigation=f"Halt training and checkpoint at best step {best_step}. Increase weight decay, dropout, or add data augmentation.",
                    ),
                    best_step,
                )

        return None, None

    def _detect_plateau(self, trajectory: Trajectory) -> Optional[DiagnosticFinding]:
        """Detects training stagnation where loss improvement has stalled."""
        pts = trajectory.points
        if len(pts) < 6:
            return None

        # Look at last 5 checkpoints
        recent = [p.val_loss if p.val_loss is not None else p.train_loss for p in pts[-5:]]
        if any(v is None for v in recent):
            return None

        recent_vals = np.array(recent, dtype=float)
        span_delta = abs(recent_vals[-1] - recent_vals[0])
        mean_val = float(np.mean(recent_vals))
        rel_delta = span_delta / max(mean_val, 1e-6)

        if rel_delta < self.plateau_relative_delta:
            return DiagnosticFinding(
                pathology=PathologyType.PLATEAU,
                severity=Severity.INFO,
                title="Learning Rate Plateau",
                detail=f"Loss is stagnating: relative variation is only {rel_delta * 100:.2f}% across the last 5 checkpoints.",
                step_detected=pts[-1].step,
                metric_value=float(recent_vals[-1]),
                mitigation="Trigger learning rate decay schedule, switch to cosine annealing, or introduce curriculum learning.",
            )

        return None
