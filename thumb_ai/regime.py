"""
Online training regime classification and change-point detection.

Segments a training trajectory into distinct dynamical phases:
- WARMUP: Initial transient where loss/LR are stabilizing
- SCALING: Steady power-law improvement
- COOLDOWN: Rapid loss drop coinciding with learning-rate decay
- PLATEAU: Diminishing returns / flat marginal improvement
- OVERFITTING: Generalization divergence (train down, val up)
- UNSTABLE: High variance / loss spikes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import numpy as np

from .trajectory import Trajectory


class TrainingRegime(str, Enum):
    WARMUP = "WARMUP"
    SCALING = "SCALING"
    COOLDOWN = "COOLDOWN"
    PLATEAU = "PLATEAU"
    OVERFITTING = "OVERFITTING"
    UNSTABLE = "UNSTABLE"


@dataclass
class RegimeReport:
    """Detected current training regime and structural change points."""

    current_regime: TrainingRegime
    regime_confidence: float
    scaling_start_step: int
    change_points: List[int] = field(default_factory=list)
    smoothed_slope: float = 0.0
    volatility: float = 0.0
    lr_decay_detected: bool = False
    summary: str = ""


class RegimeDetector:
    """
    Page-Hinkley / CUSUM-inspired online regime and change-point detector
    for noisy deep-learning loss trajectories.
    """

    def __init__(
        self,
        warmup_fraction: float = 0.10,
        cusum_threshold: float = 2.5,
        ema_alpha: float = 0.35,
    ):
        self.warmup_fraction = warmup_fraction
        self.cusum_threshold = cusum_threshold
        self.ema_alpha = ema_alpha

    def _ema(self, values: np.ndarray) -> np.ndarray:
        out = np.empty_like(values, dtype=float)
        out[0] = values[0]
        for i in range(1, len(values)):
            out[i] = self.ema_alpha * values[i] + (1.0 - self.ema_alpha) * out[i - 1]
        return out

    def _detect_change_points(self, steps: np.ndarray, values: np.ndarray) -> List[int]:
        """Detect structural shifts in first-differences using standardized CUSUM."""
        if len(values) < 6:
            return []

        diffs = np.diff(values)
        med = float(np.median(diffs))
        mad = float(np.median(np.abs(diffs - med))) * 1.4826
        scale = max(mad, float(np.std(diffs)) * 0.5, 1e-6)

        z = (diffs - med) / scale
        pos_cusum = 0.0
        neg_cusum = 0.0
        cps: List[int] = []

        for idx, zi in enumerate(z):
            pos_cusum = max(0.0, pos_cusum + zi - 0.5)
            neg_cusum = min(0.0, neg_cusum + zi + 0.5)
            if pos_cusum > self.cusum_threshold or abs(neg_cusum) > self.cusum_threshold:
                cp_step = int(steps[idx + 1])
                if not cps or cp_step - cps[-1] > 0:
                    cps.append(cp_step)
                pos_cusum = 0.0
                neg_cusum = 0.0

        return cps

    def detect(
        self,
        trajectory: Trajectory,
        metric_key: str = "val_loss",
    ) -> RegimeReport:
        if len(trajectory) < 4:
            first_step = trajectory[0].step if len(trajectory) > 0 else 0
            return RegimeReport(
                current_regime=TrainingRegime.WARMUP,
                regime_confidence=0.6,
                scaling_start_step=first_step,
                summary="Early warmup phase; collecting baseline checkpoints.",
            )

        pts = [p for p in trajectory.points if getattr(p, metric_key, None) is not None]
        if len(pts) < 4:
            pts = [p for p in trajectory.points if p.train_loss is not None]
            metric_key = "train_loss"

        if len(pts) < 4:
            return RegimeReport(
                current_regime=TrainingRegime.WARMUP,
                regime_confidence=0.5,
                scaling_start_step=trajectory[0].step,
                summary="Insufficient metric points for regime classification.",
            )

        steps = np.array([p.step for p in pts], dtype=float)
        vals = np.array([float(getattr(p, metric_key)) for p in pts], dtype=float)
        smoothed = self._ema(vals)

        # Estimate post-warmup start step (skip initial transient if trajectory is long enough)
        warmup_idx = min(max(0, int(len(pts) * self.warmup_fraction)), len(pts) - 4)
        # If initial loss actually increases during LR warmup, advance past peak
        if len(vals) >= 6:
            early_peak = int(np.argmax(vals[: max(3, len(pts) // 4)]))
            if early_peak > 0 and early_peak < len(pts) - 3:
                warmup_idx = max(warmup_idx, early_peak)
        scaling_start_step = int(steps[warmup_idx])

        change_points = self._detect_change_points(steps, vals)

        # Recent window dynamics
        win = min(5, len(vals))
        recent_steps = steps[-win:]
        recent_vals = vals[-win:]
        recent_smooth = smoothed[-win:]

        dx = max(float(recent_steps[-1] - recent_steps[0]), 1.0)
        dy = float(recent_smooth[-1] - recent_smooth[0])
        slope = dy / dx

        rel_change = abs(dy) / max(abs(float(recent_smooth[0])), 1e-6)
        raw_rel_change = abs(float(recent_vals[-1] - recent_vals[0])) / max(abs(float(recent_vals[0])), 1e-6)
        diffs = np.diff(recent_vals)
        volatility = float(np.std(diffs) / max(abs(float(np.mean(recent_vals))), 1e-6))

        # Check LR decay in recent window
        lrs = [p.learning_rate for p in pts[-win:] if p.learning_rate is not None]
        lr_decay_detected = len(lrs) >= 2 and lrs[-1] < lrs[0] * 0.85

        # 1. Overfitting check
        if trajectory.detect_overfitting(lookback=win):
            return RegimeReport(
                current_regime=TrainingRegime.OVERFITTING,
                regime_confidence=0.90,
                scaling_start_step=scaling_start_step,
                change_points=change_points,
                smoothed_slope=slope,
                volatility=volatility,
                lr_decay_detected=lr_decay_detected,
                summary="Validation metric diverging upward while training loss decreases.",
            )

        # 2. Unstable / Spiking check
        if volatility > 0.12 or (len(vals) >= 4 and vals[-1] > np.median(vals[:-1]) * 1.4):
            return RegimeReport(
                current_regime=TrainingRegime.UNSTABLE,
                regime_confidence=0.85,
                scaling_start_step=scaling_start_step,
                change_points=change_points,
                smoothed_slope=slope,
                volatility=volatility,
                lr_decay_detected=lr_decay_detected,
                summary="High loss volatility or spike detected; training dynamics destabilized.",
            )

        # 3. LR Cooldown / Annealing phase
        if lr_decay_detected and slope < 0 and rel_change >= 0.005:
            return RegimeReport(
                current_regime=TrainingRegime.COOLDOWN,
                regime_confidence=0.84,
                scaling_start_step=scaling_start_step,
                change_points=change_points,
                smoothed_slope=slope,
                volatility=volatility,
                lr_decay_detected=True,
                summary="Active LR cooldown/annealing driving rapid loss reduction.",
            )

        # 4. Plateau check
        if min(rel_change, raw_rel_change) < 0.006 and abs(slope) < 1e-4:
            return RegimeReport(
                current_regime=TrainingRegime.PLATEAU,
                regime_confidence=0.82,
                scaling_start_step=scaling_start_step,
                change_points=change_points,
                smoothed_slope=slope,
                volatility=volatility,
                lr_decay_detected=lr_decay_detected,
                summary="Loss curve has flattened; diminishing marginal returns on compute.",
            )

        # 5. Healthy Power-Law Scaling
        return RegimeReport(
            current_regime=TrainingRegime.SCALING,
            regime_confidence=0.86,
            scaling_start_step=scaling_start_step,
            change_points=change_points,
            smoothed_slope=slope,
            volatility=volatility,
            lr_decay_detected=lr_decay_detected,
            summary="Steady power-law scaling regime; continued compute yields predictable gains.",
        )
