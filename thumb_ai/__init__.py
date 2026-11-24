"""
Thumb-AI: Compute-Aware Training Continuation Intelligence for ML, DL & LLM Training.

Maximizes useful model improvement per unit of additional computation via
Training Continuation Value (TCV).
"""

__version__ = "0.2.0"
__author__ = "Gaurav Gautam <ggraipurchor@gmail.com>"

from .trajectory import Trajectory, TrajectoryPoint
from .tcv import TCVCalculator, ComputeProfile, TCVEstimate
from .recommendation import RecommendationEngine, Decision, Recommendation
from .scaling import (
    FitResult,
    PowerLawModel,
    AsymptoticPowerLawModel,
    ExponentialDecayModel,
    ScalingLawSelector,
)
from .frontier import (
    FrontierAnalyzer,
    OptimalStoppingFrontier,
    TrajectoryConfidenceInterval,
    FrontierPoint,
)
from .hardware import (
    CarbonTracker,
    EnvironmentalImpact,
    HARDWARE_PRESETS,
    HardwareSpec,
    REGIONAL_CARBON_INTENSITY,
)
from .diagnostics import (
    DiagnosticFinding,
    PathologyType,
    Severity,
    TrajectoryDiagnostics,
    TrajectoryHealthReport,
)
from .integrations import (
    ThumbAICallback,
    ThumbAITracker,
    load_hf_trainer_state,
    load_wandb_history,
)
from .dashboard import run_dashboard

__all__ = [
    "Trajectory",
    "TrajectoryPoint",
    "TCVCalculator",
    "ComputeProfile",
    "TCVEstimate",
    "RecommendationEngine",
    "Decision",
    "Recommendation",
    "FitResult",
    "PowerLawModel",
    "AsymptoticPowerLawModel",
    "ExponentialDecayModel",
    "ScalingLawSelector",
    "FrontierAnalyzer",
    "OptimalStoppingFrontier",
    "TrajectoryConfidenceInterval",
    "FrontierPoint",
    "CarbonTracker",
    "EnvironmentalImpact",
    "HARDWARE_PRESETS",
    "HardwareSpec",
    "REGIONAL_CARBON_INTENSITY",
    "DiagnosticFinding",
    "PathologyType",
    "Severity",
    "TrajectoryDiagnostics",
    "TrajectoryHealthReport",
    "ThumbAICallback",
    "ThumbAITracker",
    "load_hf_trainer_state",
    "load_wandb_history",
    "run_dashboard",
]
