"""
Thumb-AI: Compute-Aware Training Continuation Intelligence for ML, DL & LLM Training.

Maximizes useful model improvement per unit of additional computation via
Training Continuation Value (TCV).
"""

__version__ = "0.1.0"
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
]
