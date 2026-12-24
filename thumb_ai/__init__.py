"""
Thumb-AI: Compute-Aware Training Continuation Intelligence for ML, DL & LLM Training.

Maximizes useful model improvement per unit of additional computation via
Training Continuation Value (TCV).
"""

__version__ = "0.3.0"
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
    load_auto,
    load_hf_trainer_state,
    load_jsonl,
    load_wandb_history,
)
from .regime import RegimeDetector, RegimeReport, TrainingRegime
from .counterfactual import CounterfactualAnalysis, CounterfactualSimulator, StrategyOutcome
from .alerts import AlertPayload, WebhookAlerter
from .allocator import FleetAllocationReport, FleetAllocator, RunAllocation
from .benchmark import BenchmarkScenarioResult, BenchmarkSummary, run_benchmark
from .copilot import CopilotResponse, GeminiCopilot
from .economics import ComputeEconomicsAnalyzer, ComputeEconomicsReport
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
    "load_auto",
    "load_hf_trainer_state",
    "load_jsonl",
    "load_wandb_history",
    "RegimeDetector",
    "RegimeReport",
    "TrainingRegime",
    "CounterfactualAnalysis",
    "CounterfactualSimulator",
    "StrategyOutcome",
    "AlertPayload",
    "WebhookAlerter",
    "FleetAllocationReport",
    "FleetAllocator",
    "RunAllocation",
    "CopilotResponse",
    "GeminiCopilot",
    "ComputeEconomicsAnalyzer",
    "ComputeEconomicsReport",
    "BenchmarkScenarioResult",
    "BenchmarkSummary",
    "run_benchmark",
    "run_dashboard",
]
