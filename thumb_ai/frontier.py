"""
Optimal stopping frontier and uncertainty quantification for training continuation.

Computes Pareto-optimal stopping points, marginal rate of return on compute investment,
and 95% confidence intervals on projected loss trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

from .scaling import FitResult, ScalingLawSelector
from .trajectory import Trajectory


@dataclass
class TrajectoryConfidenceInterval:
    """Statistical bounds on future performance trajectory."""

    steps: List[int]
    median: List[float]
    lower_95: List[float]
    upper_95: List[float]
    confidence_level: float = 0.95
    probability_of_improvement: float = 0.5


@dataclass
class FrontierPoint:
    """Evaluation point along the compute-continuation frontier."""

    step: int
    projected_metric: float
    cumulative_cost_usd: float
    marginal_tcv: float
    is_optimal_stop: bool = False


@dataclass
class OptimalStoppingFrontier:
    """
    Pareto continuation frontier mapping compute expenditure to expected gain.
    Pinpoints the exact step where marginal improvement drops below cost threshold.
    """

    current_step: int
    optimal_stop_step: int
    recommended_horizon: int
    current_metric: float
    projected_metric_at_stop: float
    expected_gain: float
    estimated_cost_usd: float
    return_on_compute_investment: float  # Expected Gain / Cost
    frontier_curve: List[FrontierPoint] = field(default_factory=list)
    confidence_interval: Optional[TrajectoryConfidenceInterval] = None


class FrontierAnalyzer:
    """
    Analyzes trajectory economics to determine the Pareto optimal stopping horizon.
    """

    def __init__(
        self,
        marginal_gain_threshold: float = 0.00005,  # Min loss drop per dollar to justify continuing
    ):
        self.marginal_gain_threshold = marginal_gain_threshold

    def compute_confidence_intervals(
        self,
        steps: np.ndarray,
        values: np.ndarray,
        future_steps: np.ndarray,
        fit: FitResult,
        confidence: float = 0.95,
    ) -> TrajectoryConfidenceInterval:
        """
        Calculates prediction intervals accounting for residual model variance
        and distance from empirical checkpoints.
        """
        n = len(steps)
        if n < 3:
            med = [float(fit.predict(s)) for s in future_steps]
            return TrajectoryConfidenceInterval(
                steps=[int(s) for s in future_steps],
                median=med,
                lower_95=med,
                upper_95=med,
                probability_of_improvement=0.5,
            )

        preds_historical = fit.predict(steps)
        residuals = values - preds_historical
        sigma = float(np.std(residuals)) if len(residuals) > 0 else 0.01

        mean_step = float(np.mean(steps))
        step_var = float(np.sum((steps - mean_step) ** 2)) + 1e-9

        # Student-t / z critical value (~1.96 for 95%)
        z = 1.96 if confidence >= 0.95 else 1.645

        future_s_list: List[int] = []
        med_list: List[float] = []
        lower_list: List[float] = []
        upper_list: List[float] = []

        for fs in future_steps:
            f = float(fs)
            y_hat = float(fit.predict(f))
            # Standard error of prediction expands as we extrapolate further
            extrap_factor = math.sqrt(1.0 + (1.0 / n) + ((f - mean_step) ** 2) / step_var)
            se_pred = sigma * extrap_factor
            margin = z * se_pred

            future_s_list.append(int(f))
            med_list.append(round(y_hat, 5))
            lower_list.append(round(max(0.0, y_hat - margin), 5))
            upper_list.append(round(y_hat + margin, 5))

        # Probability that projected value improves over current value
        curr_val = float(values[-1])
        final_y_hat = med_list[-1] if med_list else curr_val
        final_se = sigma * math.sqrt(1.0 + (1.0 / n) + ((future_steps[-1] - mean_step) ** 2) / step_var)
        z_improvement = (curr_val - final_y_hat) / max(final_se, 1e-6)
        # Approximate standard normal CDF
        prob_improve = 0.5 * (1.0 + math.erf(z_improvement / math.sqrt(2.0)))
        prob_improve = float(np.clip(prob_improve, 0.0, 1.0))

        return TrajectoryConfidenceInterval(
            steps=future_s_list,
            median=med_list,
            lower_95=lower_list,
            upper_95=upper_list,
            confidence_level=confidence,
            probability_of_improvement=prob_improve,
        )

    def analyze_frontier(
        self,
        trajectory: Trajectory,
        cost_per_step: float,
        metric_key: str = "val_loss",
        higher_is_better: bool = False,
        max_horizon: int = 5000,
        num_eval_points: int = 20,
    ) -> OptimalStoppingFrontier:
        """
        Simulates future training steps to find the Pareto optimal continuation limit.
        """
        steps = []
        vals = []
        for pt in trajectory.points:
            v = getattr(pt, metric_key, None)
            if v is not None and not math.isnan(v):
                steps.append(pt.step)
                vals.append(v)

        arr_steps = np.array(steps, dtype=float)
        arr_vals = np.array(vals, dtype=float)

        curr_step = int(arr_steps[-1])
        curr_val = float(arr_vals[-1])

        fit = ScalingLawSelector.fit_best(arr_steps, arr_vals)

        # Generate future evaluation steps
        step_delta = max(10, max_horizon // num_eval_points)
        future_steps = np.arange(curr_step + step_delta, curr_step + max_horizon + 1, step_delta, dtype=float)

        ci = self.compute_confidence_intervals(arr_steps, arr_vals, future_steps, fit)

        frontier_points: List[FrontierPoint] = []
        optimal_step = curr_step
        optimal_metric = curr_val
        best_roci = 0.0
        found_optimal = False

        prev_step = curr_step
        prev_metric = curr_val

        for s in future_steps:
            s_int = int(s)
            pred = float(fit.predict(s))
            if not higher_is_better and "loss" in metric_key.lower():
                pred = max(0.0, pred)

            steps_from_curr = s_int - curr_step
            cum_cost = steps_from_curr * cost_per_step

            # Marginal change from previous step
            d_steps = s_int - prev_step
            step_cost = d_steps * cost_per_step

            if not higher_is_better:
                marginal_gain = max(0.0, prev_metric - pred)
                total_gain = max(0.0, curr_val - pred)
            else:
                marginal_gain = max(0.0, pred - prev_metric)
                total_gain = max(0.0, pred - curr_val)

            marginal_rate = marginal_gain / max(step_cost, 1e-6)
            is_optimal = False

            # Check if marginal gain has dropped below economic continuation threshold
            if not found_optimal and marginal_rate < self.marginal_gain_threshold and steps_from_curr >= 200:
                is_optimal = True
                found_optimal = True
                optimal_step = s_int
                optimal_metric = pred

            frontier_points.append(
                FrontierPoint(
                    step=s_int,
                    projected_metric=round(pred, 5),
                    cumulative_cost_usd=round(cum_cost, 4),
                    marginal_tcv=round(marginal_rate, 4),
                    is_optimal_stop=is_optimal,
                )
            )

            prev_step = s_int
            prev_metric = pred

        # If rate never dropped below threshold, optimal stop is at max_horizon
        if not found_optimal and frontier_points:
            optimal_step = frontier_points[-1].step
            optimal_metric = frontier_points[-1].projected_metric
            frontier_points[-1].is_optimal_stop = True

        rec_horizon = optimal_step - curr_step
        tot_cost = rec_horizon * cost_per_step
        tot_gain = max(0.0, curr_val - optimal_metric) if not higher_is_better else max(0.0, optimal_metric - curr_val)
        roci = tot_gain / max(tot_cost, 1e-6)

        return OptimalStoppingFrontier(
            current_step=curr_step,
            optimal_stop_step=optimal_step,
            recommended_horizon=rec_horizon,
            current_metric=curr_val,
            projected_metric_at_stop=round(optimal_metric, 5),
            expected_gain=round(tot_gain, 5),
            estimated_cost_usd=round(tot_cost, 4),
            return_on_compute_investment=round(roci, 4),
            frontier_curve=frontier_points,
            confidence_interval=ci,
        )
