"""
Neural scaling laws and asymptotic trajectory curve fitting for deep learning.

Implements empirical scaling models (Kaplan et al., Chinchilla/Hoffmann et al.)
with irreducible loss bounds, model selection via AIC/BIC, and robust extrapolation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import numpy as np


@dataclass
class FitResult:
    """Outcome of fitting an empirical scaling curve to trajectory checkpoints."""

    model_name: str
    params: dict[str, float]
    r2: float
    rmse: float
    aic: float
    bic: float
    predict_fn: Callable[[np.ndarray | float], np.ndarray | float]

    def predict(self, steps: np.ndarray | float | int) -> np.ndarray | float:
        """Evaluate the fitted curve at arbitrary future or past steps."""
        arr = np.asarray(steps, dtype=float)
        single = arr.ndim == 0
        vals = self.predict_fn(arr)
        if single:
            return float(vals)
        return vals


class PowerLawModel:
    """
    Standard log-log power law: L(t) = a * t^(-b)
    Commonly used for pre-asymptotic power-law regimes.
    """

    name = "power_law"

    @staticmethod
    def fit(steps: np.ndarray, values: np.ndarray) -> Optional[FitResult]:
        if len(steps) < 2 or np.any(values <= 0) or np.any(steps <= 0):
            return None

        log_x = np.log(steps)
        log_y = np.log(values)

        A = np.vstack([log_x, np.ones(len(log_x))]).T
        try:
            sol, residuals, rank, s = np.linalg.lstsq(A, log_y, rcond=None)
        except Exception:
            return None

        slope, intercept = sol[0], sol[1]
        b = -slope
        a = float(np.exp(intercept))

        if b <= -0.5:  # Diverging upwards aggressively
            return None

        def predict(x: np.ndarray | float) -> np.ndarray | float:
            safe_x = np.maximum(x, 1.0)
            return a * np.power(safe_x, -b)

        preds = predict(steps)
        ss_res = float(np.sum((values - preds) ** 2))
        ss_tot = float(np.sum((values - np.mean(values)) ** 2))
        r2 = 1.0 - (ss_res / (ss_tot + 1e-9)) if ss_tot > 0 else 0.0
        r2 = float(np.clip(r2, -1.0, 1.0))
        rmse = float(np.sqrt(np.mean((values - preds) ** 2)))

        n = len(steps)
        k = 2
        aic = n * math.log(max(ss_res / n, 1e-12)) + 2 * k
        bic = n * math.log(max(ss_res / n, 1e-12)) + k * math.log(n)

        return FitResult(
            model_name="Power Law",
            params={"a": a, "b": b},
            r2=r2,
            rmse=rmse,
            aic=aic,
            bic=bic,
            predict_fn=predict,
        )


class AsymptoticPowerLawModel:
    """
    Modified power law with irreducible loss floor:
    L(t) = L_inf + a * t^(-b)

    Crucial for realistic training trajectories where loss asymptotically
    approaches an entropy/noise limit rather than 0.
    """

    name = "asymptotic_power_law"

    @classmethod
    def fit(cls, steps: np.ndarray, values: np.ndarray) -> Optional[FitResult]:
        if len(steps) < 3:
            return None

        min_val = float(np.min(values))
        # Search candidate irreducible loss floors between 0 and 0.98 * min_val
        candidate_floors = np.linspace(0.0, max(0.0, min_val * 0.95), num=25)

        best_fit: Optional[FitResult] = None
        best_rmse = float("inf")

        for floor in candidate_floors:
            shifted = values - floor
            if np.any(shifted <= 1e-7):
                continue
            log_x = np.log(steps)
            log_y = np.log(shifted)
            A = np.vstack([log_x, np.ones(len(log_x))]).T
            try:
                slope, intercept = np.linalg.lstsq(A, log_y, rcond=None)[0]
            except Exception:
                continue

            b = -slope
            a = float(np.exp(intercept))
            if b <= 0.001:  # Not decaying
                continue

            preds = floor + a * np.power(steps, -b)
            rmse = float(np.sqrt(np.mean((values - preds) ** 2)))

            if rmse < best_rmse:
                best_rmse = rmse
                ss_res = float(np.sum((values - preds) ** 2))
                ss_tot = float(np.sum((values - np.mean(values)) ** 2))
                r2 = 1.0 - (ss_res / (ss_tot + 1e-9)) if ss_tot > 0 else 0.0
                n = len(steps)
                k = 3
                aic = n * math.log(max(ss_res / n, 1e-12)) + 2 * k
                bic = n * math.log(max(ss_res / n, 1e-12)) + k * math.log(n)

                def make_predict(c_floor: float, c_a: float, c_b: float):
                    return lambda x: c_floor + c_a * np.power(np.maximum(x, 1.0), -c_b)

                best_fit = FitResult(
                    model_name="Asymptotic Power Law",
                    params={"L_inf": float(floor), "a": a, "b": b},
                    r2=float(np.clip(r2, -1.0, 1.0)),
                    rmse=rmse,
                    aic=aic,
                    bic=bic,
                    predict_fn=make_predict(floor, a, b),
                )

        return best_fit


class ExponentialDecayModel:
    """
    Exponential convergence model:
    L(t) = L_inf + a * exp(-b * (t / t0))
    Fits fast initial learning phases or convex convergence.
    """

    name = "exponential_decay"

    @classmethod
    def fit(cls, steps: np.ndarray, values: np.ndarray) -> Optional[FitResult]:
        if len(steps) < 3:
            return None

        t0 = float(steps[-1])
        norm_steps = steps / max(t0, 1.0)
        min_val = float(np.min(values))
        candidate_floors = np.linspace(0.0, max(0.0, min_val * 0.95), num=20)

        best_fit: Optional[FitResult] = None
        best_rmse = float("inf")

        for floor in candidate_floors:
            shifted = values - floor
            if np.any(shifted <= 1e-7):
                continue
            log_y = np.log(shifted)
            A = np.vstack([norm_steps, np.ones(len(norm_steps))]).T
            try:
                slope, intercept = np.linalg.lstsq(A, log_y, rcond=None)[0]
            except Exception:
                continue

            b = -slope
            a = float(np.exp(intercept))
            if b <= 0.01:
                continue

            preds = floor + a * np.exp(-b * norm_steps)
            rmse = float(np.sqrt(np.mean((values - preds) ** 2)))

            if rmse < best_rmse:
                best_rmse = rmse
                ss_res = float(np.sum((values - preds) ** 2))
                ss_tot = float(np.sum((values - np.mean(values)) ** 2))
                r2 = 1.0 - (ss_res / (ss_tot + 1e-9)) if ss_tot > 0 else 0.0
                n = len(steps)
                k = 3
                aic = n * math.log(max(ss_res / n, 1e-12)) + 2 * k
                bic = n * math.log(max(ss_res / n, 1e-12)) + k * math.log(n)

                def make_predict(c_floor: float, c_a: float, c_b: float, c_t0: float):
                    return lambda x: c_floor + c_a * np.exp(-c_b * (np.maximum(x, 1.0) / c_t0))

                best_fit = FitResult(
                    model_name="Exponential Decay",
                    params={"L_inf": float(floor), "a": a, "b": b, "t0": t0},
                    r2=float(np.clip(r2, -1.0, 1.0)),
                    rmse=rmse,
                    aic=aic,
                    bic=bic,
                    predict_fn=make_predict(floor, a, b, t0),
                )

        return best_fit


class ScalingLawSelector:
    """
    Evaluates and selects the most physically plausible, highest-fidelity
    scaling model for a given training run.
    """

    @classmethod
    def fit_best(
        cls, steps: np.ndarray | Sequence[float], values: np.ndarray | Sequence[float]
    ) -> FitResult:
        s = np.asarray(steps, dtype=float)
        v = np.asarray(values, dtype=float)

        candidates: List[FitResult] = []

        # 1. Asymptotic Power Law (Preferred for realistic ML training)
        asymp = AsymptoticPowerLawModel.fit(s, v)
        if asymp and asymp.r2 > 0.0:
            candidates.append(asymp)

        # 2. Standard Power Law
        pl = PowerLawModel.fit(s, v)
        if pl and pl.r2 > 0.0:
            candidates.append(pl)

        # 3. Exponential Decay
        exp_m = ExponentialDecayModel.fit(s, v)
        if exp_m and exp_m.r2 > 0.0:
            candidates.append(exp_m)

        if not candidates:
            # Fallback to linear or constant extrapolation
            mean_val = float(np.mean(v)) if len(v) > 0 else 1.0
            return FitResult(
                model_name="Constant Baseline",
                params={"mean": mean_val},
                r2=0.0,
                rmse=float(np.std(v)) if len(v) > 0 else 0.0,
                aic=float("inf"),
                bic=float("inf"),
                predict_fn=lambda x: np.full_like(np.asarray(x, dtype=float), mean_val),
            )

        # Sort primarily by lowest AIC (parsimonious goodness-of-fit), breaking ties with R2
        candidates.sort(key=lambda m: (m.aic, -m.r2))
        return candidates[0]
