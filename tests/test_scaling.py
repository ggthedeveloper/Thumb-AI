import numpy as np
import pytest
from thumb_ai.scaling import (
    AsymptoticPowerLawModel,
    ExponentialDecayModel,
    PowerLawModel,
    ScalingLawSelector,
)


def test_power_law_fit():
    steps = np.array([100, 200, 400, 800, 1600], dtype=float)
    # y = 3.0 * x^(-0.3)
    values = 3.0 * np.power(steps, -0.3)

    fit = PowerLawModel.fit(steps, values)
    assert fit is not None
    assert fit.r2 > 0.99
    assert pytest.approx(fit.predict(3200), rel=1e-2) == 3.0 * (3200 ** -0.3)


def test_asymptotic_power_law_fit():
    steps = np.array([100, 200, 400, 800, 1600, 3200], dtype=float)
    # Asymptote at 0.5: y = 0.5 + 2.0 * x^(-0.4)
    values = 0.5 + 2.0 * np.power(steps, -0.4)

    fit = AsymptoticPowerLawModel.fit(steps, values)
    assert fit is not None
    assert fit.r2 > 0.95
    pred = fit.predict(6400)
    assert pred >= 0.49  # Should respect asymptote


def test_exponential_decay_fit():
    steps = np.array([10, 20, 30, 40, 50], dtype=float)
    values = 0.2 + 1.5 * np.exp(-0.08 * steps)

    fit = ExponentialDecayModel.fit(steps, values)
    assert fit is not None
    assert fit.r2 > 0.90


def test_scaling_selector_picks_best():
    steps = np.array([100, 200, 300, 400, 500, 600], dtype=float)
    values = 0.8 + 1.8 * np.power(steps, -0.35)

    best = ScalingLawSelector.fit_best(steps, values)
    assert best is not None
    assert best.r2 > 0.90
    assert best.model_name in ["Asymptotic Power Law", "Power Law"]
