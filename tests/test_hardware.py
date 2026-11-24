import pytest
from thumb_ai.hardware import (
    HARDWARE_PRESETS,
    REGIONAL_CARBON_INTENSITY,
    CarbonTracker,
)


def test_hardware_presets_exist():
    assert "NVIDIA H100 SXM5 80GB" in HARDWARE_PRESETS
    assert "NVIDIA A100 SXM4 80GB" in HARDWARE_PRESETS
    spec = HARDWARE_PRESETS["NVIDIA H100 SXM5 80GB"]
    assert spec.tdp_watts == 700.0
    assert spec.tflops_fp16 == 989.0


def test_carbon_tracker_calculation():
    tracker = CarbonTracker(
        hardware_name="NVIDIA A100 SXM4 80GB",
        num_devices=8,
        pue=1.15,
        region="us-west-oregon",
    )
    # 8 * 400W * 1.15 = 3680 Watts = 3.68 kW
    # 10 hours = 36.8 kWh
    # Oregon intensity = 98 g/kWh => 36.8 * 98 = 3606.4 g = 3.6064 kg
    impact = tracker.compute_impact(duration_hours=10.0)
    assert pytest.approx(impact.energy_kwh, rel=1e-2) == 36.8
    assert pytest.approx(impact.carbon_emissions_kg, rel=1e-2) == 3.6064
    assert impact.equivalent_car_miles > 0.0
    assert impact.trees_offset_per_year > 0.0


def test_clean_energy_region_comparison():
    tracker_clean = CarbonTracker(region="eu-north-sweden")
    tracker_coal = CarbonTracker(region="ap-southeast-singapore")

    impact_clean = tracker_clean.compute_impact(5.0)
    impact_coal = tracker_coal.compute_impact(5.0)

    assert impact_clean.carbon_emissions_kg < impact_coal.carbon_emissions_kg
