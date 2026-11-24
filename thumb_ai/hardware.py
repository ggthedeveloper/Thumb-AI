"""
Hardware catalog, energy consumption metrics, and carbon emissions intelligence.

Provides realistic energy modeling across modern AI accelerators (H100, A100, TPU, RTX)
with datacenter PUE and regional grid carbon intensity tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class HardwareSpec:
    """Hardware accelerator specifications and compute characteristics."""

    name: str
    vendor: str
    tflops_fp16: float
    memory_gb: int
    tdp_watts: float
    typical_cost_per_hour: float
    is_cloud: bool = True


HARDWARE_PRESETS: Dict[str, HardwareSpec] = {
    "NVIDIA H100 SXM5 80GB": HardwareSpec(
        name="NVIDIA H100 SXM5 80GB",
        vendor="NVIDIA",
        tflops_fp16=989.0,
        memory_gb=80,
        tdp_watts=700.0,
        typical_cost_per_hour=3.65,
    ),
    "NVIDIA H100 PCIe 80GB": HardwareSpec(
        name="NVIDIA H100 PCIe 80GB",
        vendor="NVIDIA",
        tflops_fp16=756.0,
        memory_gb=80,
        tdp_watts=350.0,
        typical_cost_per_hour=2.85,
    ),
    "NVIDIA A100 SXM4 80GB": HardwareSpec(
        name="NVIDIA A100 SXM4 80GB",
        vendor="NVIDIA",
        tflops_fp16=312.0,
        memory_gb=80,
        tdp_watts=400.0,
        typical_cost_per_hour=2.50,
    ),
    "NVIDIA A100 PCIe 40GB": HardwareSpec(
        name="NVIDIA A100 PCIe 40GB",
        vendor="NVIDIA",
        tflops_fp16=312.0,
        memory_gb=40,
        tdp_watts=250.0,
        typical_cost_per_hour=1.60,
    ),
    "NVIDIA L40S 48GB": HardwareSpec(
        name="NVIDIA L40S 48GB",
        vendor="NVIDIA",
        tflops_fp16=366.0,
        memory_gb=48,
        tdp_watts=350.0,
        typical_cost_per_hour=1.65,
    ),
    "NVIDIA RTX 4090 24GB": HardwareSpec(
        name="NVIDIA RTX 4090 24GB",
        vendor="NVIDIA",
        tflops_fp16=165.0,
        memory_gb=24,
        tdp_watts=450.0,
        typical_cost_per_hour=0.74,
        is_cloud=False,
    ),
    "Google TPU v5e": HardwareSpec(
        name="Google TPU v5e",
        vendor="Google",
        tflops_fp16=197.0,
        memory_gb=16,
        tdp_watts=200.0,
        typical_cost_per_hour=1.20,
    ),
    "Google TPU v5p": HardwareSpec(
        name="Google TPU v5p",
        vendor="Google",
        tflops_fp16=459.0,
        memory_gb=95,
        tdp_watts=450.0,
        typical_cost_per_hour=3.20,
    ),
    "Apple M3 Max 128GB": HardwareSpec(
        name="Apple M3 Max 128GB",
        vendor="Apple",
        tflops_fp16=40.0,
        memory_gb=128,
        tdp_watts=75.0,
        typical_cost_per_hour=0.0,
        is_cloud=False,
    ),
}

REGIONAL_CARBON_INTENSITY: Dict[str, float] = {
    "us-east-virginia": 379.0,  # gCO2eq/kWh
    "us-west-oregon": 98.0,  # Low carbon hydro/renewables
    "eu-west-ireland": 288.0,
    "eu-north-sweden": 22.0,  # Ultra-clean hydro/nuclear
    "eu-central-germany": 365.0,
    "ap-southeast-singapore": 412.0,
    "global-average": 420.0,
}


@dataclass
class EnvironmentalImpact:
    """Environmental and power consumption summary for a training trajectory."""

    duration_hours: float
    energy_kwh: float
    carbon_emissions_kg: float
    pue: float
    region: str
    equivalent_car_miles: float
    trees_offset_per_year: float

    def to_dict(self) -> dict:
        return {
            "duration_hours": round(self.duration_hours, 3),
            "energy_kwh": round(self.energy_kwh, 2),
            "carbon_emissions_kg": round(self.carbon_emissions_kg, 2),
            "pue": self.pue,
            "region": self.region,
            "equivalent_car_miles": round(self.equivalent_car_miles, 1),
            "trees_offset_per_year": round(self.trees_offset_per_year, 2),
        }


class CarbonTracker:
    """Calculates power and carbon emissions for machine learning training runs."""

    def __init__(
        self,
        hardware_name: str = "NVIDIA A100 SXM4 80GB",
        num_devices: int = 1,
        pue: float = 1.15,
        region: str = "global-average",
    ):
        self.hardware = HARDWARE_PRESETS.get(
            hardware_name, HARDWARE_PRESETS["NVIDIA A100 SXM4 80GB"]
        )
        self.num_devices = max(1, num_devices)
        self.pue = max(1.0, pue)
        self.region = region if region in REGIONAL_CARBON_INTENSITY else "global-average"
        self.carbon_intensity = REGIONAL_CARBON_INTENSITY[self.region]

    def compute_impact(self, duration_hours: float) -> EnvironmentalImpact:
        """Derive energy and carbon impact for an elapsed or projected duration."""
        # Total watts = devices * tdp * PUE
        total_watts = self.num_devices * self.hardware.tdp_watts * self.pue
        energy_kwh = (total_watts * duration_hours) / 1000.0

        # Carbon emissions in kg (gCO2 / 1000)
        emissions_kg = (energy_kwh * self.carbon_intensity) / 1000.0

        # Equivalencies: 1 gallon gasoline = ~8.887 kg CO2, passenger car = ~0.404 kg/mile
        car_miles = emissions_kg / 0.404
        # 1 tree absorbs ~21.77 kg CO2 per year
        trees = emissions_kg / 21.77

        return EnvironmentalImpact(
            duration_hours=duration_hours,
            energy_kwh=energy_kwh,
            carbon_emissions_kg=emissions_kg,
            pue=self.pue,
            region=self.region,
            equivalent_car_miles=car_miles,
            trees_offset_per_year=trees,
        )

    @classmethod
    def list_hardware(cls) -> List[str]:
        return list(HARDWARE_PRESETS.keys())

    @classmethod
    def list_regions(cls) -> List[str]:
        return list(REGIONAL_CARBON_INTENSITY.keys())
