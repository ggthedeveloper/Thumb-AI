"""Example: Role-aware Gemini Co-Pilot across Student, Researcher, and Engineer modes."""

from thumb_ai import ComputeEconomicsAnalyzer, GeminiCopilot, RegimeDetector, TCVCalculator, load_auto
from pathlib import Path

traj = load_auto(Path(__file__).resolve().parent / "hf_vit_cifar10.json")
tcv = TCVCalculator().calculate_tcv(traj, horizon_steps=500, metric_key="train_loss")
reg = RegimeDetector().detect(traj, metric_key="train_loss")
econ = ComputeEconomicsAnalyzer().analyze(traj, metric_key="train_loss")

telemetry = {
    "decision": "CONTINUE",
    "regime": {"current": reg.current_regime.value},
    "tcv": {"normalized_tcv": tcv.normalized_tcv, "expected_delta_performance": tcv.expected_delta_performance},
    "economics": {"marginal_cost_per_001_loss_usd": econ.marginal_cost_per_001_loss_usd},
}

for role in ("student", "researcher", "engineer"):
    res = GeminiCopilot().analyze(telemetry, question="What should I do next?", role=role)
    print(f"\n[{role.upper()}]\n{res.answer}")
