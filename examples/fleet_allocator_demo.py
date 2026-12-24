"""Example: Fleet Capital Allocator across real HuggingFace and UCI logs."""

from pathlib import Path
from thumb_ai import FleetAllocator, load_auto

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

runs = {
    "HF ViT CIFAR-10": load_auto(EXAMPLES / "hf_vit_cifar10.json"),
    "HF DistilBERT NER": load_auto(EXAMPLES / "hf_distilbert_conll03.json"),
    "UCI Breast Cancer": load_auto(EXAMPLES / "real_mlp_breast_cancer.csv"),
    "UCI Digits Overfit": load_auto(EXAMPLES / "real_mlp_digits_overfit.csv"),
}

report = FleetAllocator(horizon_steps=500).allocate(runs, total_budget_usd=100.0)
print(f"Freed Budget: ${report.freed_budget_usd:.2f} | Stopped: {report.runs_stopped} | Boosted: {report.runs_boosted}")
for alloc in report.allocations:
    print(f"- {alloc.run_name}: {alloc.allocation_action} (${alloc.assigned_budget_usd:.2f}, {alloc.budget_share_pct}%)")
