"""
Gemini-powered AI Training Co-Pilot for Thumb-AI.

Synthesizes TCV, regime classification, scaling-law fits, compute economics,
and pathology findings into concrete ML engineering recommendations.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


def _load_env_key(env_path: Optional[Path] = None) -> Optional[str]:
    """Read GEMINI_API_KEY from environment or local .env file without external deps."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()

    candidates = [
        env_path,
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[1] / ".env",
    ]
    for path in candidates:
        if path and path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
    return None


@dataclass
class CopilotResponse:
    """Structured response from the Gemini Training Co-Pilot."""

    available: bool
    model: str
    answer: str
    error: Optional[str] = None


class GeminiCopilot:
    """Zero-dependency Gemini REST client tailored for Thumb-AI telemetry."""

    DEFAULT_MODEL = "gemini-3.5-flash-lite"

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key or _load_env_key()
        self.model = model

    def analyze(
        self,
        telemetry: Dict[str, Any],
        question: str = "Diagnose this training run and give concrete next steps.",
        role: str = "engineer",
    ) -> CopilotResponse:
        if not self.api_key:
            return CopilotResponse(
                available=False,
                model=self.model,
                answer="GEMINI_API_KEY not configured. Add it to .env or environment variables to enable AI Co-Pilot.",
                error="missing_api_key",
            )

        compact_context = {
            "decision": telemetry.get("decision"),
            "headline": telemetry.get("headline"),
            "regime": telemetry.get("regime"),
            "tcv": telemetry.get("tcv"),
            "economics": telemetry.get("economics"),
            "frontier": {
                k: v for k, v in (telemetry.get("frontier") or {}).items() if k in ("optimal_stop_step", "roci", "expected_gain", "estimated_cost_usd")
            },
            "health": telemetry.get("health"),
            "counterfactuals": telemetry.get("counterfactuals"),
            "best_checkpoint_step": telemetry.get("best_checkpoint_step"),
        }

        role_guides = {
            "student": "Explain clearly in simple terms with intuition so a student learning ML understands why this is happening.",
            "teacher": "Frame as a clear teaching note with key conceptual takeaways and a quick classroom discussion question.",
            "researcher": "Focus on scaling-law exponents, irreducible loss bounds, statistical confidence, and ablation/experiment ideas.",
            "engineer": "Be specific with step numbers, dollar costs, and actionable PyTorch/HF hyperparameter advice (LR, weight decay, rollback).",
            "developer": "Focus on CLI flags, Python SDK hooks, JSON/webhook automation, and CI/CD integration.",
        }
        role_instruction = role_guides.get(role.lower(), role_guides["engineer"])

        prompt = (
            f"You are Thumb-AI's Co-Pilot assisting a {role.upper()}. {role_instruction} "
            "Given the live telemetry JSON below, answer the user's question concisely in 4-6 bullet points. "
            "Do not invent metrics not in the JSON.\n\n"
            f"USER QUESTION: {question}\n\n"
            f"TELEMETRY JSON:\n{json.dumps(compact_context, indent=2)}"
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if not text:
                return CopilotResponse(
                    available=True,
                    model=self.model,
                    answer="Gemini returned an empty response.",
                    error="empty_response",
                )
            return CopilotResponse(available=True, model=self.model, answer=text)
        except Exception as e:
            return CopilotResponse(
                available=True,
                model=self.model,
                answer=f"Gemini API request failed: {e}",
                error=str(e),
            )
