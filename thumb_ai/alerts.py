"""
Alerting and audit receipt emitter for Thumb-AI training monitors.

Supports Slack, Discord, generic JSON webhooks, and local JSON audit receipts
with zero external dependencies.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .recommendation import Recommendation
from .regime import RegimeReport


@dataclass
class AlertPayload:
    """Structured alert payload sent on stopping/warning events."""

    timestamp_utc: str
    run_name: str
    step: int
    decision: str
    regime: str
    headline: str
    expected_gain: float
    expected_cost_usd: float
    confidence: float
    best_checkpoint_step: Optional[int]
    suggested_action: str


class WebhookAlerter:
    """Dispatches training continuation alerts to Slack/Discord/HTTP webhooks or local JSON receipts."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        run_name: str = "thumb-ai-run",
        timeout_seconds: float = 5.0,
    ):
        self.webhook_url = webhook_url
        self.run_name = run_name
        self.timeout_seconds = timeout_seconds

    def build_payload(
        self,
        step: int,
        recommendation: Recommendation,
        regime: Optional[RegimeReport] = None,
    ) -> AlertPayload:
        return AlertPayload(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            run_name=self.run_name,
            step=step,
            decision=recommendation.action.value,
            regime=regime.current_regime.value if regime else "UNKNOWN",
            headline=recommendation.headline,
            expected_gain=round(recommendation.tcv.expected_delta_performance, 5),
            expected_cost_usd=round(recommendation.tcv.expected_delta_compute_cost, 2),
            confidence=round(recommendation.confidence, 3),
            best_checkpoint_step=recommendation.best_checkpoint_step,
            suggested_action=recommendation.suggested_action,
        )

    def format_slack_message(self, payload: AlertPayload) -> dict:
        text = (
            f"*[Thumb-AI | {payload.run_name}]* Step `{payload.step}` -> *{payload.decision}* "
            f"(Regime: `{payload.regime}`)\n"
            f"> {payload.headline}\n"
            f"Expected Gain: `{payload.expected_gain}` | Horizon Cost: `${payload.expected_cost_usd:.2f}` | "
            f"Best Checkpoint: `{payload.best_checkpoint_step}`\n"
            f"Action: {payload.suggested_action}"
        )
        return {"text": text, "content": text}  # 'text' for Slack, 'content' for Discord

    def send(self, payload: AlertPayload) -> bool:
        """POST alert to webhook_url. Returns True on HTTP 2xx, False otherwise."""
        if not self.webhook_url:
            return False
        body = json.dumps(self.format_slack_message(payload)).encode("utf-8")
        req = urllib.request.Request(
            self.webhook_url,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "Thumb-AI/0.3.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def write_receipt(self, payload: AlertPayload, output_path: str | Path) -> Path:
        """Persist a machine-readable JSON audit receipt for the stopping/continuation decision."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(payload), f, indent=2)
        return path
