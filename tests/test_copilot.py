"""Tests for role-aware Gemini Co-Pilot."""

from thumb_ai.copilot import GeminiCopilot


def test_copilot_handles_missing_key_gracefully(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cop = GeminiCopilot(api_key="")
    # Force empty key to simulate missing config
    cop.api_key = None
    res = cop.analyze({"decision": "CONTINUE"}, question="Test?", role="student")
    assert res.available is False
    assert res.error == "missing_api_key"
