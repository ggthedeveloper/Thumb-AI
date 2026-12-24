"""Tests for JSONL and auto-format log parser edge cases."""

import json
from pathlib import Path
import pytest

from thumb_ai.integrations.parsers import load_auto, load_jsonl


def test_load_jsonl_skips_blank_lines_and_missing_metrics(tmp_path: Path):
    p = tmp_path / "run.jsonl"
    p.write_text(
        "\n".join([
            json.dumps({"step": 10, "loss": 2.0, "eval_loss": 2.1}),
            "",
            json.dumps({"step": 15, "note": "no metrics"}),
            json.dumps({"step": 20, "loss": 1.6, "eval_loss": 1.7}),
            json.dumps({"step": 30, "loss": 1.3, "eval_loss": 1.4}),
        ]),
        encoding="utf-8",
    )
    traj = load_jsonl(p)
    assert len(traj) == 3
    assert traj[0].step == 10
    assert traj[-1].val_loss == 1.4


def test_load_auto_raises_on_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_auto(tmp_path / "does_not_exist.csv")
