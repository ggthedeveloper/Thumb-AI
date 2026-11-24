import json
import tempfile
from pathlib import Path
import pytest
from thumb_ai.integrations.huggingface import ThumbAICallback
from thumb_ai.integrations.pytorch import ThumbAITracker
from thumb_ai.integrations.parsers import load_hf_trainer_state, load_wandb_history


def test_huggingface_callback_mock():
    callback = ThumbAICallback(horizon_steps=200, auto_stop=True)

    class MockControl:
        should_training_stop = False

    class MockState:
        global_step = 100

    control = MockControl()
    state = MockState()

    callback.on_train_begin(None, state, control)

    # Simulate steps
    for step in [100, 200, 300, 400]:
        state.global_step = step
        callback.on_log(
            None,
            state,
            control,
            logs={"loss": 2.0 * (step / 100.0) ** -0.3, "eval_loss": 2.1 * (step / 100.0) ** -0.3},
        )

    assert len(callback.trajectory) == 4
    assert callback.trajectory[-1].step == 400


def test_pytorch_tracker():
    tracker = ThumbAITracker(horizon_steps=200, auto_stop=True)

    res = None
    for s in [50, 100, 150, 200, 250]:
        res = tracker.log(step=s, train_loss=2.5 - s * 0.005, val_loss=2.6 - s * 0.005)

    assert res is not None
    assert res.decision is not None
    assert len(tracker.trajectory) == 5


def test_load_hf_trainer_state():
    sample_hf_data = {
        "log_history": [
            {"step": 100, "loss": 2.45, "learning_rate": 5e-5, "epoch": 0.5},
            {"step": 100, "eval_loss": 2.50},
            {"step": 200, "loss": 1.95, "learning_rate": 4e-5, "epoch": 1.0},
            {"step": 200, "eval_loss": 2.05},
            {"step": 300, "loss": 1.60, "learning_rate": 3e-5, "epoch": 1.5},
        ]
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(sample_hf_data, f)
        tmp_path = f.name

    try:
        traj = load_hf_trainer_state(tmp_path)
        assert len(traj) == 3
        assert traj[0].step == 100
        assert traj[0].train_loss == 2.45
        assert traj[0].val_loss == 2.50
        assert traj[2].step == 300
    finally:
        Path(tmp_path).unlink()
