"""
Parsers for existing experiment tracker logs (HuggingFace, WandB, CSV, JSON).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Union

from ..trajectory import Trajectory, TrajectoryPoint


def load_hf_trainer_state(file_path: Union[str, Path]) -> Trajectory:
    """
    Parses a Hugging Face `trainer_state.json` file into a Thumb-AI Trajectory.
    Extracts log_history entries including loss, eval_loss, learning_rate, and step.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trainer state file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    log_history = data.get("log_history", [])
    traj = Trajectory()

    # Merge step logs if train loss and eval loss are logged in separate records
    steps_map = {}
    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        step = int(step)
        if step not in steps_map:
            steps_map[step] = {
                "step": step,
                "epoch": entry.get("epoch"),
                "train_loss": entry.get("loss"),
                "val_loss": entry.get("eval_loss"),
                "learning_rate": entry.get("learning_rate"),
                "time_seconds": None,
            }
        else:
            if "loss" in entry and entry["loss"] is not None:
                steps_map[step]["train_loss"] = entry["loss"]
            if "eval_loss" in entry and entry["eval_loss"] is not None:
                steps_map[step]["val_loss"] = entry["eval_loss"]
            if "learning_rate" in entry and entry["learning_rate"] is not None:
                steps_map[step]["learning_rate"] = entry["learning_rate"]
            if "epoch" in entry and entry["epoch"] is not None:
                steps_map[step]["epoch"] = entry["epoch"]

    for s in sorted(steps_map.keys()):
        rec = steps_map[s]
        # Only add point if at least one metric is present
        if rec["train_loss"] is not None or rec["val_loss"] is not None:
            pt = TrajectoryPoint(
                step=rec["step"],
                epoch=float(rec["epoch"]) if rec["epoch"] is not None else None,
                train_loss=float(rec["train_loss"]) if rec["train_loss"] is not None else None,
                val_loss=float(rec["val_loss"]) if rec["val_loss"] is not None else None,
                learning_rate=float(rec["learning_rate"]) if rec["learning_rate"] is not None else None,
            )
            traj.add_point(pt)

    return traj


def load_wandb_history(file_path: Union[str, Path]) -> Trajectory:
    """
    Parses a Weights & Biases history export (CSV format) into a Thumb-AI Trajectory.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"WandB export file not found: {path}")

    traj = Trajectory()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Map standard WandB column variations
            step_val = row.get("_step") or row.get("Step") or row.get("global_step") or row.get("step")
            if not step_val:
                continue
            step = int(step_val)

            train_loss = row.get("train/loss") or row.get("train_loss") or row.get("loss")
            val_loss = row.get("val/loss") or row.get("val_loss") or row.get("eval_loss")
            runtime = row.get("_runtime") or row.get("runtime") or row.get("time_seconds")
            lr = row.get("lr") or row.get("learning_rate") or row.get("train/learning_rate")

            pt = TrajectoryPoint(
                step=step,
                train_loss=float(train_loss) if train_loss else None,
                val_loss=float(val_loss) if val_loss else None,
                time_seconds=float(runtime) if runtime else None,
                learning_rate=float(lr) if lr else None,
            )
            traj.add_point(pt)

    return traj


def load_jsonl(file_path: Union[str, Path]) -> Trajectory:
    """
    Parses newline-delimited JSON (JSONL) training logs (e.g., PyTorch, DeepSpeed,
    Megatron-LM, Lightning, or custom training scripts) into a Trajectory.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSONL log file not found: {path}")

    traj = Trajectory()
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            step = entry.get("step") or entry.get("global_step") or entry.get("iteration") or (idx + 1)
            train_loss = entry.get("train_loss") if entry.get("train_loss") is not None else entry.get("loss")
            val_loss = entry.get("val_loss") if entry.get("val_loss") is not None else entry.get("eval_loss")
            lr = entry.get("learning_rate") if entry.get("learning_rate") is not None else entry.get("lr")
            t_sec = entry.get("time_seconds") if entry.get("time_seconds") is not None else entry.get("elapsed")
            epoch = entry.get("epoch")

            if train_loss is None and val_loss is None:
                continue

            traj.add_point(
                TrajectoryPoint(
                    step=int(step),
                    epoch=float(epoch) if epoch is not None else None,
                    train_loss=float(train_loss) if train_loss is not None else None,
                    val_loss=float(val_loss) if val_loss is not None else None,
                    learning_rate=float(lr) if lr is not None else None,
                    time_seconds=float(t_sec) if t_sec is not None else None,
                )
            )
    return traj


def load_auto(file_path: Union[str, Path]) -> Trajectory:
    """
    Auto-detects log format (Thumb-AI CSV/JSON, HuggingFace trainer_state.json,
    Weights & Biases CSV, or JSONL) and returns a unified Trajectory.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training log file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return load_jsonl(path)

    if suffix == ".csv":
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline()
        if "_step" in header or "train/loss" in header or "_runtime" in header:
            return load_wandb_history(path)
        return Trajectory.from_csv(path)

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "log_history" in data:
            return load_hf_trainer_state(path)
        return Trajectory.from_json(path)

    # Fallback: try JSONL then CSV
    try:
        return load_jsonl(path)
    except Exception:
        return Trajectory.from_csv(path)
