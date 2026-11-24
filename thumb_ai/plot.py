"""
ANSI and Unicode terminal visualization for training trajectories and scaling curves.
"""

from __future__ import annotations

import math
from typing import List, Sequence
import numpy as np


def sparkline(values: Sequence[float]) -> str:
    """Generate a compact Unicode sparkline from a series of values."""
    if not values:
        return ""
    bars = " ▂▃▄▅▆▇█"
    min_v = min(values)
    max_v = max(values)
    rng = max_v - min_v
    if rng <= 1e-9:
        return bars[3] * len(values)

    return "".join(bars[min(int(((v - min_v) / rng) * (len(bars) - 1)), len(bars) - 1)] for v in values)


def render_ascii_chart(
    steps: Sequence[int | float],
    values: Sequence[float],
    projected_steps: Sequence[int | float] = (),
    projected_values: Sequence[float] = (),
    width: int = 60,
    height: int = 14,
    title: str = "Training Trajectory",
) -> str:
    """
    Renders a 2D ASCII chart with axis labels and projected scaling curve.
    """
    if len(steps) == 0:
        return "(empty trajectory)"

    all_steps = list(steps) + list(projected_steps)
    all_vals = list(values) + list(projected_values)

    min_x = min(all_steps)
    max_x = max(all_steps)
    min_y = min(all_vals)
    max_y = max(all_vals)
    y_range = max(max_y - min_y, 1e-6)
    x_range = max(max_x - min_x, 1.0)

    # Grid buffer
    grid = [[" " for _ in range(width)] for _ in range(height)]

    # Plot historical points
    for s, v in zip(steps, values):
        gx = int(((s - min_x) / x_range) * (width - 1))
        gy = int((1.0 - (v - min_y) / y_range) * (height - 1))
        gx = max(0, min(gx, width - 1))
        gy = max(0, min(gy, height - 1))
        grid[gy][gx] = "\033[92m●\033[0m"

    # Plot projected points
    for s, v in zip(projected_steps, projected_values):
        gx = int(((s - min_x) / x_range) * (width - 1))
        gy = int((1.0 - (v - min_y) / y_range) * (height - 1))
        gx = max(0, min(gx, width - 1))
        gy = max(0, min(gy, height - 1))
        if grid[gy][gx] == " ":
            grid[gy][gx] = "\033[94m┄\033[0m"

    lines = []
    lines.append(f"  \033[1m{title}\033[0m (● Historical, \033[94m┄\033[0m Projected)")
    lines.append(f"  {'─' * (width + 12)}")

    for row_idx in range(height):
        # Y axis label on top, middle, and bottom rows
        if row_idx == 0:
            label = f"{max_y:7.3f} │ "
        elif row_idx == height // 2:
            mid_val = min_y + y_range / 2.0
            label = f"{mid_val:7.3f} │ "
        elif row_idx == height - 1:
            label = f"{min_y:7.3f} │ "
        else:
            label = "        │ "

        row_str = "".join(grid[row_idx])
        lines.append(label + row_str)

    lines.append(f"        └{'─' * width}")
    lines.append(f"         {int(min_x):<8}" + " " * (width - 24) + f"Step {int(max_x):>8}")

    return "\n".join(lines)
