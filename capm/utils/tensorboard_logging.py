"""Small TensorBoard helpers shared by training scripts."""

from __future__ import annotations

import json
import os
from collections import Counter
from numbers import Number
from pathlib import Path
from typing import Any


def create_summary_writer(log_dir: str):
    """Create a SummaryWriter if TensorBoard is installed."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:
        print(f"[tensorboard] disabled: {exc}")
        return None

    os.makedirs(log_dir, exist_ok=True)
    return SummaryWriter(log_dir=log_dir)


def add_history_record(writer: Any, record: dict, prefix: str = "history") -> None:
    """Write numeric fields from one history record as TensorBoard scalars."""
    if writer is None:
        return

    step = int(record.get("iter", record.get("epoch", 0)))
    for key, value in record.items():
        if key in {"iter", "epoch", "views"}:
            continue
        if isinstance(value, Number):
            writer.add_scalar(f"{prefix}/{key}", float(value), step)

    views = record.get("views")
    if isinstance(views, list):
        for view_name, count in Counter(str(view) for view in views).items():
            writer.add_scalar(f"{prefix}/views/{view_name}", count, step)


def write_history_file(
    history_path: str | Path,
    log_dir: str | Path | None = None,
    prefix: str = "history",
) -> int:
    """Convert a history.json list into TensorBoard event files."""
    history_file = Path(history_path)
    with history_file.open(encoding="utf-8") as file:
        history = json.load(file)
    if not isinstance(history, list):
        raise ValueError(f"expected list in {history_file}")

    event_dir = Path(log_dir) if log_dir is not None else history_file.parent / "tensorboard"
    writer = create_summary_writer(str(event_dir))
    for record in history:
        if isinstance(record, dict):
            add_history_record(writer, record, prefix=prefix)
    if writer is not None:
        writer.flush()
        writer.close()
    return len(history)
