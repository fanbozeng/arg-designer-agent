"""Dataset grouping and splitting utilities (TaskId-grouped zero-leakage splits)."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence, Tuple


def group_split_by_task_id(
    items: Sequence[Dict[str, Any]],
    val_ratio: float = 0.2,
    seed: int = 42,
    task_id_key: str = "task_id",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split items into (train, val) strictly grouped by TaskId so no task leaks across splits."""
    unique_ids = sorted({item[task_id_key] for item in items})
    rng = random.Random(seed)
    rng.shuffle(unique_ids)
    n_val = max(1, int(round(len(unique_ids) * val_ratio))) if len(unique_ids) > 1 else 0
    val_ids = set(unique_ids[:n_val])
    train_items = [it for it in items if it[task_id_key] not in val_ids]
    val_items = [it for it in items if it[task_id_key] in val_ids]
    return train_items, val_items
