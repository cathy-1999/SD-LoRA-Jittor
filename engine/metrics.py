from typing import Dict, List, Tuple

import numpy as np


def compute_accuracy_dict(
    preds: np.ndarray, targets: np.ndarray, increment_ranges: List[Tuple[int, int]]
) -> Dict[str, float]:
    """Compute overall top-1 and per-task grouped accuracy (percentages, 2 decimals)."""
    assert preds.shape == targets.shape
    overall = float(np.mean(preds == targets) * 100.0)
    grouped: Dict[str, float] = {"total": round(overall, 2)}
    for start, end in increment_ranges:
        mask = (targets >= start) & (targets < end)
        key = f"{start:02d}-{end - 1:02d}"
        if np.any(mask):
            grouped[key] = round(float(np.mean(preds[mask] == targets[mask]) * 100.0), 2)
        else:
            grouped[key] = 0.0
    return grouped


def compute_cl_metrics(task_acc_history: List[List[float]]) -> Dict[str, float]:
    """Compute Last Top-1, Average Top-1, and Forgetting from stage accuracy history.

    `task_acc_history[t]` holds per-task accuracies [acc_task_0, ..., acc_task_t]
    evaluated after completing task `t`. Uses numerical task ordering (fixes the
    lexicographical `sorted(cnn_keys)` bug in official `trainer.py:114`).
    """
    n_tasks = len(task_acc_history)
    acc_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    for stage, row in enumerate(task_acc_history):
        for task_idx, acc in enumerate(row):
            acc_matrix[task_idx, stage] = acc

    last_accs = acc_matrix[:, -1]
    last_top1 = float(np.mean(last_accs))

    stage_totals = [float(np.mean(row)) for row in task_acc_history]
    avg_top1 = float(np.mean(stage_totals))

    if n_tasks <= 1:
        forgetting = 0.0
    else:
        forgetting = float(np.mean(np.max(acc_matrix, axis=1)[: n_tasks - 1] - acc_matrix[: n_tasks - 1, -1]))

    return {
        "last_top1": round(last_top1, 2),
        "avg_top1": round(avg_top1, 3),
        "forgetting": round(forgetting, 2),
    }
