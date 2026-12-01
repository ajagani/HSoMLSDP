"""
Log training time per dataset and model; save to outputs/logs/training_time_results.csv.
"""

import os
import time
import csv


def get_log_path(base_dir: str = None) -> str:
    """Return path to training_time_results.csv under outputs/logs."""
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "logs")
    return os.path.join(base_dir, "training_time_results.csv")


def log_training_time(
    dataset_name: str,
    model_name: str,
    training_time_seconds: float,
    base_dir: str = None,
    append: bool = True,
):
    """
    Log one row: dataset_name, model_name, training_time.
    If append=True, append to CSV; else overwrite (and write header).
    """
    path = get_log_path(base_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.isfile(path)
    mode = "a" if append and file_exists else "w"
    with open(path, mode, newline="") as f:
        w = csv.writer(f)
        if mode == "w" or not file_exists:
            w.writerow(["dataset_name", "model_name", "training_time"])
        w.writerow([dataset_name, model_name, training_time_seconds])


def time_training(dataset_name: str, model_name: str, train_fn, *args, **kwargs):
    """
    Run train_fn(*args, **kwargs), measure time, log it, return (result, time_seconds).
    """
    t0 = time.perf_counter()
    result = train_fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    log_training_time(dataset_name, model_name, round(elapsed, 4))
    return result, elapsed
