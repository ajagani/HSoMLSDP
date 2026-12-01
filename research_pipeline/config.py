"""
Central experiment configuration and global seeding for reproducible research runs.
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
from dataclasses import dataclass, asdict
from datetime import datetime, timezone


@dataclass
class ExperimentConfig:
    """Single source of truth for paper-grade EGSO / pipeline experiments."""

    random_state: int = 42
    n_particles: int = 100
    max_iter: int = 100
    n_runs: int = 30
    n_folds: int = 10
    Cmax: float = 1.0
    Cmin: float = 1e-5
    gr: float = 0.9
    gr_ag_init: float = 0.5
    theta_levy: float = 1.5
    lambda_interp: float = 0.15
    imbalance_strategy: str = "auto"  # smotetomek | adasyn | borderline | none | class_weight | auto
    fitness_weights: tuple[float, ...] = (0.40, 0.30, 0.20, 0.10)  # F1, MCC, (1-FPR), feature_efficiency
    multi_objective_fitness: bool = False
    use_sinusoidal_c: bool = False
    benchmark_max_iter: int = 200
    benchmark_dim: int = 30

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: str | None = None) -> str:
        """Write config JSON under outputs/logs/. Returns absolute path."""
        root = os.path.join(os.path.dirname(__file__), "..", "outputs", "logs")
        os.makedirs(root, exist_ok=True)
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = path or os.path.join(root, f"experiment_config_{ts}.json")
        path = os.path.abspath(path)
        with open(path, "w") as f:
            f.write(self.to_json())
        return path


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, Torch (if installed), and hash seed."""
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass
