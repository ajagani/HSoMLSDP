"""
Optional RL-style controller for dynamic multi-objective fitness weights (w1..w4).

This module is a **stub** for the IEEE extension item: adjust ``w1..w4`` from
swarm state (diversity, iteration ratio, best fitness). It is **not** wired into
``egso_optimizer`` by default to avoid hidden non-reproducible behaviour.

To experiment: subclass ``RLWeightController`` and pass updated weights into
``LFGOA_ABC(..., fitness_weights=...)`` each outer iteration from your training loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class RLWeightController:
    """
    Placeholder policy: keeps weights fixed.

    Attributes:
        weights: Current ``(w1, w2, w3, w4)`` for F1, MCC, (1-FPR), feature ratio terms.
        step: Perturbation size when a real policy is implemented (default ``0.05``).
    """

    weights: Tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10)
    step: float = 0.05

    def observe_and_update(
        self,
        *,
        diversity: float,
        iter_ratio: float,
        best_fitness: float,
        recent_f1_delta: float,
    ) -> Tuple[float, float, float, float]:
        """
        Args:
            diversity: Mean pairwise distance (or similar) in current population.
            iter_ratio: Current iteration / max iterations in ``[0, 1]``.
            best_fitness: Best validation fitness seen so far.
            recent_f1_delta: Change in validation F1 over the last few iterations.

        Returns:
            Updated ``(w1, w2, w3, w4)`` (non-negative, renormalized to sum to 1).
        """
        _ = (diversity, iter_ratio, best_fitness, recent_f1_delta)
        return self._normalize(self.weights)

    @staticmethod
    def _normalize(w: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        s = sum(max(0.0, float(x)) for x in w) or 1.0
        return tuple(max(0.0, float(x)) / s for x in w)
