"""
Mealpy-based meta-heuristic optimizers on the **same particle** as EGSO (continuous
``[0,1]^{9+n_features}``) using :func:`research_pipeline.egso_optimizer.compute_fitness`.

Used for fair comparison baselines (PSO, GWO, WOA, SSA, HHO) per the HSoMLSDP extension.
"""

from __future__ import annotations

from typing import Tuple, Type

import numpy as np

from research_pipeline.egso_optimizer import compute_fitness, _dimension

_MEALPY_CLASSES: dict[str, Type] | None = None


def _load_mealpy_classes() -> dict[str, Type] | None:
    """Lazy-import mealpy (optional dependency)."""
    global _MEALPY_CLASSES
    if _MEALPY_CLASSES is not None:
        return _MEALPY_CLASSES
    try:
        from mealpy.swarm_based.PSO import OriginalPSO
        from mealpy.swarm_based.GWO import OriginalGWO
        from mealpy.swarm_based.WOA import OriginalWOA
        from mealpy.swarm_based.SSA import OriginalSSA
        from mealpy.swarm_based.HHO import OriginalHHO

        _MEALPY_CLASSES = {
            "PSO": OriginalPSO,
            "GWO": OriginalGWO,
            "WOA": OriginalWOA,
            "SSA": OriginalSSA,
            "HHO": OriginalHHO,
        }
    except ImportError:
        _MEALPY_CLASSES = {}
    return _MEALPY_CLASSES


def mealpy_available() -> bool:
    """Return True if ``mealpy`` and optimizer classes import successfully."""
    cls = _load_mealpy_classes()
    return bool(cls)


def run_mealpy_on_fitness(
    algorithm: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    *,
    epoch: int,
    pop_size: int,
    seed: int,
    multi_objective: bool,
    fitness_weights: tuple[float, float, float, float],
    xgb_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, float, int]:
    """
    Run a mealpy swarm to maximize ``compute_fitness`` (same as EGSO inner loop).

    Args:
        algorithm: One of ``PSO``, ``GWO``, ``WOA``, ``SSA``, ``HHO``.
        X_train, y_train, X_val, y_val: Inner-train / inner-val arrays (scaled / balanced as EGSO).
        n_features: Number of feature columns.
        epoch: Outer iterations (epochs).
        pop_size: Population size.
        seed: RNG seed forwarded to mealpy ``solve(..., seed=...)``.
        multi_objective: Passed to ``compute_fitness``.
        fitness_weights: Passed to ``compute_fitness``.
        xgb_only: If True, only tune XGBoost (same flag as EGSO).

    Returns:
        ``(best_position, best_mask, best_fitness, convergence_iteration)`` where
        ``convergence_iteration`` is 0 (mealpy does not expose EGSO-style trace here).
    """
    from mealpy.utils.space import FloatVar

    classes = _load_mealpy_classes()
    if not classes:
        raise ImportError("mealpy is not installed; pip install mealpy")

    algo = str(algorithm).strip().upper()
    OptClass = classes.get(algo)
    if OptClass is None:
        raise ValueError(f"Unknown mealpy algorithm: {algorithm!r}")

    dim = int(_dimension(n_features))
    lb, ub = [0.0] * dim, [1.0] * dim

    def obj_func(solution: np.ndarray) -> float:
        pos = np.asarray(solution, dtype=float).ravel()
        fit, _, _, mask = compute_fitness(
            pos,
            X_train,
            y_train,
            X_val,
            y_val,
            n_features,
            random_state=int(seed),
            multi_objective=bool(multi_objective),
            fitness_weights=tuple(float(x) for x in fitness_weights),
            xgb_only=bool(xgb_only),
        )
        return float(-fit)

    problem = {
        "obj_func": obj_func,
        "bounds": FloatVar(lb=lb, ub=ub),
        "minmax": "min",
    }
    model = OptClass(epoch=int(epoch), pop_size=int(pop_size))
    best = model.solve(problem, seed=int(seed))
    pos = np.asarray(best.solution, dtype=float).ravel()
    fit, _, _, mask = compute_fitness(
        pos,
        X_train,
        y_train,
        X_val,
        y_val,
        n_features,
        random_state=int(seed),
        multi_objective=bool(multi_objective),
        fitness_weights=tuple(float(x) for x in fitness_weights),
        xgb_only=bool(xgb_only),
    )
    return pos, mask, float(fit), 0


def list_mealpy_algorithm_keys() -> tuple[str, ...]:
    """Return supported mealpy baseline keys (empty if mealpy missing)."""
    cls = _load_mealpy_classes()
    return tuple(cls.keys()) if cls else ()
