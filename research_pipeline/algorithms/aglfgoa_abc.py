"""
Anti-Gravity Levy Flight GOA + ABC (AGLFGOA-ABC).

Repulsion term reduces premature convergence on hard defect datasets.
"""

from __future__ import annotations

import numpy as np

from ..egso_optimizer import (
    compute_fitness,
    _dimension,
    _bounds,
    _levy_step,
    population_diversity_pairwise,
    convergence_iteration_at_threshold,
)


def _anti_gravity_total(
    i: int,
    positions: np.ndarray,
    iter_num: int,
    max_iter: int,
    eps: float = 1e-10,
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Sum over j!=i of F_ag(i,j) = -gr_ag(t) * (x_i - x_j) / (||x_i-x_j||^3 + eps),
    with gr_ag(t) = 0.5 * (1 - t/itermax). Clipped per dimension to [-2, 2].
    """
    n, dim = positions.shape
    gr_ag = float(strength) * 0.5 * (1.0 - float(iter_num) / max(1, int(max_iter)))
    xi = positions[i]
    F = np.zeros(dim, dtype=float)
    for j in range(n):
        if j == i:
            continue
        xj = positions[j]
        diff = xi - xj
        dist = float(np.linalg.norm(diff)) + eps
        F += -gr_ag * diff / (dist**3 + eps)
    return np.clip(F, -2.0, 2.0)


class AGLFGOA_ABC:
    """
    AGLFGOA-ABC: Levy flight GOA with anti-gravity repulsion + ABC local search.
    Compatible optimize() signature with LFGOA_ABC / main_pipeline.
    """

    def __init__(
        self,
        n_particles: int,
        n_features: int,
        max_iter: int = 100,
        epsilon: float = 0.1,
        c_max: float = 1.0,
        c_min: float = 1e-5,
        random_state: int = 42,
        w_max: float = 0.9,
        w_min: float = 0.4,
        multi_objective: bool = False,
        fitness_weights: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
        egso_weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
        use_shap: bool = True,
        log_dir: str | None = None,
        dataset_name: str = "",
        fold_idx: int = 0,
        anti_gravity_scale: float = 1.0,
        **kwargs,
    ):
        self.n_particles = int(n_particles)
        self.dim = _dimension(n_features)
        self.n_features = int(n_features)
        self.max_iter = int(max_iter)
        self.epsilon = float(epsilon)
        self.c_max = float(c_max)
        self.c_min = float(c_min)
        self.w_max = float(w_max)
        self.w_min = float(w_min)
        self.multi_objective = bool(multi_objective)
        self.fitness_weights = fitness_weights
        self.egso_weights = tuple(float(x) for x in egso_weights)
        self.use_shap = bool(use_shap)
        self.log_dir = log_dir
        self.dataset_name = dataset_name
        self.fold_idx = int(fold_idx)
        self.anti_gravity_scale = float(anti_gravity_scale)
        self.rng = np.random.RandomState(random_state)
        self.lb, self.ub = _bounds(n_features)

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        lambda_interp: float = 0.15,
        xgb_only: bool = False,
    ):
        from ..egso_optimizer import _write_swarm_run_logs

        conv_hist: list[float] = []
        div_hist: list[float] = []
        positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        fitness = np.zeros(self.n_particles)
        models = [None] * self.n_particles
        masks = [None] * self.n_particles
        for p in range(self.n_particles):
            fitness[p], _, models[p], masks[p] = compute_fitness(
                positions[p],
                X_train,
                y_train,
                X_val,
                y_val,
                self.n_features,
                lambda_interp,
                self.rng.randint(0, 2**31),
                xgb_only=xgb_only,
                multi_objective=self.multi_objective,
                fitness_weights=self.fitness_weights,
                egso_weights=self.egso_weights,
                use_shap=self.use_shap,
            )
        best_idx = int(np.argmax(fitness))
        best_pos = positions[best_idx].copy()
        best_fit = float(fitness[best_idx])
        best_model = models[best_idx]
        best_mask = masks[best_idx]
        conv_hist.append(float(best_fit))
        div_hist.append(float(population_diversity_pairwise(positions)))

        for it in range(self.max_iter - 1):
            c_lin = self.c_max - (self.c_max - self.c_min) * (it / max(1, self.max_iter))
            c_osc = self.c_max * 0.5 * (1.0 + np.cos(np.pi * it / max(1, self.max_iter)))
            C = 0.6 * c_lin + 0.4 * c_osc
            inertia_w = self.w_max - (self.w_max - self.w_min) * (it / max(1, self.max_iter))
            for i in range(self.n_particles):
                S = np.zeros(self.dim)
                for j in range(self.n_particles):
                    if i == j:
                        continue
                    d = np.abs(positions[j] - positions[i]) + 1e-10
                    s_ij = C * ((self.ub - self.lb) * 0.5 + 0.5 - positions[i]) / (d + 1e-10)
                    S += s_ij
                F_ag = _anti_gravity_total(
                    i, positions, it, self.max_iter, strength=self.anti_gravity_scale
                )
                bracket = S + F_ag
                levy = _levy_step(self.dim, 0.1, self.rng.randint(0, 2**31))
                disp = levy * C * bracket + (best_pos - positions[i])
                disp = disp * inertia_w
                if np.linalg.norm(disp) < self.epsilon:
                    disp = _levy_step(self.dim, 0.1, self.rng.randint(0, 2**31))
                new_pos = np.clip(positions[i] + disp * (self.ub - self.lb) * 0.1, self.lb, self.ub)
                jj = self.rng.randint(0, self.dim)
                phi = self.rng.uniform(-1, 1)
                peer = self.rng.randint(0, self.n_particles)
                new_pos[jj] = np.clip(
                    positions[i][jj] + phi * (positions[i][jj] - positions[peer][jj]),
                    self.lb[jj],
                    self.ub[jj],
                )
                f, _, m, mask = compute_fitness(
                    new_pos,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    self.n_features,
                    lambda_interp,
                    self.rng.randint(0, 2**31),
                    xgb_only=xgb_only,
                    multi_objective=self.multi_objective,
                    fitness_weights=self.fitness_weights,
                    egso_weights=self.egso_weights,
                    use_shap=self.use_shap,
                )
                if f >= fitness[i]:
                    positions[i] = new_pos
                    fitness[i] = f
                    models[i] = m
                    masks[i] = mask
                if fitness[i] >= best_fit:
                    best_fit = float(fitness[i])
                    best_pos = positions[i].copy()
                    best_model = models[i]
                    best_mask = masks[i]
            conv_hist.append(float(best_fit))
            div_hist.append(float(population_diversity_pairwise(positions)))
        _write_swarm_run_logs(self.log_dir, self.dataset_name, self.fold_idx, "AGLFGOA_ABC", conv_hist, div_hist)
        conv_it = int(convergence_iteration_at_threshold(conv_hist, maximize=True, fraction=0.95))
        return best_pos, best_fit, best_model, best_mask, conv_it
