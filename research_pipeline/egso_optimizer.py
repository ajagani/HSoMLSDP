"""
EGSO: Explainability-Guided Swarm Optimization.

Full fitness formula: F = α·ACC + β·MCC + γ·AUC + λ·Σ(w_i·f_i)
where w_i = |SHAP_i| / Σ|SHAP_j|, with parameters usually α=0.4, β=0.3, γ=0.3, λ=0.15.

Particle = hyperparameters (RF, XGB, DT) + binary feature mask.
Variants compared in paper:
- Standalone ABC, Standalone GOA
- LFGOA_ABC (Levy flight + ABC)
- GFGOA_ABC (Gravitational force + ABC)

Swarm iterations use synchronous updates: every candidate in an iteration is
generated from the same position snapshot, evaluated (optionally in parallel),
then accepted greedily. Evaluations are memoised on the decoded
``(hyperparameters, feature mask)`` pair, which duplicates heavily near
convergence.
"""

import hashlib
import traceback

import numpy as np

# Default search space bounds (for encoding/decoding)
RF_BOUNDS = {"n_estimators": (50, 300), "max_depth": (3, 20), "min_samples_split": (2, 10)}
XGB_BOUNDS = {"n_estimators": (50, 300), "max_depth": (3, 12), "learning_rate": (0.01, 0.30), "subsample": (0.6, 1.0)}
DT_BOUNDS = {"max_depth": (3, 20), "min_samples_leaf": (1, 10)}
LAMBDA_INTERP = 0.15

# RF(3) + XGB(4) + DT(2); the stacking ensemble has exactly these three base learners.
N_HYPERPARAM_DIMS = len(RF_BOUNDS) + len(XGB_BOUNDS) + len(DT_BOUNDS)

# Search-time defaults (final refits use cv=5 and the full training partition).
SEARCH_CV = 3
FINAL_CV = 5
SHAP_MAX_ROWS = 64


def population_diversity_pairwise(positions: np.ndarray) -> float:
    """
    Mean pairwise Euclidean distance between swarm particles (search-space diversity).

    Args:
        positions: Array of shape ``(n_particles, dim)``.

    Returns:
        Average distance over all unordered pairs.
    """
    n = int(positions.shape[0])
    if n < 2:
        return 0.0
    dsum = 0.0
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            dsum += float(np.linalg.norm(positions[i] - positions[j]))
            cnt += 1
    return dsum / max(cnt, 1)


def convergence_iteration_at_threshold(
    best_fitness_history: list[float],
    *,
    maximize: bool = True,
    fraction: float = 0.95,
) -> int:
    """
    First iteration index where best-so-far is within ``fraction`` of the final value.

    For maximization: first ``i`` with ``history[i] >= final - (1-fraction)*|final|``.

    Args:
        best_fitness_history: Monotone trace of best fitness (non-decreasing if maximize).
        maximize: If True, higher fitness is better.
        fraction: Target closeness to final best (0.95 = within 5% of final).

    Returns:
        Iteration index (0-based); ``len(history)-1`` if never reached.
    """
    if not best_fitness_history:
        return 0
    h = [float(x) for x in best_fitness_history]
    final = h[-1]
    if maximize:
        thr = final - (1.0 - float(fraction)) * (abs(final) + 1e-12)
        for i, v in enumerate(h):
            if v >= thr:
                return int(i)
    else:
        thr = final + (1.0 - float(fraction)) * (abs(final) + 1e-12)
        for i, v in enumerate(h):
            if v <= thr:
                return int(i)
    return int(len(h) - 1)


def _write_swarm_run_logs(
    log_dir: str | None,
    dataset_name: str,
    fold_idx: int,
    algo_name: str,
    conv_hist: list[float],
    div_hist: list[float],
) -> None:
    """Write convergence and diversity traces for paper figures."""
    if not log_dir:
        return
    import csv
    import os

    os.makedirs(log_dir, exist_ok=True)
    safe_ds = (dataset_name or "NA").replace("/", "_")
    base = f"{algo_name}_{safe_ds}_fold{int(fold_idx)}"
    conv_path = os.path.join(log_dir, f"convergence_{base}.csv")
    with open(conv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "fitness"])
        for i, v in enumerate(conv_hist):
            w.writerow([i, v])
    div_path = os.path.join(log_dir, f"diversity_{base}.csv")
    with open(div_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "diversity"])
        for i, v in enumerate(div_hist):
            w.writerow([i, v])


def _decode_particle(position: np.ndarray, n_features: int, random_state: int = 42):
    """Decode a continuous position into RF/XGB/DT params and a binary feature mask."""
    rng = np.random.RandomState(random_state)
    i = 0
    rf = {}
    for k, (lo, hi) in RF_BOUNDS.items():
        rf[k] = int(np.clip(lo + (hi - lo) * position[i], lo, hi))
        i += 1
    xgb = {}
    for k, (lo, hi) in XGB_BOUNDS.items():
        if k in ("learning_rate", "subsample"):
            xgb[k] = float(np.clip(lo + (hi - lo) * position[i], lo, hi))
        else:
            xgb[k] = int(np.clip(lo + (hi - lo) * position[i], lo, hi))
        i += 1
    dt = {}
    for k, (lo, hi) in DT_BOUNDS.items():
        dt[k] = int(np.clip(lo + (hi - lo) * position[i], lo, hi))
        i += 1
    # Remaining dimensions: feature mask (threshold -> 0/1)
    mask = (position[i : i + n_features] > 0.5).astype(int)
    if mask.sum() == 0:
        mask[rng.randint(0, n_features)] = 1
    return {"rf": rf, "xgb": xgb, "dt": dt}, mask


def decode_particle(position: np.ndarray, n_features: int, random_state: int = 42):
    """
    Public wrapper for decoding a particle into params + feature mask.
    """
    return _decode_particle(position=position, n_features=n_features, random_state=random_state)


def _dimension(n_features: int) -> int:
    """
    Total particle dimension:
      - RF (3) + XGB (4) + DT (2) = 9
      - plus ``n_features`` (binary mask)
    """
    return N_HYPERPARAM_DIMS + n_features


def _bounds(n_features: int):
    """Lower and upper bounds for each dimension (all [0,1] for normalized)."""
    d = _dimension(n_features)
    return np.zeros(d), np.ones(d)


def fitness_cache_key(position: np.ndarray, n_features: int) -> str:
    """
    Stable hash of the *decoded* particle so duplicates skip re-training.

    Two positions that decode to the same hyperparameters and feature mask
    produce identical fitness, which happens often once a swarm converges.
    """
    params, mask = _decode_particle(np.asarray(position, dtype=float), n_features, random_state=0)
    payload = repr(
        (
            sorted(params["rf"].items()),
            sorted((k, round(float(v), 6)) for k, v in params["xgb"].items()),
            sorted(params["dt"].items()),
            mask.astype(np.int8).tobytes(),
        )
    ).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def evaluate_position(
    position: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    lambda_interp: float = 0.15,
    random_state: int = 42,
    shap_sample: int = SHAP_MAX_ROWS,
    xgb_only: bool = False,
    multi_objective: bool = False,
    fitness_weights: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
    *,
    egso_weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    use_shap: bool = True,
    cv: int = SEARCH_CV,
    model_n_jobs: int = 1,
    return_model: bool = True,
) -> dict:
    """
    Evaluate one particle and return a result record.

    Steps: decode -> apply mask -> train stacking (or single XGB) on the training
    partition -> score on the validation partition -> SHAP on the validation rows
    -> combine into the EGSO fitness.

    Fitness (paper-aligned):
      ``F = α·ACC + β·MCC + γ·AUC + λ·Σ(w_i·f_i)`` with ``w_i`` the normalised
      mean-|SHAP| weights over the *selected* features and ``f_i = w_i``, so the
      explainability term is the Herfindahl concentration ``Σ w_i²``. It equals
      ``1/|S|`` under uniform attributions and rises towards 1 as the model's
      evidence concentrates, rewarding both compact masks and focused reasoning.
      Setting ``use_shap=False`` substitutes uniform weights, which is the ablation
      that separates "compactness helps" from "SHAP attributions help".

    Args:
        cv: OOF folds for the stacking meta-features. Search uses 3, final refits 5.
        model_n_jobs: Threads per base learner. Keep at 1 when particles run in
            parallel, otherwise the process pool oversubscribes the CPU.
        return_model: When False the fitted model is dropped, which makes the
            record cheap to ship back from a worker process.

    Returns:
        Dict with keys ``fitness``, ``accuracy``, ``model``, ``mask``, ``error``.
    """
    from .ensemble_model import train_stacking_ensemble, predict_ensemble, predict_proba_ensemble
    from .explainability import shap_global_and_values
    from sklearn.metrics import accuracy_score
    from xgboost import XGBClassifier

    failed = {"fitness": 0.0, "accuracy": 0.0, "model": None, "mask": None, "error": None}
    try:
        params, mask = _decode_particle(position, n_features, random_state)
        if X_train.shape[1] != n_features:
            raise ValueError(f"X_train has {X_train.shape[1]} columns but n_features={n_features}")
        idx = np.where(mask > 0)[0]
        X_tr = X_train[:, idx]
        X_va = X_val[:, idx]
        if xgb_only:
            model = XGBClassifier(
                random_state=random_state,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
                n_jobs=int(model_n_jobs),
                **params["xgb"],
            )
            model.fit(X_tr, y_train)
        else:
            base_params = {
                "rf": {**params["rf"], "n_jobs": int(model_n_jobs)},
                "xgb": {**params["xgb"], "n_jobs": int(model_n_jobs)},
                "dt": params["dt"],
            }
            model, _ = train_stacking_ensemble(
                X_tr, y_train, cv=int(cv), random_state=random_state, base_params=base_params
            )
        y_pred = predict_ensemble(model, X_va) if not xgb_only else model.predict(X_va)
        acc = float(accuracy_score(y_val, y_pred))

        y_proba = None
        try:
            y_proba = predict_proba_ensemble(model, X_va) if not xgb_only else model.predict_proba(X_va)
        except Exception:
            y_proba = None

        from .evaluation import compute_all_metrics

        m = compute_all_metrics(y_val, y_pred, y_proba)
        mask_f = mask.astype(float)

        if multi_objective:
            w1, w2, w3, w4 = (float(x) for x in fitness_weights)
            feature_efficiency = 1.0 - (float(mask_f.sum()) / float(max(n_features, 1)))
            f1w = float(m["f1_weighted"])
            mcc = float(m["mcc"])
            fpr = float(m["fpr"])
            fp, fn = m["fp"], m["fn"]
            cost_penalty = float((fn * 10 + fp * 1) / max(len(y_val), 1))
            fitness = (
                w1 * f1w
                + w2 * mcc
                + w3 * (1.0 - fpr)
                + w4 * feature_efficiency
                - 0.1 * cost_penalty
            )
            return {
                "fitness": float(fitness),
                "accuracy": acc,
                "model": model if return_model else None,
                "mask": mask,
                "error": None,
            }

        alpha, beta, gamma = (float(egso_weights[0]), float(egso_weights[1]), float(egso_weights[2]))
        mcc = float(m.get("mcc", 0.0) or 0.0)
        auc = float(m.get("auc_roc", 0.0) or 0.0)

        uniform = np.ones(len(idx), dtype=float) / max(len(idx), 1)
        if use_shap:
            mean_abs, _ = shap_global_and_values(
                model,
                X_va,
                max_samples=min(int(shap_sample), len(X_va)),
                fast=True,
            )
            if mean_abs is not None and len(mean_abs) == len(idx) and float(np.sum(np.abs(mean_abs))) > 0:
                mean_abs = np.abs(np.asarray(mean_abs, dtype=float).ravel())
                w_active = mean_abs / float(mean_abs.sum())
            else:
                w_active = uniform
        else:
            w_active = uniform

        # Attribution concentration: sum_i w_i * f_i with f_i = w_i, i.e. the Herfindahl
        # index of the normalised SHAP weights. It equals 1/|S| when attributions are
        # uniform and approaches 1 when a single metric carries the model's evidence, so
        # the swarm is rewarded both for using fewer metrics and for relying on them
        # unevenly. Weighting by ones instead would collapse to 1/|S| and discard SHAP.
        shap_bonus = float(np.dot(w_active, w_active))
        fitness = float(alpha * acc + beta * mcc + gamma * auc) + float(lambda_interp) * float(shap_bonus)
        return {
            "fitness": float(fitness),
            "accuracy": acc,
            "model": model if return_model else None,
            "mask": mask,
            "error": None,
        }
    except Exception as exc:
        failed["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
        return failed


def compute_fitness(*args, **kwargs):
    """
    Backwards-compatible tuple wrapper around :func:`evaluate_position`.

    Returns:
        ``(fitness, accuracy, model, mask)``.
    """
    rec = evaluate_position(*args, **kwargs)
    if rec["error"]:
        print(f"[EGSO] fitness evaluation failed: {rec['error'].splitlines()[0]}", flush=True)
    return rec["fitness"], rec["accuracy"], rec["model"], rec["mask"]


def _levy_step(dim: int, scale: float = 1.0, random_state: int = 42) -> np.ndarray:
    """Levy flight step (Mantegna algorithm)."""
    rng = np.random.RandomState(random_state)
    u = rng.randn(dim) * scale
    v = np.abs(rng.randn(dim)) * scale
    return u / (np.abs(v) ** (1.0 / 2.0) + 1e-10)


class _SwarmBase:
    """
    Shared evaluation machinery: memoisation, parallel batches, error counting,
    search-time subsampling, and the final cv=5 refit of the winning particle.
    """

    def _init_shared(self, kwargs: dict) -> None:
        self.n_jobs = int(kwargs.get("n_jobs", 1))
        self.search_cv = int(kwargs.get("search_cv", SEARCH_CV))
        self.final_cv = int(kwargs.get("final_cv", FINAL_CV))
        self.search_subsample = kwargs.get("search_subsample", None)
        self.shap_sample = int(kwargs.get("shap_sample", SHAP_MAX_ROWS))
        self._cache: dict[str, tuple[float, np.ndarray]] = {}
        self.n_evaluations = 0
        self.n_cache_hits = 0
        self.n_failed_evaluations = 0

    def _subsample(self, X: np.ndarray, y: np.ndarray, seed: int):
        """Stratified cap on the search-time training partition (large datasets)."""
        cap = self.search_subsample
        if not cap or len(X) <= int(cap):
            return X, y
        from sklearn.model_selection import train_test_split

        X_sub, _, y_sub, _ = train_test_split(
            X, y, train_size=int(cap), random_state=int(seed), stratify=y
        )
        print(f"[EGSO] search subsample: {len(X)} -> {len(X_sub)} training rows", flush=True)
        return X_sub, y_sub

    def _bind_data(self, X_train, y_train, X_val, y_val, lambda_interp, xgb_only, seed):
        X_tr, y_tr = self._subsample(np.asarray(X_train), np.asarray(y_train), seed)
        self._data = (X_tr, y_tr, np.asarray(X_val), np.asarray(y_val))
        self._eval_kw = dict(
            n_features=self.n_features,
            lambda_interp=float(lambda_interp),
            shap_sample=self.shap_sample,
            xgb_only=bool(xgb_only),
            multi_objective=bool(self.multi_objective),
            fitness_weights=tuple(float(x) for x in self.fitness_weights),
            egso_weights=tuple(float(x) for x in self.egso_weights),
            use_shap=bool(self.use_shap),
            cv=self.search_cv,
            model_n_jobs=1 if self.n_jobs > 1 else -1,
        )

    def _evaluate_batch(self, positions: list[np.ndarray]) -> list[tuple[float, np.ndarray]]:
        """
        Evaluate a list of candidate positions, returning ``(fitness, mask)`` per entry.

        Cached duplicates are served without training; the remainder is dispatched
        to a joblib pool when ``n_jobs > 1``.
        """
        X_tr, y_tr, X_va, y_va = self._data
        keys = [fitness_cache_key(p, self.n_features) for p in positions]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        self.n_cache_hits += len(positions) - len(todo)

        if todo:
            seeds = {i: int(self.rng.randint(0, 2**31)) for i in todo}
            jobs = [
                (positions[i], X_tr, y_tr, X_va, y_va, seeds[i])
                for i in todo
            ]
            if self.n_jobs > 1 and len(todo) > 1:
                from joblib import Parallel, delayed

                recs = Parallel(n_jobs=min(self.n_jobs, len(todo)), backend="loky")(
                    delayed(evaluate_position)(
                        pos, xtr, ytr, xva, yva, random_state=seed, return_model=False, **self._eval_kw
                    )
                    for pos, xtr, ytr, xva, yva, seed in jobs
                )
            else:
                recs = [
                    evaluate_position(
                        pos, xtr, ytr, xva, yva, random_state=seed, return_model=False, **self._eval_kw
                    )
                    for pos, xtr, ytr, xva, yva, seed in jobs
                ]
            for i, rec in zip(todo, recs):
                if rec["error"]:
                    self.n_failed_evaluations += 1
                    if self.n_failed_evaluations <= 3:
                        print(
                            f"[EGSO] fitness evaluation failed ({self.n_failed_evaluations}): "
                            f"{rec['error'].splitlines()[0]}",
                            flush=True,
                        )
                self._cache[keys[i]] = (float(rec["fitness"]), rec["mask"])
            self.n_evaluations += len(todo)
        return [self._cache[k] for k in keys]

    def _refit_best(self, best_pos: np.ndarray, xgb_only: bool, lambda_interp: float):
        """Retrain the winning particle at ``final_cv`` on the full training partition."""
        X_tr, y_tr, X_va, y_va = self._data
        kw = dict(self._eval_kw)
        kw["cv"] = self.final_cv
        kw["model_n_jobs"] = -1
        rec = evaluate_position(
            best_pos,
            X_tr,
            y_tr,
            X_va,
            y_va,
            random_state=int(self.random_state),
            return_model=True,
            **kw,
        )
        if rec["error"]:
            print(f"[EGSO] final refit failed: {rec['error'].splitlines()[0]}", flush=True)
        return rec["model"], rec["mask"]

    def _report(self, algo: str) -> None:
        print(
            f"[EGSO] {algo}: {self.n_evaluations} evaluations, "
            f"{self.n_cache_hits} cache hits, {self.n_failed_evaluations} failures",
            flush=True,
        )


class LFGOA_ABC(_SwarmBase):
    """
    Grasshopper movement with Levy flight when displacement < epsilon, then ABC local search.
    """

    def __init__(
        self,
        n_particles: int,
        n_features: int,
        max_iter: int = 20,
        epsilon: float = 0.1,
        c_max: float = 1.0,
        c_min: float = 0.00001,
        random_state: int = 42,
        w_max: float = 0.9,
        w_min: float = 0.4,
        use_sinusoidal_c: bool = False,
        multi_objective: bool = False,
        fitness_weights: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
        log_dir: str | None = None,
        dataset_name: str = "",
        fold_idx: int = 0,
        use_levy: bool = True,
        use_abc: bool = True,
        egso_weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
        use_shap: bool = True,
        **kwargs,
    ):
        self.n_particles = n_particles
        self.dim = _dimension(n_features)
        self.n_features = n_features
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.c_max = c_max
        self.c_min = c_min
        self.w_max = w_max
        self.w_min = w_min
        self.use_sinusoidal_c = use_sinusoidal_c
        self.multi_objective = multi_objective
        self.fitness_weights = fitness_weights
        self.log_dir = log_dir
        self.dataset_name = dataset_name
        self.fold_idx = fold_idx
        self.use_levy = bool(use_levy)
        self.use_abc = bool(use_abc)
        self.egso_weights = tuple(float(x) for x in egso_weights)
        self.use_shap = bool(use_shap)
        self.random_state = int(random_state)
        self.rng = np.random.RandomState(random_state)
        self.lb, self.ub = _bounds(n_features)
        self._init_shared(kwargs)

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        lambda_interp: float = 0.15,
        xgb_only: bool = False,
    ):
        """
        Run LFGOA-ABC and return best position, fitness, model, mask, convergence_iteration.

        Returns:
            Tuple ``(best_pos, best_fit, best_model, best_mask, convergence_iteration)``.
        """
        self._bind_data(X_train, y_train, X_val, y_val, lambda_interp, xgb_only, self.random_state)
        conv_hist: list[float] = []
        div_hist: list[float] = []
        positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        evaluated = self._evaluate_batch([positions[p] for p in range(self.n_particles)])
        fitness = np.array([e[0] for e in evaluated], dtype=float)
        masks = [e[1] for e in evaluated]

        best_idx = int(np.argmax(fitness))
        best_pos = positions[best_idx].copy()
        best_fit = float(fitness[best_idx])
        best_mask = masks[best_idx]
        conv_hist.append(float(best_fit))
        div_hist.append(float(population_diversity_pairwise(positions)))

        for it in range(self.max_iter - 1):
            c_lin = self.c_max - (self.c_max - self.c_min) * (it / max(1, self.max_iter))
            if self.use_sinusoidal_c:
                c_osc = self.c_max * 0.5 * (1.0 + np.cos(np.pi * it / max(1, self.max_iter)))
                c = 0.6 * c_lin + 0.4 * c_osc
            else:
                c = c_lin
            inertia_w = self.w_max - (self.w_max - self.w_min) * (it / max(1, self.max_iter))
            candidates = []
            for i in range(self.n_particles):
                S = np.zeros(self.dim)
                for j in range(self.n_particles):
                    if i == j:
                        continue
                    d = np.abs(positions[j] - positions[i]) + 1e-10
                    s_ij = c * ((self.ub - self.lb) * 0.5 + 0.5 - positions[i]) / (d + 1e-10)
                    S += s_ij
                disp = (c * S + (best_pos - positions[i])) * inertia_w
                if self.use_levy and np.linalg.norm(disp) < self.epsilon:
                    disp = _levy_step(self.dim, 0.1, self.rng.randint(0, 2**31))
                new_pos = np.clip(positions[i] + disp * (self.ub - self.lb) * 0.1, self.lb, self.ub)
                if self.use_abc:
                    j = self.rng.randint(0, self.dim)
                    phi = self.rng.uniform(-1, 1)
                    new_pos[j] = np.clip(
                        positions[i][j]
                        + phi * (positions[i][j] - positions[self.rng.randint(0, self.n_particles)][j]),
                        self.lb[j],
                        self.ub[j],
                    )
                candidates.append(new_pos)

            for i, (f, mask) in enumerate(self._evaluate_batch(candidates)):
                if f >= fitness[i]:
                    positions[i] = candidates[i]
                    fitness[i] = f
                    masks[i] = mask
                if fitness[i] >= best_fit:
                    best_fit = float(fitness[i])
                    best_pos = positions[i].copy()
                    best_mask = masks[i]
            conv_hist.append(float(best_fit))
            div_hist.append(float(population_diversity_pairwise(positions)))

        best_model, refit_mask = self._refit_best(best_pos, xgb_only, lambda_interp)
        if refit_mask is not None:
            best_mask = refit_mask
        _write_swarm_run_logs(self.log_dir, self.dataset_name, self.fold_idx, "LFGOA_ABC", conv_hist, div_hist)
        self._report("LFGOA_ABC")
        conv_it = int(convergence_iteration_at_threshold(conv_hist, maximize=True, fraction=0.95))
        return best_pos, best_fit, best_model, best_mask, conv_it


class GFGOA_ABC(_SwarmBase):
    """
    Grasshopper movement with gravitational force term, then ABC refinement.
    """

    def __init__(
        self,
        n_particles: int,
        n_features: int,
        max_iter: int = 20,
        G0: float = 1.0,
        c_max: float = 1.0,
        c_min: float = 0.00001,
        random_state: int = 42,
        w_max: float = 0.9,
        w_min: float = 0.4,
        use_sinusoidal_c: bool = False,
        multi_objective: bool = False,
        fitness_weights: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
        log_dir: str | None = None,
        dataset_name: str = "",
        fold_idx: int = 0,
        use_abc: bool = True,
        egso_weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
        use_shap: bool = True,
        **kwargs,
    ):
        self.n_particles = n_particles
        self.dim = _dimension(n_features)
        self.n_features = n_features
        self.max_iter = max_iter
        self.G0 = G0
        self.c_max = c_max
        self.c_min = c_min
        self.w_max = w_max
        self.w_min = w_min
        self.use_sinusoidal_c = use_sinusoidal_c
        self.multi_objective = multi_objective
        self.fitness_weights = fitness_weights
        self.log_dir = log_dir
        self.dataset_name = dataset_name
        self.fold_idx = fold_idx
        self.use_abc = bool(use_abc)
        self.egso_weights = tuple(float(x) for x in egso_weights)
        self.use_shap = bool(use_shap)
        self.random_state = int(random_state)
        self.rng = np.random.RandomState(random_state)
        self.lb, self.ub = _bounds(n_features)
        self._init_shared(kwargs)

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        lambda_interp: float = 0.15,
        xgb_only: bool = False,
    ):
        """
        Run GFGOA-ABC and return best position, fitness, model, mask, convergence_iteration.

        Returns:
            Tuple ``(best_pos, best_fit, best_model, best_mask, convergence_iteration)``.
        """
        self._bind_data(X_train, y_train, X_val, y_val, lambda_interp, xgb_only, self.random_state)
        conv_hist: list[float] = []
        div_hist: list[float] = []
        positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        evaluated = self._evaluate_batch([positions[p] for p in range(self.n_particles)])
        fitness = np.array([e[0] for e in evaluated], dtype=float)
        masks = [e[1] for e in evaluated]

        best_idx = int(np.argmax(fitness))
        best_pos = positions[best_idx].copy()
        best_fit = float(fitness[best_idx])
        best_mask = masks[best_idx]
        conv_hist.append(float(best_fit))
        div_hist.append(float(population_diversity_pairwise(positions)))

        for it in range(self.max_iter - 1):
            c_lin = self.c_max - (self.c_max - self.c_min) * (it / max(1, self.max_iter))
            if self.use_sinusoidal_c:
                c_osc = self.c_max * 0.5 * (1.0 + np.cos(np.pi * it / max(1, self.max_iter)))
                c = 0.6 * c_lin + 0.4 * c_osc
            else:
                c = c_lin
            G = self.G0 * np.exp(-0.01 * it)
            inertia_w = self.w_max - (self.w_max - self.w_min) * (it / max(1, self.max_iter))
            candidates = []
            for i in range(self.n_particles):
                S = np.zeros(self.dim)
                for j in range(self.n_particles):
                    if i == j:
                        continue
                    d = np.abs(positions[j] - positions[i]) + 1e-10
                    s_ij = c * ((self.ub - self.lb) * 0.5 + 0.5 - positions[i]) / (d + 1e-10)
                    S += s_ij
                d_best = np.abs(best_pos - positions[i]) + 1e-10
                grav = G * (best_pos - positions[i]) / (d_best + 1e-10)
                disp = (c * S + grav) * inertia_w
                new_pos = np.clip(positions[i] + disp * (self.ub - self.lb) * 0.1, self.lb, self.ub)
                if self.use_abc:
                    j = self.rng.randint(0, self.dim)
                    phi = self.rng.uniform(-1, 1)
                    new_pos[j] = np.clip(
                        positions[i][j]
                        + phi * (positions[i][j] - positions[self.rng.randint(0, self.n_particles)][j]),
                        self.lb[j],
                        self.ub[j],
                    )
                candidates.append(new_pos)

            for i, (f, mask) in enumerate(self._evaluate_batch(candidates)):
                if f >= fitness[i]:
                    positions[i] = candidates[i]
                    fitness[i] = f
                    masks[i] = mask
                if fitness[i] >= best_fit:
                    best_fit = float(fitness[i])
                    best_pos = positions[i].copy()
                    best_mask = masks[i]
            conv_hist.append(float(best_fit))
            div_hist.append(float(population_diversity_pairwise(positions)))

        best_model, refit_mask = self._refit_best(best_pos, xgb_only, lambda_interp)
        if refit_mask is not None:
            best_mask = refit_mask
        _write_swarm_run_logs(self.log_dir, self.dataset_name, self.fold_idx, "GFGOA_ABC", conv_hist, div_hist)
        self._report("GFGOA_ABC")
        conv_it = int(convergence_iteration_at_threshold(conv_hist, maximize=True, fraction=0.95))
        return best_pos, best_fit, best_model, best_mask, conv_it


class StandaloneABC(_SwarmBase):
    """Artificial Bee Colony alone for ablation studies. Employed, onlooker, and scout bees."""

    def __init__(self, n_particles: int, n_features: int, max_iter: int = 20, **kwargs):
        self.n_particles = n_particles
        self.dim = _dimension(n_features)
        self.n_features = n_features
        self.max_iter = max_iter
        self.random_state = int(kwargs.get("random_state", 42))
        self.rng = np.random.RandomState(self.random_state)
        self.lb, self.ub = _bounds(n_features)
        self.multi_objective = kwargs.get("multi_objective", False)
        self.fitness_weights = kwargs.get("fitness_weights", (0.40, 0.30, 0.20, 0.10))
        self.egso_weights = kwargs.get("egso_weights", (0.40, 0.30, 0.30))
        self.use_shap = kwargs.get("use_shap", True)
        self.log_dir = kwargs.get("log_dir", None)
        self.dataset_name = kwargs.get("dataset_name", "")
        self.fold_idx = kwargs.get("fold_idx", 0)
        self._init_shared(kwargs)

    def _neighbour(self, positions: np.ndarray, i: int) -> np.ndarray:
        j = self.rng.randint(0, self.dim)
        k = self.rng.randint(0, self.n_particles)
        while k == i:
            k = self.rng.randint(0, self.n_particles)
        phi = self.rng.uniform(-1, 1)
        new_pos = positions[i].copy()
        new_pos[j] = np.clip(positions[i][j] + phi * (positions[i][j] - positions[k][j]), self.lb[j], self.ub[j])
        return new_pos

    def optimize(self, X_train, y_train, X_val, y_val, lambda_interp: float = 0.15, xgb_only: bool = False):
        self._bind_data(X_train, y_train, X_val, y_val, lambda_interp, xgb_only, self.random_state)
        positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        trials = np.zeros(self.n_particles)
        limit = self.n_particles * self.dim // 2
        conv_hist: list[float] = []
        div_hist: list[float] = []

        evaluated = self._evaluate_batch([positions[p] for p in range(self.n_particles)])
        fitness = np.array([e[0] for e in evaluated], dtype=float)
        masks = [e[1] for e in evaluated]

        best_idx = int(np.argmax(fitness))
        best_pos = positions[best_idx].copy()
        best_fit = float(fitness[best_idx])
        best_mask = masks[best_idx]
        conv_hist.append(float(best_fit))
        div_hist.append(float(population_diversity_pairwise(positions)))

        for _it in range(self.max_iter - 1):
            # Employed bees
            candidates = [self._neighbour(positions, i) for i in range(self.n_particles)]
            for i, (f, mask) in enumerate(self._evaluate_batch(candidates)):
                if f > fitness[i]:
                    positions[i] = candidates[i]
                    fitness[i] = f
                    masks[i] = mask
                    trials[i] = 0
                else:
                    trials[i] += 1

            # Onlooker bees (fitness-proportional selection)
            total = float(np.sum(np.clip(fitness, 0.0, None)))
            probs = (
                np.clip(fitness, 0.0, None) / total
                if total > 0
                else np.ones(self.n_particles) / self.n_particles
            )
            picks = [int(self.rng.choice(self.n_particles, p=probs)) for _ in range(self.n_particles)]
            candidates = [self._neighbour(positions, i) for i in picks]
            for slot, cand, (f, mask) in zip(picks, candidates, self._evaluate_batch(candidates)):
                if f > fitness[slot]:
                    positions[slot] = cand
                    fitness[slot] = f
                    masks[slot] = mask
                    trials[slot] = 0
                else:
                    trials[slot] += 1

            # Scout bees
            scouts = [i for i in range(self.n_particles) if trials[i] > limit]
            if scouts:
                new_positions = [self.rng.uniform(self.lb, self.ub, size=self.dim) for _ in scouts]
                for i, new_pos, (f, mask) in zip(scouts, new_positions, self._evaluate_batch(new_positions)):
                    positions[i] = new_pos
                    fitness[i] = f
                    masks[i] = mask
                    trials[i] = 0

            best_idx = int(np.argmax(fitness))
            if fitness[best_idx] > best_fit:
                best_pos = positions[best_idx].copy()
                best_fit = float(fitness[best_idx])
                best_mask = masks[best_idx]
            conv_hist.append(float(best_fit))
            div_hist.append(float(population_diversity_pairwise(positions)))

        best_model, refit_mask = self._refit_best(best_pos, xgb_only, lambda_interp)
        if refit_mask is not None:
            best_mask = refit_mask
        _write_swarm_run_logs(self.log_dir, self.dataset_name, self.fold_idx, "StandaloneABC", conv_hist, div_hist)
        self._report("StandaloneABC")
        conv_it = int(convergence_iteration_at_threshold(conv_hist, maximize=True, fraction=0.95))
        return best_pos, best_fit, best_model, best_mask, conv_it


class StandaloneGOA(_SwarmBase):
    """Grasshopper Optimization Algorithm alone."""

    def __init__(
        self,
        n_particles: int,
        n_features: int,
        max_iter: int = 20,
        c_max: float = 1.0,
        c_min: float = 0.00001,
        **kwargs,
    ):
        self.n_particles = n_particles
        self.dim = _dimension(n_features)
        self.n_features = n_features
        self.max_iter = max_iter
        self.random_state = int(kwargs.get("random_state", 42))
        self.rng = np.random.RandomState(self.random_state)
        self.lb, self.ub = _bounds(n_features)
        self.c_max = c_max
        self.c_min = c_min
        self.multi_objective = kwargs.get("multi_objective", False)
        self.fitness_weights = kwargs.get("fitness_weights", (0.40, 0.30, 0.20, 0.10))
        self.egso_weights = kwargs.get("egso_weights", (0.40, 0.30, 0.30))
        self.use_shap = kwargs.get("use_shap", True)
        self.log_dir = kwargs.get("log_dir", None)
        self.dataset_name = kwargs.get("dataset_name", "")
        self.fold_idx = kwargs.get("fold_idx", 0)
        self._init_shared(kwargs)

    def optimize(self, X_train, y_train, X_val, y_val, lambda_interp: float = 0.15, xgb_only: bool = False):
        self._bind_data(X_train, y_train, X_val, y_val, lambda_interp, xgb_only, self.random_state)
        positions = self.rng.uniform(self.lb, self.ub, size=(self.n_particles, self.dim))
        conv_hist: list[float] = []
        div_hist: list[float] = []

        evaluated = self._evaluate_batch([positions[p] for p in range(self.n_particles)])
        fitness = np.array([e[0] for e in evaluated], dtype=float)
        masks = [e[1] for e in evaluated]

        best_idx = int(np.argmax(fitness))
        best_pos = positions[best_idx].copy()
        best_fit = float(fitness[best_idx])
        best_mask = masks[best_idx]
        conv_hist.append(float(best_fit))
        div_hist.append(float(population_diversity_pairwise(positions)))

        for it in range(self.max_iter - 1):
            c = self.c_max - (self.c_max - self.c_min) * (it / max(1, self.max_iter))
            candidates = []
            for i in range(self.n_particles):
                S = np.zeros(self.dim)
                for j in range(self.n_particles):
                    if i == j:
                        continue
                    d = np.abs(positions[j] - positions[i]) + 1e-10
                    s_ij = c * ((self.ub - self.lb) * 0.5 + 0.5 - positions[i]) / d
                    S += s_ij
                candidates.append(np.clip(c * S + best_pos, self.lb, self.ub))

            for i, (f, mask) in enumerate(self._evaluate_batch(candidates)):
                if f > fitness[i]:
                    positions[i] = candidates[i]
                    fitness[i] = f
                    masks[i] = mask

            best_idx = int(np.argmax(fitness))
            if fitness[best_idx] > best_fit:
                best_pos = positions[best_idx].copy()
                best_fit = float(fitness[best_idx])
                best_mask = masks[best_idx]
            conv_hist.append(float(best_fit))
            div_hist.append(float(population_diversity_pairwise(positions)))

        best_model, refit_mask = self._refit_best(best_pos, xgb_only, lambda_interp)
        if refit_mask is not None:
            best_mask = refit_mask
        _write_swarm_run_logs(self.log_dir, self.dataset_name, self.fold_idx, "StandaloneGOA", conv_hist, div_hist)
        self._report("StandaloneGOA")
        conv_it = int(convergence_iteration_at_threshold(conv_hist, maximize=True, fraction=0.95))
        return best_pos, best_fit, best_model, best_mask, conv_it


def time_fitness_evaluations(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    *,
    n_evals: int = 20,
    n_jobs: int = 1,
    random_state: int = 42,
    search_cv: int = SEARCH_CV,
    search_subsample: int | None = None,
    use_shap: bool = True,
) -> float:
    """
    Time ``n_evals`` random fitness evaluations and return seconds per evaluation.

    Used by the campaign calibrator to project total wall clock before launching.
    """
    import time

    probe = StandaloneGOA(
        n_particles=int(n_evals),
        n_features=int(n_features),
        max_iter=1,
        random_state=int(random_state),
        use_shap=bool(use_shap),
        n_jobs=int(n_jobs),
        search_cv=int(search_cv),
        search_subsample=search_subsample,
    )
    probe._bind_data(X_train, y_train, X_val, y_val, 0.15, False, int(random_state))
    lb, ub = _bounds(int(n_features))
    rng = np.random.RandomState(int(random_state))
    positions = [rng.uniform(lb, ub) for _ in range(int(n_evals))]
    t0 = time.perf_counter()
    probe._evaluate_batch(positions)
    elapsed = time.perf_counter() - t0
    return float(elapsed) / max(1, probe.n_evaluations)
