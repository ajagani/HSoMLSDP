"""
Benchmark validation suite for continuous global optimization (HSoMLSDP base paper).

Implements **19 benchmark functions** grouped as in the IEEE Access 2025 paper
(Tables 3–5 taxonomy: unimodal, fixed-dimensional multimodal, multi-dimensional
multimodal). Bounds and dimensions follow the usual GOA / CEC-style conventions
used in that literature (see module docstrings per function for formulas).

Also provides a **30-run × 9-algorithm** statistical harness that writes:

- ``outputs/benchmark/benchmark_results.csv``
- ``outputs/benchmark/convergence_improvement.csv``

By default the harness runs **19 base-paper IDs** (``fn1``..``fn19``) plus **five
CEC2017-style shifted 30-D benchmarks** (``c17_1``..``c17_5``). Pass ``--no-cec17``
to the CLI to restrict to ``fn1``..``fn19`` only.

NASA / PROMISE CSV instructions live in ``research_pipeline/data_loader.py``;
this module is **synthetic functions only** (no dataset files required).

References (formulas): classic GOA benchmark suite; Zakharov, Rastrigin, Ackley,
Generalized Schwefel 226, Schaffer F6, Styblinski–Tang, etc.

.. note::
    Without the PDF in-repo, function IDs **fn1–fn19** follow the user's stated
    mapping (Quartic … Styblinski–Tang). If any bound differs by ±1 from the
    exact PDF, adjust the ``BenchmarkSpec`` entries only.
"""

from __future__ import annotations

import csv
import json
import math
import signal
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Paths (repo root = parent of research_pipeline/)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUTPUT_BENCHMARK = _REPO_ROOT / "outputs" / "benchmark"
_CONFIG_SAVE = _OUTPUT_BENCHMARK  # ExperimentConfig JSON alongside results


# ---------------------------------------------------------------------------
# Benchmark specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkSpec:
    """Single benchmark function metadata."""

    fid: str
    name: str
    category: str
    dim: int
    lb: float
    ub: float
    f_opt: float
    """Known global optimum (minimization)."""
    lb_vec: Tuple[float, ...] | None = None
    """Optional per-dimension lower bounds (length ``dim``)."""
    ub_vec: Tuple[float, ...] | None = None
    """Optional per-dimension upper bounds (length ``dim``)."""

    def bounds_vec(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.lb_vec is not None and self.ub_vec is not None:
            return np.array(self.lb_vec, dtype=float), np.array(self.ub_vec, dtype=float)
        lb = np.full(self.dim, self.lb, dtype=float)
        ub = np.full(self.dim, self.ub, dtype=float)
        return lb, ub


def _x(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


# --- Unimodal (fn1–fn6), dim 30 unless noted ---


def fn1_quartic(x: np.ndarray) -> float:
    """Weighted quartic: sum i * x_i^4, optimum 0 at origin. Bounds [-1.28, 1.28]."""
    z = _x(x)
    n = len(z)
    idx = np.arange(1, n + 1, dtype=float)
    return float(np.sum(idx * (z**4)))


def fn2_step(x: np.ndarray) -> float:
    """Step: sum floor(|x_i| + 0.5)^2."""
    z = _x(x)
    return float(np.sum(np.floor(np.abs(z) + 0.5) ** 2))


def fn3_schwefel_222(x: np.ndarray) -> float:
    """Schwefel 2.22: sum |x_i| + prod |x_i|."""
    z = np.abs(_x(x))
    return float(np.sum(z) + np.prod(z))


def fn4_rotated_ellipsoid(x: np.ndarray) -> float:
    """Schwefel 1.2 / rotated ellipsoid: sum_{i=1..d} (sum_{j=1..i} x_j)^2."""
    z = _x(x)
    d = len(z)
    s = 0.0
    for i in range(d):
        s += float(np.sum(z[: i + 1]) ** 2)
    return s


def fn5_sphere(x: np.ndarray) -> float:
    """Sphere."""
    z = _x(x)
    return float(np.sum(z * z))


def fn6_axis_parallel_hyper_ellipsoid(x: np.ndarray) -> float:
    """Axis-parallel hyper-ellipsoid: sum i * x_i^2."""
    z = _x(x)
    n = len(z)
    idx = np.arange(1, n + 1, dtype=float)
    return float(np.sum(idx * (z**2)))


# --- Fixed-dimensional multimodal (fn7–fn13), dim 2 ---


def fn7_six_hump_camel(x: np.ndarray) -> float:
    """Six-Hump Camel Back (2D). Global min -1.0316 near (-0.0898, 0.7126) and (0.0898, -0.7126)."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1])
    return (4.0 - 2.1 * x1**2 + x1**4 / 3.0) * x1**2 + x1 * x2 + (-4.0 + 4.0 * x2**2) * x2**2


def fn8_easom(x: np.ndarray) -> float:
    """Easom (2D). Global min -1 at (pi, pi)."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1])
    return float(
        -np.cos(x1) * np.cos(x2) * np.exp(-((x1 - np.pi) ** 2 + (x2 - np.pi) ** 2))
    )


def fn9_beale(x: np.ndarray) -> float:
    """Beale (2D). Global min 0 at (3, 0.5)."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1])
    a = (1.5 - x1 + x1 * x2) ** 2
    b = (2.25 - x1 + x1 * x2**2) ** 2
    c = (2.625 - x1 + x1 * x2**3) ** 2
    return float(a + b + c)


def fn10_bukin6(x: np.ndarray) -> float:
    """Bukin N.6 (2D). x1 in [-15,-5], x2 in [-3,3]."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1])
    return float(100.0 * np.sqrt(np.abs(x2 - 0.01 * x1**2)) + 0.01 * np.abs(x1 + 10.0))


def fn11_bohachevsky2(x: np.ndarray) -> float:
    """Bohachevsky 2 (2D). Global min 0."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1])
    return float(
        x1**2
        + 2.0 * x2**2
        - 0.3 * np.cos(3.0 * np.pi * x1)
        - 0.4 * np.cos(4.0 * np.pi * x2)
        + 0.7
    )


def fn12_egg_holder(x: np.ndarray) -> float:
    """Egg Holder (2D)."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1])
    t1 = np.sqrt(np.abs(x2 + x1 / 2.0 + 47.0))
    t2 = np.sqrt(np.abs(x1 - (x2 + 47.0)))
    return float(-(x2 + 47.0) * np.sin(t1) - x1 * np.sin(t2))


def fn13_mccormick(x: np.ndarray) -> float:
    """McCormick (2D). x1 in [-1.5,4], x2 in [-3,4]. Global min ~ -1.9133."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1])
    return float(np.sin(x1 + x2) + (x1 - 2.5) ** 2 + (x2 + 1.5) ** 2 + 1.5)


# --- Multi-dimensional multimodal (fn14–fn19), dim 30 ---


def fn14_zakharov(x: np.ndarray) -> float:
    """Zakharov."""
    z = _x(x)
    n = len(z)
    s1 = np.sum(z * z)
    idx = np.arange(1, n + 1, dtype=float)
    p = 0.5 * np.sum(idx * z)
    return float(s1 + p**2 + p**4)


def fn15_rastrigin(x: np.ndarray) -> float:
    """Rastrigin."""
    z = _x(x)
    n = len(z)
    return float(10.0 * n + np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z)))


def fn16_ackley(x: np.ndarray) -> float:
    """Ackley."""
    z = _x(x)
    n = len(z)
    s1 = np.mean(z * z)
    s2 = np.mean(np.cos(2.0 * np.pi * z))
    return float(-20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + np.e)


def fn17_schwefel226(x: np.ndarray) -> float:
    """Generalized Schwefel 2.26."""
    z = _x(x)
    return float(np.sum(-z * np.sin(np.sqrt(np.abs(z)))))


def fn18_schaffer6(x: np.ndarray) -> float:
    """Schaffer F6 (use first two dimensions if d>2)."""
    z = _x(x)
    x1, x2 = float(z[0]), float(z[1] if len(z) > 1 else 0.0)
    r2 = x1 * x1 + x2 * x2
    return float(0.5 + (np.sin(np.sqrt(r2)) ** 2 - 0.5) / (1.0 + 0.001 * r2) ** 2)


def fn19_styblinski_tang(x: np.ndarray) -> float:
    """Styblinski–Tang."""
    z = _x(x)
    return float(0.5 * np.sum(z**4 - 16.0 * z**2 + 5.0 * z))


# --- CEC2017-inspired shifted problems (dim 30, bounds [-100, 100]; fixed shifts for reproducibility) ---


def _cec17_shift(dim: int, salt: int) -> np.ndarray:
    """Deterministic shift vector in [-80, 80]^dim (IEEE CEC-style search bias)."""
    rng = np.random.RandomState(2017 + int(salt))
    return rng.uniform(-80.0, 80.0, size=dim).astype(float)


_DIM30 = 30
_SHIFT_BENT = _cec17_shift(_DIM30, 1)
_SHIFT_DP = _cec17_shift(_DIM30, 2)
_SHIFT_RAST = _cec17_shift(_DIM30, 3)
_SHIFT_ACK = _cec17_shift(_DIM30, 4)
_SHIFT_ROS = _cec17_shift(_DIM30, 5)


def c17_1_bent_cigar_shifted(x: np.ndarray) -> float:
    """CEC2017 F1-style bent cigar on ``y = x - o`` (global min 0 at ``x = o``)."""
    y = _x(x) - _SHIFT_BENT
    return float(y[0] ** 2 + 1e6 * np.sum(y[1:] ** 2))


def c17_2_sum_different_powers_shifted(x: np.ndarray) -> float:
    """CEC2017 F2-style sum of different powers on shifted coordinates."""
    y = np.abs(_x(x) - _SHIFT_DP)
    d = len(y)
    if d < 2:
        return float(np.sum(y**2))
    exps = 2.0 + 4.0 * np.arange(d, dtype=float) / float(d - 1)
    return float(np.sum(np.power(y, exps)))


def c17_3_rastrigin_shifted(x: np.ndarray) -> float:
    """Shifted Rastrigin (global min 0 at ``x = o``)."""
    y = _x(x) - _SHIFT_RAST
    n = len(y)
    return float(10.0 * n + np.sum(y * y - 10.0 * np.cos(2.0 * np.pi * y)))


def c17_4_ackley_shifted(x: np.ndarray) -> float:
    """Shifted Ackley (global min ~0 at ``x = o``)."""
    y = _x(x) - _SHIFT_ACK
    n = len(y)
    s1 = np.mean(y * y)
    s2 = np.mean(np.cos(2.0 * np.pi * y))
    return float(-20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + np.e)


def c17_5_rosenbrock_shifted(x: np.ndarray) -> float:
    """
    Shifted Rosenbrock: let ``z = x - o``; minimize ``sum 100(z_{i+1}-z_i^2)^2 + (z_i-1)^2``.
    Global minimum 0 at ``z`` all-ones, i.e. ``x = o + 1``.
    """
    z = _x(x) - _SHIFT_ROS
    d = len(z)
    if d < 2:
        return float((z[0] - 1.0) ** 2)
    t1 = 100.0 * (z[1:] - z[:-1] ** 2) ** 2
    t2 = (z[:-1] - 1.0) ** 2
    return float(np.sum(t1 + t2))


BENCHMARK_REGISTRY: Dict[str, BenchmarkSpec] = {
    "fn1": BenchmarkSpec("fn1", "Quartic", "unimodal", 30, -1.28, 1.28, 0.0),
    "fn2": BenchmarkSpec("fn2", "Step", "unimodal", 30, -100.0, 100.0, 0.0),
    "fn3": BenchmarkSpec("fn3", "Schwefel_2.22", "unimodal", 30, -10.0, 10.0, 0.0),
    "fn4": BenchmarkSpec("fn4", "Rotated_hyper_ellipsoid", "unimodal", 30, -100.0, 100.0, 0.0),
    "fn5": BenchmarkSpec("fn5", "Sphere", "unimodal", 30, -100.0, 100.0, 0.0),
    "fn6": BenchmarkSpec("fn6", "Axis_parallel_hyper_ellipsoid", "unimodal", 30, -5.12, 5.12, 0.0),
    "fn7": BenchmarkSpec("fn7", "Six_Hump_Camel", "fixed_multimodal", 2, -3.0, 3.0, -1.0316),
    "fn8": BenchmarkSpec("fn8", "Easom", "fixed_multimodal", 2, -100.0, 100.0, -1.0),
    "fn9": BenchmarkSpec("fn9", "Beale", "fixed_multimodal", 2, -4.5, 4.5, 0.0),
    "fn10": BenchmarkSpec(
        "fn10",
        "Bukin6",
        "fixed_multimodal",
        2,
        -15.0,
        15.0,
        0.0,
        lb_vec=(-15.0, -3.0),
        ub_vec=(-5.0, 3.0),
    ),
    "fn11": BenchmarkSpec("fn11", "Bohachevsky2", "fixed_multimodal", 2, -100.0, 100.0, 0.0),
    "fn12": BenchmarkSpec("fn12", "Egg_Holder", "fixed_multimodal", 2, -512.0, 512.0, -959.6407),
    "fn13": BenchmarkSpec(
        "fn13",
        "McCormick",
        "fixed_multimodal",
        2,
        -5.0,
        5.0,
        -1.9133,
        lb_vec=(-1.5, -3.0),
        ub_vec=(4.0, 4.0),
    ),
    "fn14": BenchmarkSpec("fn14", "Zakharov", "multimodal", 30, -5.0, 10.0, 0.0),
    "fn15": BenchmarkSpec("fn15", "Rastrigin", "multimodal", 30, -5.12, 5.12, 0.0),
    "fn16": BenchmarkSpec("fn16", "Ackley", "multimodal", 30, -32.0, 32.0, 0.0),
    "fn17": BenchmarkSpec("fn17", "Schwefel_226", "multimodal", 30, -500.0, 500.0, -12569.5),
    "fn18": BenchmarkSpec("fn18", "Schaffer6", "multimodal", 30, -100.0, 100.0, 0.0),
    "fn19": BenchmarkSpec("fn19", "Styblinski_Tang", "multimodal", 30, -5.0, 5.0, -39.16599 * 30),
    "c17_1": BenchmarkSpec("c17_1", "CEC17_BentCigar_shifted", "cec2017_style", 30, -100.0, 100.0, 0.0),
    "c17_2": BenchmarkSpec("c17_2", "CEC17_SumDiffPowers_shifted", "cec2017_style", 30, -100.0, 100.0, 0.0),
    "c17_3": BenchmarkSpec("c17_3", "CEC17_Rastrigin_shifted", "cec2017_style", 30, -100.0, 100.0, 0.0),
    "c17_4": BenchmarkSpec("c17_4", "CEC17_Ackley_shifted", "cec2017_style", 30, -100.0, 100.0, 0.0),
    "c17_5": BenchmarkSpec("c17_5", "CEC17_Rosenbrock_shifted", "cec2017_style", 30, -100.0, 100.0, 0.0),
}

_FN_CALLABLES: Dict[str, Callable[[np.ndarray], float]] = {
    "fn1": fn1_quartic,
    "fn2": fn2_step,
    "fn3": fn3_schwefel_222,
    "fn4": fn4_rotated_ellipsoid,
    "fn5": fn5_sphere,
    "fn6": fn6_axis_parallel_hyper_ellipsoid,
    "fn7": fn7_six_hump_camel,
    "fn8": fn8_easom,
    "fn9": fn9_beale,
    "fn10": fn10_bukin6,
    "fn11": fn11_bohachevsky2,
    "fn12": fn12_egg_holder,
    "fn13": fn13_mccormick,
    "fn14": fn14_zakharov,
    "fn15": fn15_rastrigin,
    "fn16": fn16_ackley,
    "fn17": fn17_schwefel226,
    "fn18": fn18_schaffer6,
    "fn19": fn19_styblinski_tang,
    "c17_1": c17_1_bent_cigar_shifted,
    "c17_2": c17_2_sum_different_powers_shifted,
    "c17_3": c17_3_rastrigin_shifted,
    "c17_4": c17_4_ackley_shifted,
    "c17_5": c17_5_rosenbrock_shifted,
}


def _make_objective(fid: str) -> Callable[[np.ndarray], float]:
    """Return callable f(x) for minimization."""

    fn = _FN_CALLABLES[fid]
    spec = BENCHMARK_REGISTRY[fid]

    def objective(x: np.ndarray) -> float:
        z = _x(x)
        if len(z) != spec.dim:
            raise ValueError(f"{fid}: expected dim {spec.dim}, got {len(z)}")
        return float(fn(z))

    return objective


def _clip_to_bounds(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    return np.clip(x, lb, ub)


def _decode_pos(p01: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Map [0,1]^d to physical bounds (``lb``/``ub`` may be per-dimension).

    Args:
        p01: Position in unit hypercube, shape ``(dim,)``.
        lb: Lower bounds per dimension.
        ub: Upper bounds per dimension.

    Returns:
        Decoded and clipped candidate in physical space.
    """
    x = lb + p01 * (ub - lb)
    return _clip_to_bounds(x, lb, ub)


def _eval_population(
    p01: np.ndarray,
    f: Callable[[np.ndarray], float],
    lb: np.ndarray,
    ub: np.ndarray,
) -> np.ndarray:
    """Vectorized-ish fitness for population (minimization)."""
    n = p01.shape[0]
    out = np.zeros(n, dtype=float)
    for i in range(n):
        out[i] = f(_decode_pos(p01[i], lb, ub))
    return out


def _levy_step(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Mantegna levy (same spirit as egso_optimizer)."""
    beta = 1.5
    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = rng.normal(0, sigma, size=dim)
    v = np.abs(rng.normal(0, 1, size=dim))
    step = u / (np.abs(v) ** (1.0 / beta) + 1e-12)
    return step.astype(float)


def _anti_gravity(p01: np.ndarray, i: int, it: int, max_it: int) -> np.ndarray:
    """Repulsive term in normalized [0,1] space (scaled)."""
    n, dim = p01.shape
    t_ratio = it / max(1, max_it)
    gr_ag = 0.5 * (1.0 - t_ratio)
    xi = p01[i]
    ftot = np.zeros(dim, dtype=float)
    for j in range(n):
        if j == i:
            continue
        diff = xi - p01[j]
        dist = float(np.linalg.norm(diff)) + 1e-10
        ftot += -gr_ag * diff / (dist**3 + 1e-10)
    return np.clip(ftot, -2.0, 2.0)


def _social_goa_sum(p01: np.ndarray, i: int, c: float, rng: np.random.Generator) -> np.ndarray:
    """Grasshopper-style social interaction in [0,1]^d (elementwise distance weighting)."""
    n, dim = p01.shape
    s = np.zeros(dim, dtype=float)
    for j in range(n):
        if j == i:
            continue
        diff = p01[j] - p01[i]
        dij = np.abs(diff) + 1e-10
        r = float(np.linalg.norm(diff))
        fs = r * np.exp(-r) - np.exp(-2 * r)
        s += c * fs * (diff / dij)
    return s


def run_swarm_on_benchmark(
    fid: str,
    algorithm: str,
    *,
    n_particles: int = 40,
    max_iter: int = 200,
    seed: int = 42,
) -> Tuple[float, List[float], int]:
    """
    Run one stochastic swarm variant on benchmark ``fid``.

    Args:
        fid: Benchmark id ``fn1``..``fn19``.
        algorithm: One of GOA, ABC, LFGOA, GFGOA, LFGOA-ABC, GFGOA-ABC,
            AGLFGOA-ABC, AGFGOA-ABC, LFGFGOA-ABC.
        n_particles: Swarm size.
        max_iter: Outer iterations.
        seed: RNG seed (numpy + python random via Generator).

    Returns:
        Tuple of (best_fitness, best_fitness_per_iteration history,
        convergence_iteration) where convergence_iteration is the first index
        (0-based in history) at which best-so-far <= 95% of final best (paper-style
        convergence speed; lower is faster when final is near optimum).
    """
    rng = np.random.default_rng(int(seed))
    spec = BENCHMARK_REGISTRY[fid]
    lb, ub = spec.bounds_vec()
    f = _make_objective(fid)
    dim = spec.dim
    p01 = rng.random((n_particles, dim))
    fitness = _eval_population(p01, f, lb, ub)
    best_hist: List[float] = []
    best = float(np.min(fitness))
    best_hist.append(best)

    c_max, c_min = 1.0, 0.00001
    algo = algorithm.upper().replace(" ", "")

    for it in range(max_iter):
        c_lin = c_max - (c_max - c_min) * (it / max(1, max_iter))
        c_osc = c_max * 0.5 * (1.0 + np.cos(np.pi * it / max(1, max_iter)))
        c_mix = 0.6 * c_lin + 0.4 * c_osc
        g0 = 1.0 * np.exp(-0.01 * it)
        best_idx = int(np.argmin(fitness))
        best_pos = p01[best_idx].copy()

        for i in range(n_particles):
            rdraw = rng.random()
            if algo == "ABC":
                j = rng.integers(0, n_particles)
                k = rng.integers(0, dim)
                phi = rng.uniform(-1.0, 1.0)
                trial = p01[i].copy()
                trial[k] = np.clip(trial[k] + phi * (trial[k] - p01[j, k]), 0.0, 1.0)
                ft = f(_decode_pos(trial, lb, ub))
                if ft < fitness[i]:
                    p01[i] = trial
                    fitness[i] = ft
                continue

            # GOA-type social
            if algo in ("GOA", "LFGOA", "GFGOA", "LFGOA-ABC", "GFGOA-ABC", "AGLFGOA-ABC", "AGFGOA-ABC", "LFGFGOA-ABC"):
                if algo in ("LFGOA-ABC", "GFGOA-ABC", "AGLFGOA-ABC", "AGFGOA-ABC", "LFGFGOA-ABC") and rdraw >= 0.5:
                    j = rng.integers(0, n_particles)
                    k = rng.integers(0, dim)
                    phi = rng.uniform(-1.0, 1.0)
                    trial = p01[i].copy()
                    trial[k] = np.clip(trial[k] + phi * (trial[k] - p01[j, k]), 0.0, 1.0)
                    ft = f(_decode_pos(trial, lb, ub))
                    if ft < fitness[i]:
                        p01[i] = trial
                        fitness[i] = ft
                    continue

                S = _social_goa_sum(p01, i, c_lin, rng)
                disp = S * 0.1
                if algo in ("LFGOA", "LFGOA-ABC", "AGLFGOA-ABC", "LFGFGOA-ABC") and rng.random() < 0.3:
                    disp = disp + 0.05 * _levy_step(dim, rng) / (ub - lb + 1e-12)
                if algo in ("GFGOA", "GFGOA-ABC", "AGFGOA-ABC", "LFGFGOA-ABC"):
                    d_b = np.linalg.norm(best_pos - p01[i]) + 1e-10
                    grav = g0 * (best_pos - p01[i]) / d_b
                    disp = disp + 0.1 * grav
                if algo in ("AGLFGOA-ABC", "LFGFGOA-ABC") and rng.random() < 0.33:
                    disp = disp + 0.05 * _anti_gravity(p01, i, it, max_iter)
                if algo in ("AGFGOA-ABC", "LFGFGOA-ABC") and 0.33 <= rng.random() < 0.66:
                    disp = disp + 0.05 * _anti_gravity(p01, i, it, max_iter)
                if algo == "LFGFGOA-ABC" and rng.random() < 0.33:
                    disp = 0.1 * _levy_step(dim, rng) * c_mix + 0.05 * _anti_gravity(p01, i, it, max_iter)

                new_p = np.clip(p01[i] + disp + 0.2 * (best_pos - p01[i]), 0.0, 1.0)
                ft = f(_decode_pos(new_p, lb, ub))
                if ft < fitness[i]:
                    p01[i] = new_p
                    fitness[i] = ft

        best = float(np.min(fitness))
        best_hist.append(best)

    final_best = best_hist[-1]
    # Convergence iteration: first time best-so-far within 5% of final (95% level)
    conv_it = len(best_hist) - 1
    thr = final_best + 0.05 * max(abs(final_best), 1e-12)
    for idx, v in enumerate(best_hist):
        if v <= thr:
            conv_it = idx
            break
    return final_best, best_hist, int(conv_it)


def _convergence_improvement_pct(history: Sequence[float]) -> float:
    """
    Relative improvement from first to last best value (Eq.13-style percentage).

    Args:
        history: Monotonic-ish best-fitness trace (lower is better).

    Returns:
        Percent improvement in [0, 100] scale (higher = more improvement).
    """
    if len(history) < 2:
        return 0.0
    f0, fT = float(history[0]), float(history[-1])
    den = max(abs(f0), 1e-12)
    return float(100.0 * max(0.0, f0 - fT) / den)


DEFAULT_BF_IDS: List[str] = [f"fn{i}" for i in range(1, 20)]
CEC2017_STYLE_IDS: List[str] = [f"c17_{i}" for i in range(1, 6)]


def run_benchmark_validation(
    *,
    n_runs: int = 30,
    base_seed: int = 42,
    n_particles: int = 40,
    max_iter: int = 200,
    algorithms: Sequence[str] | None = None,
    fids: Sequence[str] | None = None,
    with_cec2017: bool = True,
    output_dir: Path | None = None,
) -> Path:
    """
    Full statistical harness: all (default) benchmarks × algorithms × n_runs.

    Args:
        n_runs: Independent runs per (fid, algorithm).
        base_seed: Seed for run ``k`` is ``base_seed + k``.
        n_particles: Swarm size for continuous optimizers.
        max_iter: Iterations per run.
        algorithms: Algorithm names; default all 9.
        fids: Benchmark ids; default base paper ``fn1``..``fn19`` plus optional CEC2017-style suite.
        with_cec2017: When ``fids`` is ``None``, append ``c17_1``..``c17_5`` (shifted 30-D suite).
        output_dir: Directory for CSV/JSON (default ``outputs/benchmark``).

    Returns:
        Path to ``benchmark_results.csv``.
    """
    output_dir = output_dir or _OUTPUT_BENCHMARK
    output_dir.mkdir(parents=True, exist_ok=True)

    algo_list = list(algorithms) if algorithms else [
        "GOA",
        "ABC",
        "LFGOA",
        "GFGOA",
        "LFGOA-ABC",
        "GFGOA-ABC",
        "AGLFGOA-ABC",
        "AGFGOA-ABC",
        "LFGFGOA-ABC",
    ]
    if fids is not None:
        fid_list = list(fids)
    else:
        fid_list = list(DEFAULT_BF_IDS) + (list(CEC2017_STYLE_IDS) if with_cec2017 else [])

    rows_main: List[Dict[str, object]] = []
    rows_ci: List[Dict[str, object]] = []
    partial_saved = False

    def _save_partial() -> None:
        nonlocal partial_saved
        if partial_saved or not rows_main:
            return
        p = output_dir / "benchmark_results_partial.csv"
        with p.open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows_main[0].keys()))
            w.writeheader()
            w.writerows(rows_main)
        partial_saved = True

    def _handler(signum, frame) -> None:  # type: ignore[no-untyped-def]
        print("\nKeyboardInterrupt: saving partial results...", flush=True)
        _save_partial()
        sys.exit(130)

    signal.signal(signal.SIGINT, _handler)

    try:
        for fid in fid_list:
            if fid not in BENCHMARK_REGISTRY:
                print(f"Skip unknown benchmark id: {fid}", flush=True)
                continue
            spec = BENCHMARK_REGISTRY[fid]
            for algo in algo_list:
                vals: List[float] = []
                cis: List[float] = []
                convs: List[int] = []
                for r in range(n_runs):
                    seed = int(base_seed + r)
                    best, hist, conv_it = run_swarm_on_benchmark(
                        fid,
                        algo,
                        n_particles=n_particles,
                        max_iter=max_iter,
                        seed=seed,
                    )
                    vals.append(best)
                    cis.append(_convergence_improvement_pct(hist))
                    convs.append(conv_it)
                mean = float(np.mean(vals))
                std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                mean_ci = float(np.mean(cis))
                mean_conv = float(np.mean(convs))
                rows_main.append(
                    {
                        "BF_id": fid,
                        "BF_name": spec.name,
                        "category": spec.category,
                        "algorithm": algo,
                        "mean": mean,
                        "std": std,
                        "mean_convergence_improvement_pct": mean_ci,
                        "mean_convergence_iteration": mean_conv,
                        "n_runs": n_runs,
                    }
                )
                rows_ci.append(
                    {
                        "BF_id": fid,
                        "BF_name": spec.name,
                        "algorithm": algo,
                        "convergence_improvement_pct_mean": mean_ci,
                        "convergence_iteration_mean": mean_conv,
                    }
                )
                print(
                    f"[{fid}][{algo}] mean={mean:.6e} std={std:.6e} CI%={mean_ci:.2f} conv_it={mean_conv:.1f}",
                    flush=True,
                )
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL)

    # Ranks per BF (1 = best mean)
    by_bf: Dict[str, List[Tuple[str, float]]] = {}
    for row in rows_main:
        by_bf.setdefault(row["BF_id"], []).append((str(row["algorithm"]), float(row["mean"])))
    rank_map: Dict[Tuple[str, str], int] = {}
    for bf, lst in by_bf.items():
        lst.sort(key=lambda t: t[1])
        for rank, (name, _) in enumerate(lst, start=1):
            rank_map[(bf, name)] = rank
    for row in rows_main:
        row["rank"] = rank_map[(str(row["BF_id"]), str(row["algorithm"]))]

    out_csv = output_dir / "benchmark_results.csv"
    fieldnames = [
        "BF_id",
        "BF_name",
        "category",
        "algorithm",
        "mean",
        "std",
        "rank",
        "mean_convergence_improvement_pct",
        "mean_convergence_iteration",
        "n_runs",
    ]
    with out_csv.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_main)

    ci_csv = output_dir / "convergence_improvement.csv"
    with ci_csv.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows_ci[0].keys()) if rows_ci else ["BF_id", "algorithm"])
        w.writeheader()
        w.writerows(rows_ci)

    # Save minimal config alongside
    meta = {
        "n_runs": n_runs,
        "base_seed": base_seed,
        "n_particles": n_particles,
        "max_iter": max_iter,
        "algorithms": algo_list,
        "benchmarks": fid_list,
        "with_cec2017": bool(with_cec2017) if fids is None else None,
    }
    with (output_dir / "benchmark_run_config.json").open("w") as fp:
        json.dump(meta, fp, indent=2)

    return out_csv


def main() -> None:
    """CLI: ``python -m research_pipeline.experiments.benchmark_validation``."""
    import argparse

    p = argparse.ArgumentParser(description="19-BF benchmark validation (30-run harness)")
    p.add_argument("--n-runs", type=int, default=30)
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--n-particles", type=int, default=40)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--quick", action="store_true", help="fn5+fn15 only, 3 runs, 3 algorithms (smoke test)")
    p.add_argument(
        "--no-cec17",
        action="store_true",
        help="Exclude c17_1..c17_5 (CEC2017-style shifted benchmarks) from the default suite.",
    )
    args = p.parse_args()
    if args.quick:
        path = run_benchmark_validation(
            n_runs=3,
            base_seed=args.base_seed,
            n_particles=20,
            max_iter=50,
            fids=("fn5", "fn15"),
            algorithms=("GOA", "LFGOA-ABC", "AGLFGOA-ABC"),
        )
    else:
        path = run_benchmark_validation(
            n_runs=args.n_runs,
            base_seed=args.base_seed,
            n_particles=args.n_particles,
            max_iter=args.max_iter,
            with_cec2017=not bool(args.no_cec17),
        )
    print(f"Wrote: {path}", flush=True)


if __name__ == "__main__":
    main()
