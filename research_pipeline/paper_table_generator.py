"""
Generate LaTeX tables from experiment CSVs for IEEE-style manuscripts.

Reads pipeline outputs under ``outputs/metrics/`` and ``outputs/benchmark/``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd


def _ensure_dir(path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)


def generate_metrics_table(
    df: pd.DataFrame,
    metrics: Iterable[str] = ("f1", "auc_roc", "mcc", "g_mean"),
    out_path: str | Path = "outputs/paper_tables/metrics_comparison.tex",
) -> str:
    """Pivot dataset × model for selected metrics; bold best per column."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    out_path = str(out_path)
    _ensure_dir(out_path)
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Model comparison (mean metrics per dataset)}",
        "\\begin{tabular}{l" + "c" * len(metrics) + "}",
        "\\toprule",
        "Dataset & " + " & ".join(m.replace("_", "\\_") for m in metrics) + "\\\\",
        "\\midrule",
    ]
    if "dataset" not in df.columns or "model" not in df.columns:
        lines.append("NO DATA \\\\")
    else:
        for ds in sorted(df["dataset"].astype(str).unique()):
            row = [str(ds)]
            sub = df[df["dataset"].astype(str) == str(ds)]
            for m in metrics:
                if m not in sub.columns:
                    row.append("---")
                    continue
                best = float(sub[m].max())
                parts = []
                for _, r in sub.iterrows():
                    v = float(r[m])
                    cell = f"{v:.4f}"
                    if abs(v - best) < 1e-6:
                        cell = f"\\textbf{{{cell}}}"
                    parts.append(f"{r['model']}: {cell}")
                row.append(", ".join(parts))
            lines.append(" & ".join(row) + "\\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    tex = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(tex)
    return out_path


def generate_accuracy_table(
    csv_path: str | Path = "outputs/metrics/full_results_30runs.csv",
    out_path: str | Path = "outputs/metrics/accuracy_table.tex",
    metrics: Sequence[str] = ("f1", "mcc", "auc_roc", "g_mean"),
) -> str | None:
    """
    Build Table~9 style block from ``full_results_30runs.csv`` (mean±std columns).

    Args:
        csv_path: Aggregated metrics CSV.
        out_path: LaTeX output path.
        metrics: Base metric names (expects ``{m}_mean`` and ``{m}_std`` columns).

    Returns:
        Output path, or ``None`` if CSV missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    out_path = Path(out_path)
    _ensure_dir(out_path)
    cols = ["dataset", "model"] + [c for m in metrics for c in (f"{m}_mean", f"{m}_std") if c in df.columns]
    sub = df[[c for c in cols if c in df.columns]]
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Classification performance (mean $\\pm$ std over runs)}",
        "\\begin{tabular}{ll" + "c" * (len(sub.columns) - 2) + "}",
        "\\toprule",
        "Dataset & Model & " + " & ".join(m.replace("_", "\\_") for m in metrics if f"{m}_mean" in sub.columns) + "\\\\",
        "\\midrule",
    ]
    for _, r in sub.iterrows():
        cells = [str(r["dataset"]), str(r["model"])]
        for m in metrics:
            mu, sd = f"{m}_mean", f"{m}_std"
            if mu in r.index and pd.notna(r[mu]):
                s = f"{float(r[mu]):.4f}"
                if sd in r.index and pd.notna(r[sd]):
                    s += f" $\\pm$ {float(r[sd]):.4f}"
                cells.append(s)
            else:
                cells.append("---")
        lines.append(" & ".join(cells) + "\\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path)


def generate_benchmark_table(
    csv_path: str | Path = "outputs/benchmark/benchmark_results.csv",
    out_mean: str | Path = "outputs/benchmark/benchmark_table.tex",
    out_sd: str | Path = "outputs/benchmark/sd_table.tex",
) -> tuple[str | None, str | None]:
    """
    LaTeX tables for benchmark mean fitness and std (paper Tables~6--7 style).

    Args:
        csv_path: ``benchmark_results.csv`` from ``benchmark_validation``.
        out_mean: Output path for mean table.
        out_sd: Output path for std table.

    Returns:
        Tuple of ``(mean_tex_path, sd_tex_path)`` or ``(None, None)`` if missing input.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return None, None
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    out_mean, out_sd = Path(out_mean), Path(out_sd)
    _ensure_dir(out_mean)
    _ensure_dir(out_sd)
    algos = sorted(df["algorithm"].astype(str).unique()) if "algorithm" in df.columns else []

    def _pivot(col: str) -> pd.DataFrame:
        key = "bf_id" if "bf_id" in df.columns else "bf_name"
        return df.pivot_table(index=key, columns="algorithm", values=col, aggfunc="mean")

    mean_tab = _pivot("mean")
    std_tab = _pivot("std") if "std" in df.columns else None

    def _emit(piv: pd.DataFrame, path: Path, caption: str) -> None:
        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            "\\begin{tabular}{l" + "c" * len(algos) + "}",
            "\\toprule",
            "Function & " + " & ".join(a.replace("_", "\\_") for a in algos) + "\\\\",
            "\\midrule",
        ]
        for idx in piv.index:
            row = [str(idx)]
            for a in algos:
                v = piv.loc[idx, a] if a in piv.columns else float("nan")
                row.append("---" if pd.isna(v) else f"{float(v):.4e}")
            lines.append(" & ".join(row) + "\\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        path.write_text("\n".join(lines), encoding="utf-8")

    _emit(mean_tab, out_mean, "Benchmark mean fitness (minimization)")
    if std_tab is not None:
        _emit(std_tab, out_sd, "Benchmark fitness standard deviation")
    return str(out_mean), str(out_sd) if std_tab is not None else str(out_mean)


def generate_statistical_table(
    friedman_csv: str | Path = "outputs/metrics/statistical/friedman_results.csv",
    out_path: str | Path = "outputs/metrics/statistical/statistical_table.tex",
    cd_value: float | None = None,
) -> str | None:
    """
    Short LaTeX snippet with Friedman statistic / p-value and optional CD value.

    Args:
        friedman_csv: One-row CSV from ``generate_full_statistical_report``.
        out_path: LaTeX output path.
        cd_value: Critical difference (optional); else read from summary JSON if present.

    Returns:
        Path written, or ``None`` if Friedman CSV missing.
    """
    friedman_csv = Path(friedman_csv)
    if not friedman_csv.is_file():
        return None
    fr = pd.read_csv(friedman_csv)
    out_path = Path(out_path)
    _ensure_dir(out_path)
    row = fr.iloc[0].to_dict()
    stat = row.get("statistic", row.get("stat", "NA"))
    pv = row.get("p_value", row.get("pvalue", "NA"))
    summary_json = friedman_csv.parent / "statistical_summary.json"
    if cd_value is None and summary_json.is_file():
        import json

        try:
            cd_value = float(json.loads(summary_json.read_text(encoding="utf-8")).get("cd_value", 0.0))
        except Exception:
            cd_value = None
    cd_tex = f"{cd_value:.4f}" if cd_value is not None else "NA"
    tex = "\n".join(
        [
            "\\begin{table}[ht]",
            "\\centering",
            "\\caption{Friedman test and critical difference}",
            "\\begin{tabular}{lc}",
            "\\toprule",
            "Statistic & Value \\\\",
            "\\midrule",
            f"Friedman $\\chi^2$ & {stat} \\\\",
            f"p-value & {pv} \\\\",
            f"Critical difference (approx.) & {cd_tex} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    out_path.write_text(tex, encoding="utf-8")
    return str(out_path)


def generate_runtime_table(df: pd.DataFrame, out_path: str | Path = "outputs/paper_tables/runtime.tex") -> str:
    """Placeholder runtime table."""
    out_path = str(out_path)
    _ensure_dir(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("% Runtime table — populate from training_time_results.csv\n")
    return out_path


def generate_comparison_table(
    csv_path: str | Path = "outputs/metrics/full_results.csv",
    out_path: str | Path = "outputs/metrics/comparison_table.tex",
) -> str | None:
    """
    Table~11 style: dataset × model for F1 and MCC (``full_results.csv``).

    Args:
        csv_path: Per-fold results CSV.
        out_path: LaTeX output.

    Returns:
        Path or ``None`` if CSV missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "dataset" not in df.columns or "model" not in df.columns:
        return None
    g = df.groupby(["dataset", "model"], as_index=False)[["f1", "mcc"]].mean() if "mcc" in df.columns else df.groupby(["dataset", "model"], as_index=False)["f1"].mean()
    out_path = Path(out_path)
    _ensure_dir(out_path)
    lines = [
        "\\begin{table*}[ht]",
        "\\centering",
        "\\caption{Algorithm comparison (mean F1 / MCC per dataset)}",
        "\\begin{tabular}{llcc}",
        "\\toprule",
        "Dataset & Model & F1 & MCC \\\\",
        "\\midrule",
    ]
    for _, r in g.iterrows():
        f1v = float(r["f1"]) if "f1" in r and pd.notna(r["f1"]) else float("nan")
        mccv = float(r["mcc"]) if "mcc" in r and pd.notna(r["mcc"]) else float("nan")
        model_tex = str(r["model"]).replace("_", "\\_")
        has_mcc = "mcc" in r
        if has_mcc:
            lines.append(f"{r['dataset']} & {model_tex} & {f1v:.4f} & {mccv:.4f} \\\\")
        else:
            lines.append(f"{r['dataset']} & {model_tex} & {f1v:.4f} & --- \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path)


def main() -> None:
    """Regenerate paper tables from default output locations."""
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    metrics_dir = repo / "outputs" / "metrics"
    bench_dir = repo / "outputs" / "benchmark"
    for fn in ("full_results.csv", "full_results_30runs.csv"):
        p = metrics_dir / fn
        if p.is_file():
            generate_metrics_table(pd.read_csv(p), out_path=repo / "outputs" / "paper_tables" / f"metrics_from_{p.stem}.tex")
    generate_accuracy_table()
    generate_comparison_table()
    generate_benchmark_table(
        csv_path=bench_dir / "benchmark_results.csv",
        out_mean=bench_dir / "benchmark_table.tex",
        out_sd=bench_dir / "sd_table.tex",
    )
    generate_statistical_table()


if __name__ == "__main__":
    main()
