"""
Orchestrate full paper-style experiment batches (multi-seed, same CLI as ``main_pipeline``).

Example::

    python -m research_pipeline.run_all_experiments -- --datasets CM1 KC1 --folds 5 \\
        --n-runs 3 --egso-variant AGLFGOA --n-particles 20 --max-iter-egso 30 --multi-objective
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    """
    Forward ``sys.argv`` (after ``--``) to ``research_pipeline.main_pipeline:main``.

    Returns:
        ``None`` (delegates to pipeline entrypoint).
    """
    from research_pipeline.config import ExperimentConfig, seed_everything

    seed_everything(42)
    cfg = ExperimentConfig()
    cfg_path = cfg.save()
    print("Saved default ExperimentConfig to", cfg_path, flush=True)

    if "--" in sys.argv:
        idx = sys.argv.index("--")
        pipeline_args = sys.argv[idx + 1 :]
    else:
        pipeline_args = [a for a in sys.argv[1:] if a != "--"]

    old = sys.argv
    sys.argv = ["research_pipeline.main_pipeline"] + pipeline_args
    try:
        from research_pipeline.main_pipeline import main as pipeline_main

        pipeline_main()
    finally:
        sys.argv = old

    repo = Path(__file__).resolve().parents[1]
    metrics_dir = repo / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "run_manifest.json").write_text(
        json.dumps({"pipeline_argv": pipeline_args}, indent=2),
        encoding="utf-8",
    )

    try:
        from research_pipeline.paper_table_generator import main as gen_tables

        if metrics_dir.exists():
            gen_tables()
            print("Regenerated LaTeX tables via paper_table_generator.main()", flush=True)
    except Exception as ex:
        print("paper_table_generator skipped:", ex, flush=True)


if __name__ == "__main__":
    main()
