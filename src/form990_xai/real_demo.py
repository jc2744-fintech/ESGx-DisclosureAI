"""Label-free end-to-end workflow on real public filings (the checked-in snapshot)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from . import INTERPRETATION, __version__
from .anomaly import ExplainableAnomalyDetector
from .features import build_model_frame
from .peer_graph import build_analytical_graph
from .provenance import build_dataset_manifest, environment_snapshot
from .quality import audit_filings
from .review import build_review_queue, write_review_bundle
from .schema import validate_filings, validate_relations
from .utils import sha256_file, utc_now_iso, write_json
from .weak_supervision import apply_review_signals


def load_filings(path: str | Path) -> pd.DataFrame:
    return validate_filings(pd.read_csv(path, dtype={"ein": str, "filing_id": str}))


def load_relations(path: str | Path | None) -> pd.DataFrame:
    if path is None or not Path(path).exists():
        return validate_relations(None)
    return validate_relations(pd.read_csv(path, dtype={"source_ein": str, "target_ein": str}))


def run_real_data_demo(
    filings_path: str | Path,
    output_dir: str | Path,
    *,
    relations_path: str | Path | None = None,
    neighbors: int = 2,
    random_state: int = 0,
) -> dict[str, Any]:
    """Quality audit -> features -> weak signals -> anomaly scores -> review bundle.

    No supervised metric is reported because the snapshot has no adjudicated labels.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    filings = load_filings(filings_path)
    if "label" in filings.columns:
        filings = filings.drop(columns="label")
    relations = load_relations(relations_path)
    if relations.empty:
        relations = validate_relations(build_analytical_graph(filings, neighbors=neighbors))

    quality = audit_filings(filings, relations)
    quality_paths = quality.write(output / "quality")

    analytical = build_analytical_graph(filings, neighbors=neighbors)
    analytical.to_csv(output / "analytical_relations.csv", index=False)

    frame = build_model_frame(filings, relations)
    frame.to_csv(output / "model_frame.csv", index=False)

    weak = apply_review_signals(filings, relations, model_frame=frame)
    weak.labels.to_csv(output / "weak_review_signals.csv", index=False)
    write_json(output / "weak_supervision_report.json", weak.report)

    detector = ExplainableAnomalyDetector(random_state=random_state, n_estimators=200).fit_frame(frame)
    anomaly = detector.score_frame(frame)
    anomaly.to_csv(output / "anomaly_scores.csv", index=False)
    detector.save(output / "anomaly_model.joblib")

    latest = (
        frame.sort_values(["ein", "tax_year"])
        .groupby("ein")
        .tail(1)
        .merge(anomaly[["filing_id", "anomaly_percentile"]], on="filing_id")
        .merge(weak.labels[["filing_id", "weak_probability", "active_signals"]], on="filing_id")
    )
    latest.drop(columns=["model_text", "narrative_text"]).to_csv(
        output / "latest_organization_profiles.csv", index=False
    )

    queue = build_review_queue(filings, anomaly_scores=anomaly, weak_labels=weak.labels, quality_issues=quality.issues)
    bundle = write_review_bundle(
        queue,
        output / "review_bundle",
        title="Real public Form 990 snapshot - review queue",
        context={
            "organizations": int(filings["ein"].nunique()),
            "tax_years": f"{filings['tax_year'].min()}-{filings['tax_year'].max()}",
            "labels": "none (label-free mode)",
        },
    )
    manifest = build_dataset_manifest(
        dataset_name="real-sample",
        filings=filings,
        relations=relations,
        parser_version=str(filings["parser_version"].iloc[0]) if len(filings) else "",
        sources=[{"path": str(filings_path), "sha256": sha256_file(filings_path)}],
    )
    manifest.write(output / "dataset_manifest.json")

    summary = {
        "workflow": "real-sample label-free review prioritization",
        "created_at": utc_now_iso(),
        "package_version": __version__,
        "rows": len(filings),
        "organizations": int(filings["ein"].nunique()),
        "tax_years": sorted(int(year) for year in filings["tax_year"].unique()),
        "relations": len(relations),
        "quality_issue_count": quality.summary["issue_count"],
        "weak_supervision": {
            "coverage": weak.report["coverage"],
            "weak_positive_rate": weak.report["weak_positive_rate"],
        },
        "top_of_queue": queue.head(3)[["rank", "filing_id", "organization_name", "priority_score"]].to_dict("records"),
        "supervised_metrics": "not reported: the snapshot has no adjudicated labels",
        "outputs": {"quality": quality_paths, "review_bundle": bundle},
        "environment": environment_snapshot(),
        "interpretation": INTERPRETATION,
    }
    write_json(output / "run_summary.json", summary)
    return summary
