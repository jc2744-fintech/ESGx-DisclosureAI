"""Human-review bundles: a ranked queue with reasons, written as CSV, JSONL and HTML.

The bundle keeps facts, derived signals, scores, and explanations in separate fields and
always carries the interpretation caveat. The HTML is rendered with autoescaping and only
links to ``http(s)`` sources.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from . import INTERPRETATION, __version__
from .utils import to_jsonable, utc_now_iso, write_json, write_jsonl

_ENV = Environment(
    loader=PackageLoader("form990_xai", "templates"),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)


def _safe_url(value: Any) -> str:
    text = str(value or "")
    return text if urlparse(text).scheme in {"http", "https"} else ""


def _reason_strings(row: pd.Series, k: int = 4) -> list[str]:
    reasons: list[str] = []
    for item in json.loads(row.get("anomaly_reasons_json") or "[]")[:k]:
        reasons.append(f"{item['description']} ({item['direction']}, robust z={item['robust_z']:+.1f})")
    for item in json.loads(row.get("signal_explanations_json") or "[]"):
        if item.get("vote") == "review":
            reasons.append(f"rule: {item['description']}")
    model_reasons = row.get("model_reasons")
    if isinstance(model_reasons, list):
        reasons.extend(model_reasons)
    return reasons[: k + 4]


def build_review_queue(
    filings: pd.DataFrame,
    *,
    anomaly_scores: pd.DataFrame | None = None,
    weak_labels: pd.DataFrame | None = None,
    risk_scores: pd.DataFrame | None = None,
    explanations: list[dict[str, Any]] | None = None,
    quality_issues: pd.DataFrame | None = None,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Merge every available signal into one ranked queue.

    Priority = supervised ``risk_score`` when a validated labeled model is supplied;
    otherwise the mean of ``anomaly_percentile`` and ``weak_probability`` (label-free mode).
    """
    columns = ["filing_id", "ein", "tax_year", "organization_name", "source_url", "total_revenue", "total_expenses"]
    queue = filings[[c for c in columns if c in filings.columns]].copy()
    if anomaly_scores is not None:
        queue = queue.merge(
            anomaly_scores[["filing_id", "anomaly_percentile", "anomaly_reasons_json"]], on="filing_id", how="left"
        )
    if weak_labels is not None:
        queue = queue.merge(
            weak_labels[["filing_id", "weak_probability", "active_signals", "signal_explanations_json"]],
            on="filing_id",
            how="left",
        )
    if risk_scores is not None:
        queue = queue.merge(risk_scores[["filing_id", "risk_score", "routing"]], on="filing_id", how="left")
    if explanations:
        by_id = {}
        for item in explanations:
            parts = [
                f"{r['description']} = {r['value']:.3g} ({r['direction']}, {r['fused_contribution']:+.2f})"
                for r in (item["structured_temporal_reasons"] + item["graph_reasons"])
                if r["fused_contribution"] > 0
            ][:3]
            tokens = [t["token"] for t in item["text_reasons"] if t["contribution"] > 0][:3]
            if tokens:
                parts.append("narrative terms: " + ", ".join(tokens))
            by_id[item["filing_id"]] = parts
        queue["model_reasons"] = queue["filing_id"].map(by_id)
    if quality_issues is not None and not quality_issues.empty:
        flags = (
            quality_issues.loc[quality_issues["filing_id"] != ""]
            .groupby("filing_id")["issue_type"]
            .agg(lambda values: ", ".join(sorted(set(values))))
        )
        queue["quality_flags"] = queue["filing_id"].map(flags).fillna("")
    else:
        queue["quality_flags"] = ""

    if "risk_score" in queue:
        queue["priority_score"] = queue["risk_score"]
        queue["priority_basis"] = "supervised risk score"
    else:
        components = [queue[c] for c in ("anomaly_percentile", "weak_probability") if c in queue]
        if not components:
            raise ValueError("build_review_queue needs at least one of anomaly, weak-label, or risk scores")
        queue["priority_score"] = np.mean(np.column_stack([c.fillna(0.0) for c in components]), axis=1)
        queue["priority_basis"] = "mean(anomaly percentile, weak-label probability)"
    queue = queue.sort_values(["priority_score", "filing_id"], ascending=[False, True], ignore_index=True)
    queue.insert(0, "rank", np.arange(1, len(queue) + 1))
    queue["reasons"] = queue.apply(_reason_strings, axis=1)
    queue["interpretation"] = INTERPRETATION
    if top_n is not None:
        queue = queue.head(top_n)
    return queue


def write_review_bundle(
    queue: pd.DataFrame,
    output_dir: str | Path,
    *,
    title: str = "Form 990 review queue",
    context: dict[str, Any] | None = None,
) -> dict[str, str]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    flat = queue.copy()
    flat["reasons"] = flat["reasons"].map(lambda items: " | ".join(items))
    if "model_reasons" in flat:
        flat = flat.drop(columns="model_reasons")
    csv_path = directory / "review_queue.csv"
    flat.to_csv(csv_path, index=False)
    records = [
        to_jsonable(record) for record in queue.drop(columns=["model_reasons"], errors="ignore").to_dict("records")
    ]
    for record in records:
        for key in ("anomaly_reasons_json", "signal_explanations_json"):
            if isinstance(record.get(key), str):
                record[key.removesuffix("_json")] = json.loads(record.pop(key))
    jsonl_path = write_jsonl(directory / "review_queue.jsonl", records)

    template = _ENV.get_template("review_queue.html.j2")
    rows = []
    for record in queue.to_dict("records"):
        rows.append(
            {
                "rank": record["rank"],
                "filing_id": record["filing_id"],
                "organization": record.get("organization_name") or record["ein"],
                "ein": record["ein"],
                "tax_year": record["tax_year"],
                "priority": float(record["priority_score"]),
                "anomaly": record.get("anomaly_percentile"),
                "weak": record.get("weak_probability"),
                "risk": record.get("risk_score"),
                "signals": [s for s in str(record.get("active_signals") or "").split(",") if s],
                "reasons": record["reasons"],
                "quality": record.get("quality_flags") or "",
                "url": _safe_url(record.get("source_url")),
            }
        )
    html = template.render(
        title=title,
        rows=rows,
        generated_at=utc_now_iso(),
        version=__version__,
        interpretation=INTERPRETATION,
        basis=str(queue["priority_basis"].iloc[0]) if len(queue) else "",
        context=context or {},
    )
    html_path = directory / "review_queue.html"
    html_path.write_text(html, encoding="utf-8")
    meta_path = write_json(
        directory / "bundle_manifest.json",
        {
            "title": title,
            "rows": len(queue),
            "generated_at": utc_now_iso(),
            "package_version": __version__,
            "interpretation": INTERPRETATION,
            "context": context or {},
        },
    )
    return {"csv": str(csv_path), "jsonl": str(jsonl_path), "html": str(html_path), "manifest": str(meta_path)}
