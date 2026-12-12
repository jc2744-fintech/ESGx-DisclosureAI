"""Population drift between a reference cohort and a candidate cohort."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .features import ALL_NUMERIC_FEATURES, FEATURE_FAMILIES, build_model_frame
from .utils import write_json

PSI_MODERATE = 0.10
PSI_MAJOR = 0.25


def population_stability_index(reference: np.ndarray, candidate: np.ndarray, bins: int = 10) -> float:
    """PSI with reference-quantile bins and epsilon smoothing; 0 for constant features."""
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if len(reference) == 0 or len(candidate) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.allclose(candidate, reference[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cand_share = np.histogram(candidate, edges)[0] / len(candidate)
    eps = 1e-4
    ref_share = np.clip(ref_share, eps, None)
    cand_share = np.clip(cand_share, eps, None)
    return float(np.sum((cand_share - ref_share) * np.log(cand_share / ref_share)))


@dataclass
class DriftReport:
    feature_metrics: pd.DataFrame
    summary: dict[str, Any]

    def write(self, output_dir: str | Path) -> dict[str, str]:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        features_path = directory / "drift_features.csv"
        self.feature_metrics.to_csv(features_path, index=False)
        summary_path = write_json(directory / "drift_summary.json", self.summary)
        return {"drift_features": str(features_path), "drift_summary": str(summary_path)}


def analyze_drift(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    reference_relations: pd.DataFrame | None = None,
    candidate_relations: pd.DataFrame | None = None,
    *,
    bins: int = 10,
) -> DriftReport:
    ref = build_model_frame(reference, reference_relations)
    cand = build_model_frame(candidate, candidate_relations)
    rows = []
    for feature in ALL_NUMERIC_FEATURES:
        r = ref[feature].to_numpy(dtype=float)
        c = cand[feature].to_numpy(dtype=float)
        psi = population_stability_index(r, c, bins)
        if np.ptp(r) == 0 and np.ptp(c) == 0:
            ks_stat, ks_p = 0.0, 1.0
        else:
            result = ks_2samp(r, c)
            ks_stat, ks_p = float(result.statistic), float(result.pvalue)
        status = "major" if psi >= PSI_MAJOR else "moderate" if psi >= PSI_MODERATE else "stable"
        rows.append(
            {
                "feature": feature,
                "family": FEATURE_FAMILIES.get(feature, "other"),
                "population_stability_index": psi,
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_p,
                "reference_mean": float(r.mean()),
                "candidate_mean": float(c.mean()),
                "reference_median": float(np.median(r)),
                "candidate_median": float(np.median(c)),
                "status": status,
            }
        )
    metrics = pd.DataFrame(rows).sort_values("population_stability_index", ascending=False, ignore_index=True)
    ref_vocab = set(" ".join(ref["narrative_text"]).lower().split())
    cand_tokens = " ".join(cand["narrative_text"]).lower().split()
    unseen = float(np.mean([token not in ref_vocab for token in cand_tokens])) if cand_tokens else 0.0
    summary = {
        "reference_rows": len(ref),
        "candidate_rows": len(cand),
        "reference_tax_years": sorted(int(y) for y in ref["tax_year"].unique()),
        "candidate_tax_years": sorted(int(y) for y in cand["tax_year"].unique()),
        "features_evaluated": len(metrics),
        "features_major_drift": metrics.loc[metrics["status"] == "major", "feature"].tolist(),
        "features_moderate_drift": metrics.loc[metrics["status"] == "moderate", "feature"].tolist(),
        "max_psi": float(metrics["population_stability_index"].replace(np.inf, np.nan).max()),
        "narrative_unseen_token_rate": unseen,
        "thresholds": {"psi_moderate": PSI_MODERATE, "psi_major": PSI_MAJOR},
        "recommendation": (
            "re-validate before use: major drift detected"
            if (metrics["status"] == "major").any()
            else "no major drift detected; continue routine monitoring"
        ),
    }
    return DriftReport(feature_metrics=metrics, summary=summary)
