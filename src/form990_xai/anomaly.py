"""Label-free anomaly discovery with transparent, per-record reasons.

An Isolation Forest is fitted on robust-scaled features. Each record receives:

* ``anomaly_score`` - higher means easier to isolate (more unusual);
* ``anomaly_percentile`` - empirical percentile against the fitted reference data;
* ``anomaly_reasons_json`` - the features with the largest robust z-scores
  (``(x - median) / robust scale``), i.e. *how* this record differs from the reference.

A high percentile means "unusual relative to the reference population", not "noncompliant".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import INTERPRETATION, __version__
from .features import ALL_NUMERIC_FEATURES, FEATURE_DESCRIPTIONS, FEATURE_FAMILIES, build_model_frame
from .provenance import dataframe_fingerprint, verify_artifact_manifest, write_artifact_manifest
from .utils import utc_now_iso


@dataclass
class ExplainableAnomalyDetector:
    features: list[str] = field(default_factory=lambda: list(ALL_NUMERIC_FEATURES))
    n_estimators: int = 300
    contamination: str | float = "auto"
    random_state: int = 0
    top_k_reasons: int = 5

    def fit(self, filings: pd.DataFrame, relations: pd.DataFrame | None = None) -> ExplainableAnomalyDetector:
        frame = build_model_frame(filings, relations)
        return self.fit_frame(frame)

    def fit_frame(self, frame: pd.DataFrame) -> ExplainableAnomalyDetector:
        values = frame[self.features].to_numpy(dtype=float)
        self.median_ = np.median(values, axis=0)
        mad = 1.4826 * np.median(np.abs(values - self.median_), axis=0)
        q75, q25 = np.percentile(values, [75, 25], axis=0)
        iqr = (q75 - q25) / 1.349
        std = values.std(axis=0)
        scale = np.where(mad > 1e-9, mad, np.where(iqr > 1e-9, iqr, np.where(std > 1e-9, std, 1.0)))
        self.scale_ = scale
        self.active_features_ = std > 1e-12
        scaled = self._scale(values)
        self.forest_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        ).fit(scaled)
        self.reference_scores_ = np.sort(-self.forest_.score_samples(scaled))
        self.metadata_ = {
            "model": "isolation_forest",
            "package_version": __version__,
            "fitted_at": utc_now_iso(),
            "reference_rows": len(frame),
            "reference_fingerprint": dataframe_fingerprint(frame[["filing_id", *self.features]]),
            "features": list(self.features),
            "constant_features": [f for f, a in zip(self.features, self.active_features_) if not a],
        }
        return self

    def _scale(self, values: np.ndarray) -> np.ndarray:
        scaled = (values - self.median_) / self.scale_
        return np.clip(np.where(self.active_features_, scaled, 0.0), -50, 50)

    def score(self, filings: pd.DataFrame, relations: pd.DataFrame | None = None) -> pd.DataFrame:
        return self.score_frame(build_model_frame(filings, relations))

    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "forest_"):
            raise RuntimeError("detector is not fitted")
        values = frame[self.features].to_numpy(dtype=float)
        scaled = self._scale(values)
        scores = -self.forest_.score_samples(scaled)
        percentile = np.searchsorted(self.reference_scores_, scores, side="right") / len(self.reference_scores_)
        reasons = []
        order = np.argsort(-np.abs(scaled), axis=1)[:, : self.top_k_reasons]
        for row, columns in enumerate(order):
            items = []
            for column in columns:
                z = float(scaled[row, column])
                if abs(z) < 1.0:
                    continue
                feature = self.features[column]
                items.append(
                    {
                        "feature": feature,
                        "value": float(values[row, column]),
                        "reference_median": float(self.median_[column]),
                        "robust_z": round(z, 3),
                        "direction": "above reference" if z > 0 else "below reference",
                        "family": FEATURE_FAMILIES.get(feature, "other"),
                        "description": FEATURE_DESCRIPTIONS.get(feature, feature),
                    }
                )
            reasons.append(json.dumps(items))
        return pd.DataFrame(
            {
                "filing_id": frame["filing_id"].to_numpy(),
                "ein": frame["ein"].to_numpy(),
                "tax_year": frame["tax_year"].to_numpy(),
                "anomaly_score": scores,
                "anomaly_percentile": np.clip(percentile, 0.0, 1.0),
                "anomaly_reasons_json": reasons,
                "interpretation": "unusual relative to the fitted reference data; " + INTERPRETATION,
            }
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        write_artifact_manifest(target, {"kind": "anomaly_detector", **self.metadata_})
        return target

    @classmethod
    def load(cls, path: str | Path) -> ExplainableAnomalyDetector:
        verify_artifact_manifest(path)
        detector = joblib.load(path)
        if not isinstance(detector, cls):
            raise TypeError(f"{path} does not contain an ExplainableAnomalyDetector")
        return detector

    def describe(self) -> dict[str, Any]:
        return dict(getattr(self, "metadata_", {}))
