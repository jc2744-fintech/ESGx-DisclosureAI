"""RiskScreeningModel: three interpretable branches fused by grouped out-of-fold stacking.

Branches
--------
``structured_temporal``  standardized logistic regression on financial, governance and
                         temporal features. Contribution of feature *j* to record *i* is
                         exactly ``coef_j * z_ij`` (logit units).
``text``                 TF-IDF (1-2 grams) logistic regression on mission + narrative.
                         Token contributions are exactly ``coef_t * tfidf_it``.
``graph``                standardized logistic regression on disclosed-relationship and
                         analytical-peer features.

Fusion
------
Branch logits are produced out-of-fold with ``StratifiedGroupKFold`` grouped by EIN, so the
fusion layer never sees a branch score computed on the same organization it was fitted on.
A *non-negative* logistic regression on those logits yields global fusion weights; the
record-level fused logit decomposes additively into branch contributions, which in turn
decompose into feature/token contributions. Every number in an explanation is exact for
the model, not a post-hoc approximation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

from . import INTERPRETATION, __version__
from .evaluation import binary_metrics, review_budget_metrics
from .features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_FAMILIES,
    GRAPH_FEATURES,
    LINEAR_MODEL_EXCLUDED,
    NARRATIVE_COLUMN,
    STRUCTURED_TEMPORAL_FEATURES,
    TEXT_COLUMN,
    build_model_frame,
)
from .provenance import dataframe_fingerprint, verify_artifact_manifest, write_artifact_manifest
from .schema import validate_filings
from .utils import sigmoid, utc_now_iso

BRANCHES = ("structured_temporal", "text", "graph")
STRUCTURED_MODEL_FEATURES = [f for f in STRUCTURED_TEMPORAL_FEATURES if f not in LINEAR_MODEL_EXCLUDED]
_WORD = re.compile(r"[a-z][a-z0-9\-]+")
_SENTENCE = re.compile(r"[.;:!?\n]+")
#: Function words dropped as *unigrams* (they stay inside bigrams). Negations are kept on purpose.
STOP_UNIGRAMS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "during",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "which",
        "with",
        "year",
    }
)


def sentence_ngrams(text: str, ngram_max: int = 2) -> list[str]:
    """Tokenize into words and n-grams that never cross a sentence boundary."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    tokens: list[str] = []
    for sentence in _SENTENCE.split(text):
        words = _WORD.findall(sentence)
        tokens.extend(word for word in words if word not in STOP_UNIGRAMS)
        for n in range(2, ngram_max + 1):
            tokens.extend(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
    return tokens


@dataclass
class ModelSettings:
    stacking_folds: int = 5
    max_text_features: int = 5000
    text_ngram_max: int = 2
    text_min_df: int = 3
    text_source: str = "narrative"
    tabular_model: str = "spline"
    spline_knots: int = 5
    spline_C: float = 0.05
    tabular_C: float = 0.3
    text_C: float = 1.0
    z_clip: float = 10.0
    class_weight: str | None = "balanced"
    top_k_reasons: int = 5
    branch_alert_probability: float = 0.70
    review_quantile: float = 0.90
    random_state: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> ModelSettings:
        payload = dict(payload or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"unknown model settings: {unknown}")
        return cls(**payload)


class _TabularBranch:
    def __init__(
        self, features: list[str], C: float, class_weight: str | None, random_state: int, z_clip: float = 10.0
    ) -> None:
        self.features = list(features)
        self.z_clip = z_clip
        self.C = C
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> _TabularBranch:
        values = frame[self.features].to_numpy(dtype=float)
        self.scaler_ = StandardScaler().fit(values)
        self.scaler_.scale_ = np.where(self.scaler_.scale_ > 1e-9, self.scaler_.scale_, 1.0)
        self.model_ = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=5000, random_state=self.random_state
        ).fit(np.clip(self.scaler_.transform(values), -self.z_clip, self.z_clip), y)
        return self

    def standardized(self, frame: pd.DataFrame) -> np.ndarray:
        values = self.scaler_.transform(frame[self.features].to_numpy(dtype=float))
        return np.clip(values, -self.z_clip, self.z_clip)

    def decision(self, frame: pd.DataFrame) -> np.ndarray:
        return self.standardized(frame) @ self.model_.coef_[0] + self.model_.intercept_[0]

    def contributions(self, frame: pd.DataFrame) -> np.ndarray:
        return self.standardized(frame) * self.model_.coef_[0]


class _AdditiveBranch(_TabularBranch):
    """Generalized additive model: cubic B-splines per feature + L2 logistic regression.

    Each feature is expanded into its own spline basis, so the logit still decomposes
    *exactly* into one contribution per feature (the sum of that feature's basis terms),
    while allowing thresholds and saturation effects that a linear model cannot express.
    Contributions are relative to the average training record.
    """

    def __init__(
        self,
        features: list[str],
        C: float,
        class_weight: str | None,
        random_state: int,
        z_clip: float = 10.0,
        n_knots: int = 5,
    ) -> None:
        super().__init__(features, C, class_weight, random_state, z_clip)
        self.n_knots = n_knots

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> _AdditiveBranch:
        values = frame[self.features].to_numpy(dtype=float)
        self.spline_ = SplineTransformer(
            n_knots=self.n_knots, degree=3, knots="quantile", extrapolation="constant"
        ).fit(values)
        basis = self.spline_.transform(values)
        self.per_feature_ = basis.shape[1] // len(self.features)
        self.scaler_ = StandardScaler().fit(basis)
        self.scaler_.scale_ = np.where(self.scaler_.scale_ > 1e-9, self.scaler_.scale_, 1.0)
        self.model_ = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=5000, random_state=self.random_state
        ).fit(np.clip(self.scaler_.transform(basis), -self.z_clip, self.z_clip), y)
        return self

    def standardized(self, frame: pd.DataFrame) -> np.ndarray:
        basis = self.spline_.transform(frame[self.features].to_numpy(dtype=float))
        return np.clip(self.scaler_.transform(basis), -self.z_clip, self.z_clip)

    def contributions(self, frame: pd.DataFrame) -> np.ndarray:
        terms = self.standardized(frame) * self.model_.coef_[0]
        return terms.reshape(len(frame), len(self.features), self.per_feature_).sum(axis=2)

    def feature_importance(self) -> np.ndarray:
        """Range of each feature's partial logit over the training distribution (shape strength)."""
        coef = np.abs(self.model_.coef_[0]).reshape(len(self.features), self.per_feature_)
        return coef.sum(axis=1)


class _TextBranch:
    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings
        self.enabled_ = False

    @property
    def column(self) -> str:
        return NARRATIVE_COLUMN if self.settings.text_source == "narrative" else TEXT_COLUMN

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> _TextBranch:
        if self.settings.text_source not in {"narrative", "mission_and_narrative"}:
            raise ValueError("text_source must be 'narrative' or 'mission_and_narrative'")
        texts = frame[self.column].fillna("").astype(str)
        prior = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
        self.constant_ = float(np.log(prior / (1 - prior)))
        if self.settings.class_weight == "balanced":
            self.constant_ = 0.0
        min_df = self.settings.text_min_df if len(texts) >= 4 * self.settings.text_min_df else 1
        self.vectorizer_ = TfidfVectorizer(
            analyzer=partial(sentence_ngrams, ngram_max=self.settings.text_ngram_max),
            min_df=min_df,
            max_features=self.settings.max_text_features,
            sublinear_tf=True,
        )
        try:
            matrix = self.vectorizer_.fit_transform(texts)
        except ValueError:  # empty vocabulary (no narratives)
            self.enabled_ = False
            return self
        if matrix.shape[1] == 0:
            return self
        self.model_ = LogisticRegression(
            C=self.settings.text_C,
            class_weight=self.settings.class_weight,
            max_iter=5000,
            random_state=self.settings.random_state,
        ).fit(matrix, y)
        self.vocabulary_ = np.array(self.vectorizer_.get_feature_names_out())
        self.enabled_ = True
        return self

    def transform(self, frame: pd.DataFrame):
        return self.vectorizer_.transform(frame[self.column].fillna("").astype(str))

    def decision(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.enabled_:
            return np.full(len(frame), self.constant_)
        return self.model_.decision_function(self.transform(frame))

    def top_tokens(self, frame: pd.DataFrame, k: int) -> list[list[dict[str, Any]]]:
        if not self.enabled_:
            return [[] for _ in range(len(frame))]
        matrix = self.transform(frame).tocsr()
        coef = self.model_.coef_[0]
        out = []
        for row in range(matrix.shape[0]):
            start, end = matrix.indptr[row], matrix.indptr[row + 1]
            columns = matrix.indices[start:end]
            contributions = matrix.data[start:end] * coef[columns]
            order = np.argsort(-np.abs(contributions))[:k]
            out.append(
                [
                    {
                        "token": str(self.vocabulary_[columns[i]]),
                        "tfidf": round(float(matrix.data[start + i]), 4),
                        "contribution": round(float(contributions[i]), 4),
                        "direction": "raises priority" if contributions[i] > 0 else "lowers priority",
                    }
                    for i in order
                    if abs(contributions[i]) > 1e-6
                ]
            )
        return out


def _fit_nonnegative_logistic(z: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> tuple[np.ndarray, float]:
    """Logistic regression with weights >= 0 (intercept free) via L-BFGS-B."""
    n_features = z.shape[1]

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        weights, bias = params[:n_features], params[n_features]
        logits = z @ weights + bias
        probabilities = sigmoid(logits)
        loss = np.mean(np.logaddexp(0.0, logits) - y * logits) + 0.5 * l2 * np.sum(weights**2)
        residual = probabilities - y
        grad_w = z.T @ residual / len(y) + l2 * weights
        grad_b = residual.mean()
        return float(loss), np.concatenate([grad_w, [grad_b]])

    start = np.concatenate([np.full(n_features, 1.0 / n_features), [0.0]])
    bounds = [(0.0, None)] * n_features + [(None, None)]
    result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds)
    return result.x[:n_features], float(result.x[n_features])


class RiskScreeningModel:
    """Explainable multimodal risk-screening model (screening priority, not a finding)."""

    def __init__(self, settings: ModelSettings | None = None) -> None:
        self.settings = settings or ModelSettings()
        self.metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ fitting
    def _tabular(self, features: list[str]) -> _TabularBranch:
        s = self.settings
        if s.tabular_model == "spline":
            return _AdditiveBranch(features, s.spline_C, s.class_weight, s.random_state, s.z_clip, s.spline_knots)
        if s.tabular_model == "linear":
            return _TabularBranch(features, s.tabular_C, s.class_weight, s.random_state, s.z_clip)
        raise ValueError("tabular_model must be 'spline' or 'linear'")

    def _new_branches(self) -> dict[str, Any]:
        return {
            "structured_temporal": self._tabular(STRUCTURED_MODEL_FEATURES),
            "text": _TextBranch(self.settings),
            "graph": self._tabular(GRAPH_FEATURES),
        }

    def _fit_branches(self, frame: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
        branches = self._new_branches()
        for branch in branches.values():
            branch.fit(frame, y)
        return branches

    def fit(self, filings: pd.DataFrame, relations: pd.DataFrame | None = None) -> RiskScreeningModel:
        validated = validate_filings(filings, require_label=True)
        frame = build_model_frame(validated, relations)
        return self.fit_frame(frame)

    def fit_frame(self, frame: pd.DataFrame) -> RiskScreeningModel:
        y = frame["label"].to_numpy(dtype=int)
        groups = frame["ein"].to_numpy()
        n_groups = len(np.unique(groups))
        requested = int(self.settings.stacking_folds)
        oof = np.full((len(frame), len(BRANCHES)), np.nan)
        completed = 0
        if requested >= 2 and n_groups >= 2:
            splitter = StratifiedGroupKFold(
                n_splits=min(requested, n_groups), shuffle=True, random_state=self.settings.random_state
            )
            for train_index, valid_index in splitter.split(frame, y, groups):
                if len(np.unique(y[train_index])) < 2:
                    continue
                branches = self._fit_branches(frame.iloc[train_index], y[train_index])
                valid = frame.iloc[valid_index]
                for column, name in enumerate(BRANCHES):
                    oof[valid_index, column] = branches[name].decision(valid)
                completed += 1
        covered = ~np.isnan(oof).any(axis=1)
        self.branch_calibration_: dict[str, tuple[float, float]] = {}
        if completed and covered.sum() >= 10 and len(np.unique(y[covered])) == 2:
            z = oof[covered]
            self.fusion_weights_, self.fusion_intercept_ = _fit_nonnegative_logistic(z, y[covered])
            for column, name in enumerate(BRANCHES):
                calibrator = LogisticRegression(C=1e4, max_iter=1000).fit(z[:, [column]], y[covered])
                self.branch_calibration_[name] = (float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0]))
            fused_oof = sigmoid(z @ self.fusion_weights_ + self.fusion_intercept_)
            oof_metrics = {
                "fused": binary_metrics(y[covered], fused_oof),
                **{name: binary_metrics(y[covered], sigmoid(z[:, c])) for c, name in enumerate(BRANCHES)},
            }
            fusion_method = "grouped_oof_nonnegative_logistic"
        else:
            self.fusion_weights_ = np.full(len(BRANCHES), 1.0 / len(BRANCHES))
            prior = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
            self.fusion_intercept_ = float(np.log(prior / (1 - prior)))
            oof_metrics = {}
            fusion_method = "equal_weight_fallback (insufficient out-of-fold coverage)"
        for name in BRANCHES:
            self.branch_calibration_.setdefault(name, (1.0, 0.0))

        self.branches_ = self._fit_branches(frame, y)
        self._contribution_spread_ = {
            name: self.branches_[name].contributions(frame).std(axis=0) for name in ("structured_temporal", "graph")
        }
        train_scores = self._fused(frame)[0]
        self.review_threshold_ = float(np.quantile(train_scores, self.settings.review_quantile))
        self.metadata = {
            "model_version": f"risk-screening-{__version__}",
            "package_version": __version__,
            "trained_at": utc_now_iso(),
            "training_rows": len(frame),
            "training_organizations": int(n_groups),
            "training_tax_years": sorted(int(year) for year in frame["tax_year"].unique()),
            "training_prevalence": float(y.mean()),
            "training_fingerprint": dataframe_fingerprint(frame.drop(columns=[TEXT_COLUMN, NARRATIVE_COLUMN])),
            "settings": self.settings.to_dict(),
            "features": {
                "structured_temporal": list(STRUCTURED_MODEL_FEATURES),
                "graph": list(GRAPH_FEATURES),
                "text_vocabulary_size": len(getattr(self.branches_["text"], "vocabulary_", [])),
            },
            "stacking": {
                "method": fusion_method,
                "requested_folds": requested,
                "completed_folds": completed,
                "oof_coverage": float(covered.mean()),
                "fusion_weights": dict(zip(BRANCHES, map(float, self.fusion_weights_))),
                "fusion_intercept": float(self.fusion_intercept_),
                "oof_metrics": oof_metrics,
            },
            "review_threshold": self.review_threshold_,
            "interpretation": INTERPRETATION,
        }
        return self

    # ------------------------------------------------------------------ scoring
    def _branch_logits(self, frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.branches_[name].decision(frame) for name in BRANCHES])

    def _fused(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        logits = self._branch_logits(frame)
        return sigmoid(logits @ self.fusion_weights_ + self.fusion_intercept_), logits

    def _check_fitted(self) -> None:
        if not hasattr(self, "branches_"):
            raise RuntimeError("model is not fitted")

    def predict(
        self,
        filings: pd.DataFrame,
        relations: pd.DataFrame | None = None,
        *,
        include_explanations: bool = True,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        self._check_fitted()
        frame = build_model_frame(filings, relations)
        return self.predict_frame(frame, include_explanations=include_explanations)

    def predict_frame(
        self, frame: pd.DataFrame, *, include_explanations: bool = True
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        risk, logits = self._fused(frame)
        calibrated = np.column_stack(
            [
                sigmoid(self.branch_calibration_[name][0] * logits[:, c] + self.branch_calibration_[name][1])
                for c, name in enumerate(BRANCHES)
            ]
        )
        disagreement = calibrated.max(axis=1) - calibrated.min(axis=1)
        routing = np.where(
            risk >= self.review_threshold_,
            "priority_review",
            np.where(
                calibrated.max(axis=1) >= self.settings.branch_alert_probability,
                "second_look_single_branch_alert",
                "routine",
            ),
        )
        scores = pd.DataFrame(
            {
                "filing_id": frame["filing_id"].to_numpy(),
                "ein": frame["ein"].to_numpy(),
                "tax_year": frame["tax_year"].to_numpy(),
                "risk_score": risk,
                **{f"{name}_probability": calibrated[:, c] for c, name in enumerate(BRANCHES)},
                "branch_disagreement": disagreement,
                "routing": routing,
            }
        )
        scores["review_rank"] = scores["risk_score"].rank(ascending=False, method="first").astype(int)
        if not include_explanations:
            return scores, []
        return scores, self._explain(frame, risk, logits, calibrated, routing)

    def _explain(
        self,
        frame: pd.DataFrame,
        risk: np.ndarray,
        logits: np.ndarray,
        calibrated: np.ndarray,
        routing: np.ndarray,
    ) -> list[dict[str, Any]]:
        k = self.settings.top_k_reasons
        structured_branch = self.branches_["structured_temporal"]
        graph_branch = self.branches_["graph"]
        structured = structured_branch.contributions(frame)
        graph = graph_branch.contributions(frame)
        tokens = self.branches_["text"].top_tokens(frame, k)
        weights = dict(zip(BRANCHES, self.fusion_weights_))

        def reasons(branch: _TabularBranch, contributions: np.ndarray, row: int, weight: float) -> list[dict[str, Any]]:
            order = np.argsort(-np.abs(contributions[row]))[:k]
            items = []
            for column in order:
                contribution = float(contributions[row, column])
                if abs(contribution) < 1e-6:
                    continue
                feature = branch.features[column]
                items.append(
                    {
                        "feature": feature,
                        "value": round(float(raw[feature][row]), 6),
                        "contribution": round(contribution, 4),
                        "fused_contribution": round(contribution * weight, 4),
                        "direction": "raises priority" if contribution > 0 else "lowers priority",
                        "family": FEATURE_FAMILIES.get(feature, "other"),
                        "description": FEATURE_DESCRIPTIONS.get(feature, feature),
                    }
                )
            return items

        raw = {
            feature: frame[feature].to_numpy(dtype=float) for feature in [*STRUCTURED_MODEL_FEATURES, *GRAPH_FEATURES]
        }
        explanations = []
        for row in range(len(frame)):
            fusion = {
                name: {
                    "probability": round(float(calibrated[row, c]), 4),
                    "logit": round(float(logits[row, c]), 4),
                    "fusion_weight": round(float(weights[name]), 4),
                    "contribution": round(float(weights[name] * logits[row, c]), 4),
                }
                for c, name in enumerate(BRANCHES)
            }
            explanations.append(
                {
                    "filing_id": frame["filing_id"].iat[row],
                    "ein": frame["ein"].iat[row],
                    "tax_year": int(frame["tax_year"].iat[row]),
                    "risk_score": round(float(risk[row]), 6),
                    "routing": str(routing[row]),
                    "fusion": fusion,
                    "fusion_intercept": round(float(self.fusion_intercept_), 4),
                    "dominant_branch": max(fusion, key=lambda name: fusion[name]["contribution"]),
                    "structured_temporal_reasons": reasons(
                        structured_branch, structured, row, weights["structured_temporal"]
                    ),
                    "text_reasons": tokens[row],
                    "graph_reasons": reasons(graph_branch, graph, row, weights["graph"]),
                    "model_version": self.metadata.get("model_version"),
                    "training_fingerprint": self.metadata.get("training_fingerprint"),
                    "interpretation": INTERPRETATION,
                }
            )
        return explanations

    def top_reason_families(self, explanation: dict[str, Any], k: int = 1) -> list[str]:
        """Families of the k largest positive fused contributions across all branches."""
        candidates: list[tuple[float, str]] = []
        for item in explanation["structured_temporal_reasons"] + explanation["graph_reasons"]:
            if item["fused_contribution"] > 0:
                candidates.append((item["fused_contribution"], item["family"]))
        text_weight = explanation["fusion"]["text"]["fusion_weight"]
        for item in explanation["text_reasons"]:
            if item["contribution"] > 0:
                candidates.append((item["contribution"] * text_weight, "text"))
        candidates.sort(reverse=True)
        return [family for _, family in candidates[:k]]

    # ------------------------------------------------------------------ reporting
    def evaluate(
        self, filings: pd.DataFrame, relations: pd.DataFrame | None = None, *, review_budget: float = 0.10
    ) -> dict[str, Any]:
        validated = validate_filings(filings, require_label=True)
        scores, _ = self.predict(validated.drop(columns="label"), relations, include_explanations=False)
        merged = scores.merge(validated[["filing_id", "label"]], on="filing_id")
        metrics = binary_metrics(merged["label"], merged["risk_score"])
        metrics.update(review_budget_metrics(merged["label"], merged["risk_score"], review_budget))
        metrics["interpretation"] = INTERPRETATION
        return metrics

    def global_importance(self) -> pd.DataFrame:
        """Per-feature strength scaled by the branch fusion weight.

        Linear branches report the standardized coefficient; additive (spline) branches
        report the standard deviation of the feature's contribution over training data.
        """
        self._check_fitted()
        rows = []
        weights = dict(zip(BRANCHES, self.fusion_weights_))
        for name in ("structured_temporal", "graph"):
            branch = self.branches_[name]
            if isinstance(branch, _AdditiveBranch):
                spread = self._contribution_spread_[name]
                for feature, value in zip(branch.features, spread):
                    rows.append(
                        {
                            "branch": name,
                            "feature": feature,
                            "family": FEATURE_FAMILIES.get(feature, "other"),
                            "coefficient": float(value),
                            "fused_weight": float(value * weights[name]),
                        }
                    )
                continue
            for feature, coef in zip(branch.features, branch.model_.coef_[0]):
                rows.append(
                    {
                        "branch": name,
                        "feature": feature,
                        "family": FEATURE_FAMILIES.get(feature, "other"),
                        "coefficient": float(coef),
                        "fused_weight": float(coef * weights[name]),
                    }
                )
        text = self.branches_["text"]
        if text.enabled_:
            coef = text.model_.coef_[0]
            for index in np.argsort(-np.abs(coef))[:25]:
                rows.append(
                    {
                        "branch": "text",
                        "feature": str(text.vocabulary_[index]),
                        "family": "text",
                        "coefficient": float(coef[index]),
                        "fused_weight": float(coef[index] * weights["text"]),
                    }
                )
        frame = pd.DataFrame(rows)
        return frame.reindex(frame["fused_weight"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        self._check_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target, compress=3)
        write_artifact_manifest(
            target,
            {
                "kind": "risk_screening_model",
                **{key: self.metadata.get(key) for key in ("model_version", "training_rows", "training_fingerprint")},
            },
        )
        return target

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> RiskScreeningModel:
        """Load a model after verifying its SHA-256 manifest. Only load artifacts you trust."""
        if verify:
            verify_artifact_manifest(path)
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not contain a RiskScreeningModel")
        return model
