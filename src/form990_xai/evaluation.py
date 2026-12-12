"""Leakage-aware evaluation: calibration, review-budget metrics, rolling-origin backtests."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .utils import write_json


@dataclass(frozen=True)
class TemporalFold:
    train_years: tuple[int, ...]
    test_year: int


def expected_calibration_error(y_true: Sequence[float], probabilities: Sequence[float], bins: int = 10) -> float:
    """Equal-width ECE: sum over bins of |bin share| * |observed rate - mean probability|."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        mask = indices == b
        if mask.any():
            error += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(error)


def review_budget_metrics(
    y_true: Sequence[float], scores: Sequence[float], budget: float | int = 0.10
) -> dict[str, float]:
    """Precision/recall if reviewers can only open the top ``budget`` share (or count) of records."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    n = len(y)
    if n == 0:
        raise ValueError("review_budget_metrics needs at least one record")
    if isinstance(budget, (int, np.integer)) and not isinstance(budget, bool) and budget >= 1:
        count = int(min(budget, n))
    else:
        if not 0 < float(budget) <= 1:
            raise ValueError("budget must be a fraction in (0, 1] or a positive record count")
        count = max(1, int(math.ceil(float(budget) * n)))
    order = np.argsort(-s, kind="mergesort")[:count]
    found = float(y[order].sum())
    positives = float(y.sum())
    base_rate = positives / n if n else 0.0
    precision = found / count
    return {
        "budget": float(budget),
        "review_count": count,
        "positives_found": int(found),
        "total_positives": int(positives),
        "precision_at_budget": precision,
        "recall_at_budget": found / positives if positives else float("nan"),
        "lift_at_budget": precision / base_rate if base_rate else float("nan"),
    }


def binary_metrics(y_true: Sequence[float], probabilities: Sequence[float]) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    both = len(np.unique(y)) == 2
    return {
        "rows": len(y),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "average_precision": float(average_precision_score(y, p)) if both else float("nan"),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "expected_calibration_error": expected_calibration_error(y, p),
    }


def bootstrap_interval(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: Sequence[float],
    scores: Sequence[float],
    *,
    groups: Sequence[Any] | None = None,
    n_boot: int = 500,
    alpha: float = 0.05,
    random_state: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI; resamples whole organizations when ``groups`` is given."""
    y = np.asarray(y_true)
    s = np.asarray(scores)
    rng = np.random.default_rng(random_state)
    if groups is None:
        unit_ids = np.arange(len(y))
        members = {i: np.array([i]) for i in unit_ids}
    else:
        frame = pd.DataFrame({"g": np.asarray(groups)})
        members = {key: np.asarray(idx) for key, idx in frame.groupby("g").indices.items()}
        unit_ids = np.array(list(members))
    values = []
    for _ in range(n_boot):
        draw = rng.choice(len(unit_ids), size=len(unit_ids), replace=True)
        idx = np.concatenate([members[unit_ids[d]] for d in draw])
        if len(np.unique(y[idx])) < 2:
            continue
        values.append(metric(y[idx], s[idx]))
    if not values:
        return (float("nan"), float("nan"))
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def rolling_origin_folds(filings: pd.DataFrame, min_train_years: int = 3) -> list[TemporalFold]:
    """Expanding-window folds: train on all years before ``test_year``; never on later years."""
    years = sorted(int(year) for year in pd.Series(filings["tax_year"]).dropna().unique())
    if min_train_years < 1:
        raise ValueError("min_train_years must be at least 1")
    folds = [
        TemporalFold(train_years=tuple(years[:position]), test_year=years[position])
        for position in range(min_train_years, len(years))
    ]
    if not folds:
        raise ValueError(f"need more than {min_train_years} distinct tax years for a backtest; found {years}")
    return folds


def subgroup_metrics(frame: pd.DataFrame, group_column: str, *, min_rows: int = 20) -> list[dict[str, Any]]:
    """Per-subgroup metrics from a frame with ``label`` and ``risk_score`` columns."""
    rows = []
    for key, group in frame.groupby(group_column):
        if len(group) < min_rows:
            continue
        metrics = binary_metrics(group["label"], group["risk_score"])
        rows.append({"group": str(key), "column": group_column, **metrics})
    return rows


def size_band(revenue: pd.Series) -> pd.Series:
    bins = [-np.inf, 5e5, 5e6, 5e7, np.inf]
    labels = ["<$0.5M", "$0.5M-$5M", "$5M-$50M", ">$50M"]
    return pd.cut(revenue.astype(float), bins=bins, labels=labels).astype(str)


@dataclass
class BacktestReport:
    folds: list[dict[str, Any]]
    pooled: dict[str, Any]
    subgroups: list[dict[str, Any]] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    predictions: pd.DataFrame | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("predictions", None)
        return payload

    def write(self, output_dir: str | Path) -> dict[str, str]:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        outputs = {"backtest_report": str(write_json(directory / "backtest_report.json", self.to_dict()))}
        if self.predictions is not None:
            path = directory / "backtest_predictions.csv"
            self.predictions.to_csv(path, index=False)
            outputs["backtest_predictions"] = str(path)
        return outputs


def run_backtest(
    filings: pd.DataFrame,
    relations: pd.DataFrame | None = None,
    *,
    settings: Any | None = None,
    min_train_years: int = 3,
    review_budget: float = 0.10,
) -> BacktestReport:
    """Expanding-window, out-of-time backtest of :class:`~form990_xai.model.RiskScreeningModel`.

    Relations are filtered per fold to the years the model is allowed to see, and test-year
    relations are only used as *inputs* for scoring that year (never for fitting).
    """
    from .model import ModelSettings, RiskScreeningModel  # local import avoids a cycle
    from .schema import validate_filings, validate_relations

    frame = validate_filings(filings, require_label=True)
    edges = validate_relations(relations)
    settings = settings or ModelSettings()
    fold_rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    for fold in rolling_origin_folds(frame, min_train_years):
        train = frame.loc[frame["tax_year"].isin(fold.train_years)]
        test = frame.loc[frame["tax_year"] <= fold.test_year]
        if train["label"].nunique() < 2 or frame.loc[frame["tax_year"] == fold.test_year, "label"].nunique() < 2:
            fold_rows.append({"test_year": fold.test_year, "skipped": "fold lacks both label classes"})
            continue
        train_edges = edges.loc[edges["tax_year"].isin(fold.train_years)] if not edges.empty else edges
        test_edges = edges.loc[edges["tax_year"] <= fold.test_year] if not edges.empty else edges
        model = RiskScreeningModel(settings).fit(train, train_edges)
        scores, _ = model.predict(test.drop(columns="label"), test_edges, include_explanations=False)
        scores = scores.loc[scores["tax_year"] == fold.test_year].merge(
            frame[["filing_id", "label", "ntee_code", "total_revenue"]], on="filing_id"
        )
        metrics = binary_metrics(scores["label"], scores["risk_score"])
        metrics.update(review_budget_metrics(scores["label"], scores["risk_score"], review_budget))
        fold_rows.append({"train_years": list(fold.train_years), "test_year": fold.test_year, **metrics})
        predictions.append(scores.assign(test_year=fold.test_year))
    if not predictions:
        raise ValueError("no backtest fold had both label classes in training and test years")
    pooled_frame = pd.concat(predictions, ignore_index=True)
    pooled = binary_metrics(pooled_frame["label"], pooled_frame["risk_score"])
    pooled.update(review_budget_metrics(pooled_frame["label"], pooled_frame["risk_score"], review_budget))
    pooled["roc_auc_ci95"] = bootstrap_interval(
        lambda y, s: roc_auc_score(y, s),
        pooled_frame["label"],
        pooled_frame["risk_score"],
        groups=pooled_frame["ein"],
        n_boot=300,
    )
    pooled_frame["ntee_major"] = pooled_frame["ntee_code"].str[:1].replace("", "?")
    pooled_frame["size_band"] = size_band(pooled_frame["total_revenue"])
    subgroups = subgroup_metrics(pooled_frame, "ntee_major") + subgroup_metrics(pooled_frame, "size_band")
    settings_dict = settings.to_dict() if hasattr(settings, "to_dict") else dict(settings)
    return BacktestReport(
        folds=fold_rows,
        pooled=pooled,
        subgroups=subgroups,
        settings={"model": settings_dict, "min_train_years": min_train_years, "review_budget": review_budget},
        predictions=pooled_frame,
    )
