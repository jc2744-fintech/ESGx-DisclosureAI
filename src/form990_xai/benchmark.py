"""TaxGuard-Bench: a reproducible benchmark for explainable Form 990 review prioritization.

Protocol (see ``docs/BENCHMARK.md``)
-----------------------------------
* Cohorts: synthetic, fictional organizations with **planted, typed mechanisms**
  (financial, temporal, narrative and network), benign decoys, 3% label noise and an
  unbalanced panel. One cohort per seed.
* Split: out-of-time. Fit on tax years ``<= train_through``; evaluate on later years.
  Every model sees only backward-looking features.
* Tracks: label-free (rules, anomaly), weak labels only, and supervised.
* Metrics: AUROC, AUPRC, precision/recall at review budgets, calibration (ECE, Brier),
  per-mechanism recall, decoy false-alarm rate, explanation hit-rate against the planted
  mechanism, deletion faithfulness, label-noise robustness, and throughput.

Synthetic results validate the *pipeline and the explanation machinery*; they are not
claims about real-world detection performance.
"""

from __future__ import annotations

import json
import os
import platform
import re
import tempfile
import time
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

from . import __version__
from .anomaly import ExplainableAnomalyDetector
from .evaluation import binary_metrics, review_budget_metrics
from .features import ALL_NUMERIC_FEATURES, GRAPH_FEATURES, NARRATIVE_COLUMN, build_model_frame
from .model import STRUCTURED_MODEL_FEATURES, ModelSettings, RiskScreeningModel, _TabularBranch, _TextBranch
from .provenance import environment_snapshot
from .schema import validate_filings
from .synthetic import MECHANISM_FAMILIES, MECHANISMS, generate_synthetic_benchmark
from .utils import sigmoid, utc_now_iso, write_json
from .weak_supervision import apply_review_signals
from .xml_parser import parse_xml_archive, render_filing_xml

METHODS: list[tuple[str, str, str]] = [
    ("rules", "Rules (11 LFs, noisy-OR)", "none"),
    ("isolation_forest", "Isolation Forest + robust-z", "none"),
    ("fusion_weak", "TaxGuard fusion, weak labels", "weak"),
    ("structured_lr", "Structured + temporal LR", "gold"),
    ("text_lr", "Narrative TF-IDF LR", "gold"),
    ("graph_lr", "Graph-feature LR", "gold"),
    ("hgb", "Gradient boosting (black box)", "gold"),
    ("fusion", "TaxGuard fusion", "gold"),
    ("deep", "TaxGuard deep multimodal", "gold"),
]
METHOD_LABELS = {key: label for key, label, _ in METHODS}
METHOD_SUPERVISION = {key: kind for key, _, kind in METHODS}
NOT_PROBABILITIES = {"isolation_forest"}


@dataclass
class BenchmarkConfig:
    organizations: int = 1500
    years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024)
    train_through: int = 2022
    seeds: tuple[int, ...] = (100, 101, 102, 103, 104)  # held out: never used during development
    budgets: tuple[float, ...] = (0.05, 0.10, 0.20)
    primary_budget: float = 0.10
    include_deep: bool = True
    deep_epochs: int = 30
    noise_levels: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)
    noise_seed: int = 100
    throughput_returns: int = 2000
    faithfulness_rows: int = 300
    figures: bool = True

    @classmethod
    def quick(cls) -> BenchmarkConfig:
        return cls(
            organizations=300,
            seeds=(0,),
            include_deep=False,
            noise_levels=(0.0, 0.2),
            throughput_returns=200,
            faithfulness_rows=60,
            figures=False,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchmarkConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for key in ("years", "seeds", "budgets", "noise_levels"):
            if key in payload:
                payload[key] = tuple(payload[key])
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _SeedResult:
    seed: int
    cohort: dict[str, Any]
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    mechanism_recall: dict[str, dict[str, float]] = field(default_factory=dict)
    false_alarms: dict[str, dict[str, float]] = field(default_factory=dict)
    explanation_hits: dict[str, dict[str, float]] = field(default_factory=dict)
    ablations: dict[str, dict[str, float]] = field(default_factory=dict)
    faithfulness: dict[str, float] = field(default_factory=dict)
    budget_curves: dict[str, list[float]] = field(default_factory=dict)


def _deep_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def _top_mask(scores: np.ndarray, budget: float) -> np.ndarray:
    count = max(1, int(np.ceil(budget * len(scores))))
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="mergesort")[:count]] = True
    return mask


class _SingleBranch:
    """One branch of the fusion model, trained alone (unweighted, so outputs are probabilities)."""

    def __init__(self, kind: str, seed: int) -> None:
        settings = ModelSettings(class_weight=None, random_state=seed)
        if kind == "text":
            self.branch = _TextBranch(settings)
        else:
            features = STRUCTURED_MODEL_FEATURES if kind == "structured" else GRAPH_FEATURES
            self.branch = _TabularBranch(features, settings.tabular_C, None, seed, settings.z_clip)

    def fit(self, frame: pd.DataFrame) -> _SingleBranch:
        self.branch.fit(frame, frame["label"].to_numpy(dtype=int))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return sigmoid(self.branch.decision(frame))


def _families_rules(explanations_json: str) -> list[str]:
    items = [item for item in json.loads(explanations_json) if item["vote"] == "review"]
    items.sort(key=lambda item: -item["confidence"])
    return [item["family"] for item in items]


def _families_anomaly(reasons_json: str) -> list[str]:
    return [item["family"] for item in json.loads(reasons_json)]


def _hit_rates(families: list[list[str]], mechanisms: list[str]) -> dict[str, float]:
    hits1 = [bool(f[:1]) and f[0] in MECHANISM_FAMILIES[m] for f, m in zip(families, mechanisms)]
    hits3 = [any(x in MECHANISM_FAMILIES[m] for x in f[:3]) for f, m in zip(families, mechanisms)]
    return {
        "top1_hit_rate": float(np.mean(hits1)) if hits1 else float("nan"),
        "top3_hit_rate": float(np.mean(hits3)) if hits3 else float("nan"),
        "explained_rows": len(families),
    }


def _deletion_test(
    model: RiskScreeningModel,
    test: pd.DataFrame,
    rows: np.ndarray,
    explanations: list[dict[str, Any]],
    medians: pd.Series,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Replace each record's top-3 positive reasons with training medians vs. 3 random features."""
    base = model.predict_frame(test.iloc[rows], include_explanations=False)[0]["risk_score"].to_numpy()
    top = test.iloc[rows].copy()
    rand = test.iloc[rows].copy()
    candidates = [*STRUCTURED_MODEL_FEATURES, *GRAPH_FEATURES]
    text_weight = model.metadata["stacking"]["fusion_weights"]["text"]
    for position, explanation in enumerate(explanations):
        reasons = [
            (r["fused_contribution"], "feature", r["feature"])
            for r in explanation["structured_temporal_reasons"] + explanation["graph_reasons"]
            if r["fused_contribution"] > 0
        ]
        reasons += [
            (t["contribution"] * text_weight, "token", t["token"])
            for t in explanation["text_reasons"]
            if t["contribution"] > 0
        ]
        reasons.sort(reverse=True)
        chosen = reasons[:3]
        index = top.index[position]
        for _, kind, name in chosen:
            if kind == "feature":
                top.at[index, name] = medians[name]
            else:
                pattern = r"\b" + r"\s+".join(map(re.escape, name.split())) + r"\b"
                top.at[index, NARRATIVE_COLUMN] = re.sub(pattern, " ", top.at[index, NARRATIVE_COLUMN], flags=re.I)
        used = {name for _, kind, name in chosen if kind == "feature"}
        pool = [c for c in candidates if c not in used]
        for name in rng.choice(pool, size=min(3, len(pool)), replace=False):
            rand.at[index, name] = medians[name]
    removed_top = model.predict_frame(top, include_explanations=False)[0]["risk_score"].to_numpy()
    removed_random = model.predict_frame(rand, include_explanations=False)[0]["risk_score"].to_numpy()
    return {
        "rows": len(rows),
        "base_score": float(base.mean()),
        "drop_top3_reasons": float((base - removed_top).mean()),
        "drop_random3_features": float((base - removed_random).mean()),
        "flipped_below_threshold_top3": float((removed_top < model.review_threshold_).mean()),
        "flipped_below_threshold_random3": float((removed_random < model.review_threshold_).mean()),
    }


def _run_seed(config: BenchmarkConfig, seed: int, progress: Callable[[str], None]) -> _SeedResult:
    cohort = generate_synthetic_benchmark(config.organizations, config.years, seed)
    filings = validate_filings(cohort.filings)
    relations = cohort.relations
    frame = build_model_frame(filings, relations)
    truth = cohort.truth.set_index("filing_id").loc[frame["filing_id"]].reset_index()
    train_mask = (frame["tax_year"] <= config.train_through).to_numpy()
    test_mask = ~train_mask
    train = frame.loc[train_mask].reset_index(drop=True)
    test = frame.loc[test_mask].reset_index(drop=True)
    test_truth = truth.loc[test_mask].reset_index(drop=True)
    y = test["label"].to_numpy(dtype=int)
    result = _SeedResult(
        seed=seed,
        cohort={
            **cohort.metadata,
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "test_positive_rate": float(y.mean()),
        },
    )
    scores: dict[str, np.ndarray] = {}
    timing: dict[str, tuple[float, float]] = {}
    families: dict[str, list[list[str]]] = {}

    def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
        start = time.perf_counter()
        value = fn()
        return value, time.perf_counter() - start

    weak, seconds = timed(lambda: apply_review_signals(filings, relations, model_frame=frame))
    scores["rules"] = weak.labels["weak_probability"].to_numpy()[test_mask]
    timing["rules"] = (0.0, seconds)
    rule_explanations = weak.labels["signal_explanations_json"].to_numpy()[test_mask]

    detector, fit_s = timed(lambda: ExplainableAnomalyDetector(random_state=seed).fit_frame(train))
    anomaly, score_s = timed(lambda: detector.score_frame(test))
    scores["isolation_forest"] = anomaly["anomaly_score"].to_numpy()
    timing["isolation_forest"] = (fit_s, score_s)

    weak_train = train.copy()
    weak_train["label"] = (weak.labels["weak_label"].to_numpy()[train_mask] == 1).astype(int)
    weak_model, fit_s = timed(lambda: RiskScreeningModel(ModelSettings(random_state=seed)).fit_frame(weak_train))
    out, score_s = timed(lambda: weak_model.predict_frame(test, include_explanations=False))
    scores["fusion_weak"] = out[0]["risk_score"].to_numpy()
    timing["fusion_weak"] = (fit_s, score_s)

    for key, kind in (("structured_lr", "structured"), ("text_lr", "text"), ("graph_lr", "graph")):
        branch, fit_s = timed(lambda kind=kind: _SingleBranch(kind, seed).fit(train))
        values, score_s = timed(lambda branch=branch: branch.predict(test))
        scores[key] = values
        timing[key] = (fit_s, score_s)

    hgb = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    _, fit_s = timed(lambda: hgb.fit(train[ALL_NUMERIC_FEATURES].to_numpy(), train["label"].to_numpy(dtype=int)))
    values, score_s = timed(lambda: hgb.predict_proba(test[ALL_NUMERIC_FEATURES].to_numpy())[:, 1])
    scores["hgb"] = values
    timing["hgb"] = (fit_s, score_s)

    fusion, fit_s = timed(lambda: RiskScreeningModel(ModelSettings(random_state=seed)).fit_frame(train))
    (fusion_scores, fusion_explanations), score_s = timed(lambda: fusion.predict_frame(test, include_explanations=True))
    scores["fusion"] = fusion_scores["risk_score"].to_numpy()
    timing["fusion"] = (fit_s, score_s)
    result.cohort["fusion_weights"] = fusion.metadata["stacking"]["fusion_weights"]

    ablation_inputs = {
        "full model (spline GAM branches)": (ModelSettings(random_state=seed), lambda f: f),
        "linear instead of spline branches": (ModelSettings(random_state=seed, tabular_model="linear"), lambda f: f),
        "without narrative text": (ModelSettings(random_state=seed), lambda f: f.assign(**{NARRATIVE_COLUMN: ""})),
        "without graph features": (
            ModelSettings(random_state=seed),
            lambda f: f.assign(**dict.fromkeys(GRAPH_FEATURES, 0.0)),
        ),
        "structured + temporal only": (
            ModelSettings(random_state=seed),
            lambda f: f.assign(**{NARRATIVE_COLUMN: ""}, **dict.fromkeys(GRAPH_FEATURES, 0.0)),
        ),
    }
    for name, (settings, transform) in ablation_inputs.items():
        variant = (
            scores["fusion"]
            if name.startswith("full")
            else RiskScreeningModel(settings)
            .fit_frame(transform(train))
            .predict_frame(transform(test), include_explanations=False)[0]["risk_score"]
            .to_numpy()
        )
        result.ablations[name] = {
            "average_precision": binary_metrics(y, variant)["average_precision"],
            "roc_auc": binary_metrics(y, variant)["roc_auc"],
            "recall_at_10": review_budget_metrics(y, variant, 0.10)["recall_at_budget"],
        }

    if config.include_deep and _deep_available():
        from .deep.train import DeepMultimodalRiskModel, DeepSettings

        train_relations = relations.loc[relations["tax_year"] <= config.train_through]
        deep_model, fit_s = timed(
            lambda: DeepMultimodalRiskModel(DeepSettings(epochs=config.deep_epochs, seed=seed)).fit(
                filings.loc[train_mask], train_relations
            )
        )
        deep_scores, score_s = timed(lambda: deep_model.predict(filings, relations))
        aligned = deep_scores.set_index("filing_id").loc[test["filing_id"], "risk_score"].to_numpy()
        scores["deep"] = aligned
        timing["deep"] = (fit_s, score_s)
        result.cohort["deep_epochs_run"] = deep_model.metadata["epochs_run"]

    budget = config.primary_budget
    clean = test_truth["clean_label"].to_numpy(dtype=int)
    mechanisms = test_truth["mechanisms"].fillna("").to_numpy()
    decoy = test_truth["decoy"].fillna("").to_numpy()
    grid = np.round(np.linspace(0.01, 0.5, 50), 4)
    carries = {m: np.array([m in item.split("|") for item in mechanisms]) for m in MECHANISMS}
    for key, values in scores.items():
        metrics = binary_metrics(
            y,
            np.clip(values, 0, 1)
            if key not in NOT_PROBABILITIES
            else (values - values.min()) / max(np.ptp(values), 1e-12),
        )
        if key in NOT_PROBABILITIES:
            for name in ("brier_score", "log_loss", "expected_calibration_error"):
                metrics[name] = float("nan")
        for level in config.budgets:
            at = review_budget_metrics(y, values, level)
            tag = f"{int(round(level * 100))}"
            metrics[f"precision_at_{tag}"] = at["precision_at_budget"]
            metrics[f"recall_at_{tag}"] = at["recall_at_budget"]
        metrics["fit_seconds"], metrics["score_seconds"] = timing[key]
        metrics["rows_per_second"] = len(values) / max(timing[key][1], 1e-9)
        result.metrics[key] = metrics
        top = _top_mask(values, budget)
        result.mechanism_recall[key] = {
            m: float(top[(clean == 1) & carries[m]].mean()) for m in MECHANISMS if ((clean == 1) & carries[m]).any()
        }
        negatives = clean == 0
        result.false_alarms[key] = {
            "decoy_flag_rate": float(top[negatives & (decoy != "")].mean()),
            "plain_negative_flag_rate": float(top[negatives & (decoy == "")].mean()),
        }
        result.budget_curves[key] = [review_budget_metrics(y, values, float(b))["recall_at_budget"] for b in grid]
    result.cohort["budget_grid"] = grid.tolist()

    top = _top_mask(scores["fusion"], budget)
    single = np.array([m != "" and "|" not in m for m in mechanisms])
    true_positive_rows = np.flatnonzero(top & (clean == 1) & single)
    families["fusion"] = [fusion.top_reason_families(fusion_explanations[i], k=3) for i in true_positive_rows]
    result.explanation_hits["fusion"] = _hit_rates(families["fusion"], list(mechanisms[true_positive_rows]))
    for key, extractor in (
        ("rules", lambda i: _families_rules(rule_explanations[i])),
        ("isolation_forest", lambda i: _families_anomaly(anomaly["anomaly_reasons_json"].iat[i])),
    ):
        top_k = _top_mask(scores[key], budget)
        rows = np.flatnonzero(top_k & (clean == 1) & single)
        result.explanation_hits[key] = _hit_rates([extractor(i) for i in rows], list(mechanisms[rows]))

    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(top & (y == 1))
    sample = rng.choice(candidates, size=min(config.faithfulness_rows, len(candidates)), replace=False)
    medians = train[[*STRUCTURED_MODEL_FEATURES, *GRAPH_FEATURES]].median()
    result.faithfulness = _deletion_test(
        fusion, test, np.sort(sample), [fusion_explanations[i] for i in np.sort(sample)], medians, rng
    )
    progress(f"seed {seed}: " + ", ".join(f"{k} AUPRC {v['average_precision']:.3f}" for k, v in result.metrics.items()))
    return result


def _noise_sweep(config: BenchmarkConfig, progress: Callable[[str], None]) -> list[dict[str, Any]]:
    cohort = generate_synthetic_benchmark(config.organizations, config.years, config.noise_seed)
    frame = build_model_frame(validate_filings(cohort.filings), cohort.relations)
    train_mask = (frame["tax_year"] <= config.train_through).to_numpy()
    train = frame.loc[train_mask].reset_index(drop=True)
    test = frame.loc[~train_mask].reset_index(drop=True)
    y = test["label"].to_numpy(dtype=int)
    rows = []
    for level in config.noise_levels:
        rng = np.random.default_rng(1000 + int(level * 100))
        noisy = train.copy()
        flip = rng.random(len(noisy)) < level
        noisy["label"] = np.where(flip, 1 - noisy["label"], noisy["label"]).astype(int)
        fusion = RiskScreeningModel(ModelSettings(random_state=config.noise_seed)).fit_frame(noisy)
        structured = _SingleBranch("structured", config.noise_seed).fit(noisy)
        hgb = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, l2_regularization=1.0, early_stopping=True, random_state=config.noise_seed
        )
        hgb.fit(noisy[ALL_NUMERIC_FEATURES].to_numpy(), noisy["label"].to_numpy())
        for key, values in (
            ("fusion", fusion.predict_frame(test, include_explanations=False)[0]["risk_score"].to_numpy()),
            ("structured_lr", structured.predict(test)),
            ("hgb", hgb.predict_proba(test[ALL_NUMERIC_FEATURES].to_numpy())[:, 1]),
        ):
            metrics = binary_metrics(y, values)
            rows.append(
                {
                    "noise": level,
                    "method": key,
                    "average_precision": metrics["average_precision"],
                    "roc_auc": metrics["roc_auc"],
                    "recall_at_10": review_budget_metrics(y, values, 0.10)["recall_at_budget"],
                }
            )
        progress(f"label noise {level:.0%}: done")
    return rows


def _throughput(config: BenchmarkConfig) -> dict[str, Any]:
    cohort = generate_synthetic_benchmark(max(50, config.throughput_returns // 5), config.years, 0)
    filings = cohort.filings.head(config.throughput_returns)
    officers = cohort.relations.loc[cohort.relations["relation_type"] == "officer"]
    by_filing = {key: group for key, group in officers.groupby("source_filing_id")}
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "throughput.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
            for position, record in enumerate(filings.to_dict("records")):
                people = by_filing.get(record["filing_id"])
                roster = (
                    []
                    if people is None
                    else [
                        {"name": f"Synthetic Person {pid[-8:]}", "title": t, "amount": a}
                        for pid, t, a in zip(people["target_id"], people["title"], people["amount"])
                    ]
                )
                handle.writestr(f"{100000000000000000 + position}_public.xml", render_filing_xml(record, roster))
        start = time.perf_counter()
        bundle = parse_xml_archive(archive, entity_salt="benchmark-throughput-salt")
        parse_seconds = time.perf_counter() - start
        archive_bytes = archive.stat().st_size
    parsed = bundle.filings.set_index(["ein", "tax_year"])
    original = validate_filings(filings).set_index(["ein", "tax_year"])
    fields = [
        "total_revenue",
        "total_expenses",
        "total_assets",
        "total_liabilities",
        "net_assets",
        "contributions",
        "program_service_expenses",
        "management_expenses",
        "fundraising_expenses",
        "officer_compensation",
        "conflict_policy",
        "material_diversion",
        "voting_members",
        "independent_voting_members",
    ]
    joined = original[fields].join(parsed[fields], rsuffix="_parsed", how="inner")
    agreement = float(np.mean([np.allclose(joined[f].fillna(-1), joined[f + "_parsed"].fillna(-1)) for f in fields]))
    cell_agreement = float(
        np.mean([(np.isclose(joined[f].fillna(-1), joined[f + "_parsed"].fillna(-1))).mean() for f in fields])
    )
    full = generate_synthetic_benchmark(config.organizations, config.years, 0)
    start = time.perf_counter()
    frame = build_model_frame(full.filings, full.relations)
    feature_seconds = time.perf_counter() - start
    model = RiskScreeningModel().fit_frame(frame.loc[frame["tax_year"] <= config.train_through])
    start = time.perf_counter()
    model.predict_frame(frame, include_explanations=False)
    score_seconds = time.perf_counter() - start
    start = time.perf_counter()
    model.predict_frame(frame, include_explanations=True)
    explain_seconds = time.perf_counter() - start
    return {
        "xml_returns": len(filings),
        "xml_archive_bytes": int(archive_bytes),
        "xml_parse_seconds": parse_seconds,
        "xml_returns_per_second": len(filings) / parse_seconds,
        "xml_parse_failures": int(bundle.report["failed_returns"]),
        "xml_officers_extracted": len(bundle.officers),
        "xml_roundtrip_field_agreement": cell_agreement,
        "xml_roundtrip_fields_exact": agreement,
        "feature_rows": len(frame),
        "feature_rows_per_second": len(frame) / feature_seconds,
        "scoring_rows_per_second": len(frame) / score_seconds,
        "scoring_with_explanations_rows_per_second": len(frame) / explain_seconds,
    }


def _aggregate(seed_results: list[_SeedResult]) -> dict[str, Any]:
    keys = [key for key, _, _ in METHODS if any(key in r.metrics for r in seed_results)]
    summary: dict[str, Any] = {}
    for key in keys:
        metric_names = seed_results[0].metrics[key].keys()
        summary[key] = {}
        for name in metric_names:
            values = np.array([r.metrics[key][name] for r in seed_results if key in r.metrics], dtype=float)
            summary[key][name] = {
                "mean": float(np.nanmean(values)) if np.isfinite(values).any() else float("nan"),
                "std": float(np.nanstd(values)) if np.isfinite(values).any() else float("nan"),
                "values": values.tolist(),
            }
    return summary


def _mean_dict(items: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({k for item in items for k in item})
    return {k: float(np.nanmean([item.get(k, np.nan) for item in items])) for k in keys}


def _fmt(stat: dict[str, float], digits: int = 3) -> str:
    if not np.isfinite(stat["mean"]):
        return "—"
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def leaderboard_markdown(aggregate: dict[str, Any], budget_tag: str = "10") -> str:
    columns = [
        ("roc_auc", "AUROC"),
        ("average_precision", "AUPRC"),
        (f"recall_at_{budget_tag}", f"Recall@{budget_tag}%"),
        (f"precision_at_{budget_tag}", f"Precision@{budget_tag}%"),
        ("expected_calibration_error", "ECE ↓"),
        ("fit_seconds", "Fit (s)"),
    ]
    best = {}
    for name, _ in columns[:4]:
        best[name] = max(aggregate[key][name]["mean"] for key in aggregate)
    labels = {"none": "none", "weak": "weak (rules)", "gold": "reviewed"}
    lines = [
        "| Method | Labels | " + " | ".join(title for _, title in columns) + " |",
        "|---|---|" + "|".join(":---:" for _ in columns) + "|",
    ]
    for key in aggregate:
        cells = []
        for name, _ in columns:
            stat = aggregate[key][name]
            text = f"{stat['mean']:.1f}" if name == "fit_seconds" else _fmt(stat)
            if name in best and np.isclose(stat["mean"], best[name]):
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| {METHOD_LABELS[key]} | {labels[METHOD_SUPERVISION[key]]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_benchmark(
    config: BenchmarkConfig | None = None,
    output_dir: str | Path = "benchmarks/results",
    *,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    config = config or BenchmarkConfig()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed_results = [_run_seed(config, seed, progress) for seed in config.seeds]
    aggregate = _aggregate(seed_results)
    mechanism = {
        key: _mean_dict([r.mechanism_recall[key] for r in seed_results if key in r.mechanism_recall])
        for key in aggregate
    }
    false_alarms = {
        key: _mean_dict([r.false_alarms[key] for r in seed_results if key in r.false_alarms]) for key in aggregate
    }
    explanations = {
        key: _mean_dict([r.explanation_hits[key] for r in seed_results]) for key in seed_results[0].explanation_hits
    }
    faithfulness = _mean_dict([r.faithfulness for r in seed_results])
    ablations = {
        name: {
            metric: {
                "mean": float(np.mean([r.ablations[name][metric] for r in seed_results])),
                "std": float(np.std([r.ablations[name][metric] for r in seed_results])),
            }
            for metric in ("average_precision", "roc_auc", "recall_at_10")
        }
        for name in seed_results[0].ablations
    }
    curves = {
        key: np.mean([r.budget_curves[key] for r in seed_results if key in r.budget_curves], axis=0).tolist()
        for key in aggregate
    }
    noise = _noise_sweep(config, progress) if config.noise_levels else []
    progress("measuring throughput")
    throughput = _throughput(config)
    budget_tag = f"{int(round(config.primary_budget * 100))}"
    paired = {}
    if "fusion" in aggregate:
        for rival in ("hgb", "structured_lr", "rules", "isolation_forest"):
            if rival in aggregate:
                diff = np.array(aggregate["fusion"]["average_precision"]["values"]) - np.array(
                    aggregate[rival]["average_precision"]["values"]
                )
                paired[rival] = {
                    "mean_auprc_gain": float(diff.mean()),
                    "seeds_won": int((diff > 0).sum()),
                    "seeds": len(diff),
                }
    leaderboard = leaderboard_markdown(aggregate, budget_tag)
    results = {
        "benchmark": "TaxGuard-Bench",
        "version": "1.0",
        "package_version": __version__,
        "created_at": utc_now_iso(),
        "runtime_seconds": time.perf_counter() - started,
        "config": config.to_dict(),
        "environment": {**environment_snapshot(), "cpu_count": os.cpu_count(), "machine": platform.machine()},
        "cohorts": [r.cohort for r in seed_results],
        "methods": {key: {"label": METHOD_LABELS[key], "supervision": METHOD_SUPERVISION[key]} for key in aggregate},
        "aggregate": aggregate,
        "paired_vs_fusion": paired,
        "mechanism_recall_at_budget": mechanism,
        "false_alarms_at_budget": false_alarms,
        "explanation_hit_rates": explanations,
        "deletion_faithfulness": faithfulness,
        "ablations": ablations,
        "label_noise": noise,
        "budget_curves": {"grid": seed_results[0].cohort["budget_grid"], "recall": curves},
        "throughput": throughput,
        "caveat": "Synthetic cohorts validate the pipeline and explanation machinery; not real-world performance.",
    }
    write_json(output / "results.json", results)
    (output / "leaderboard.md").write_text(leaderboard + "\n", encoding="utf-8")
    pd.DataFrame(mechanism).T.rename(index=METHOD_LABELS).to_csv(output / "mechanism_recall.csv")
    pd.DataFrame(noise).to_csv(output / "label_noise.csv", index=False)
    if config.figures:
        try:
            from .benchmark_plots import render_all
        except ImportError:
            progress("figure module unavailable; skipping figures")
        else:
            render_all(results, output / "figures")
    results["leaderboard_markdown"] = leaderboard
    progress(f"TaxGuard-Bench finished in {results['runtime_seconds']:.0f}s")
    return results
