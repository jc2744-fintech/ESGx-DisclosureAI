"""Config-driven, reproducible experiments (YAML or JSON).

Example config::

    name: synthetic-baseline
    random_state: 7
    data: {kind: synthetic, organizations: 400, years: [2019, 2020, 2021, 2022, 2023, 2024]}
    model: {stacking_folds: 5}
    evaluation: {min_train_years: 3, review_budget: 0.10}
    output_dir: runs

``output_dir`` is resolved relative to the config file. Every run writes a dataset manifest,
backtest report, drift summary, final model (+ checksum manifest), HTML report, and a run
manifest that records config hash and environment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from jinja2 import Environment, PackageLoader, select_autoescape

from . import INTERPRETATION, __version__
from .drift import analyze_drift
from .evaluation import run_backtest
from .model import ModelSettings, RiskScreeningModel
from .provenance import build_dataset_manifest, environment_snapshot
from .real_demo import load_filings, load_relations
from .schema import validate_filings, validate_relations
from .synthetic import generate_synthetic_dataset
from .utils import utc_now_iso, write_json


def load_config(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    config = json.loads(text) if str(path).endswith(".json") else yaml.safe_load(text)
    if not isinstance(config, dict):
        raise ValueError("experiment config must be a mapping")
    return config


def _load_data(config: dict[str, Any], base: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    data = dict(config.get("data") or {"kind": "synthetic"})
    kind = data.get("kind", "synthetic")
    if kind == "synthetic":
        filings, relations = generate_synthetic_dataset(
            organizations=int(data.get("organizations", 300)),
            years=tuple(data.get("years", (2019, 2020, 2021, 2022, 2023, 2024))),
            random_state=int(data.get("random_state", config.get("random_state", 0))),
        )
        return validate_filings(filings), validate_relations(relations), {"kind": "synthetic", **data}
    if kind == "csv":
        filings = load_filings(base / data["filings"])
        relations = load_relations(base / data["relations"]) if data.get("relations") else validate_relations(None)
        return filings, relations, {"kind": "csv", **data}
    raise ValueError(f"unknown data kind {kind!r}; use 'synthetic' or 'csv'")


def run_experiment(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    base = config_path.parent
    name = str(config.get("name", config_path.stem))
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    run_id = f"{name}-{config_hash[:10]}"
    output = (base / str(config.get("output_dir", "runs")) / run_id).resolve()
    output.mkdir(parents=True, exist_ok=True)

    filings, relations, data_info = _load_data(config, base)
    model_config = dict(config.get("model") or {})
    model_config.setdefault("random_state", int(config.get("random_state", 42)))
    settings = ModelSettings.from_dict(model_config)
    evaluation = dict(config.get("evaluation") or {})
    min_train_years = int(evaluation.get("min_train_years", 3))
    budget = float(evaluation.get("review_budget", 0.10))

    outputs: dict[str, str] = {}
    manifest = build_dataset_manifest(
        dataset_name=name, filings=filings, relations=relations, parser_version=str(filings["parser_version"].iloc[0])
    )
    outputs["dataset_manifest"] = str(manifest.write(output / "dataset_manifest.json"))

    backtest = run_backtest(
        filings, relations, settings=settings, min_train_years=min_train_years, review_budget=budget
    )
    outputs.update(backtest.write(output))

    latest_year = int(filings["tax_year"].max())
    history = filings.loc[filings["tax_year"] < latest_year]
    latest = filings.loc[filings["tax_year"] == latest_year]
    edges_history = relations.loc[relations["tax_year"] < latest_year] if not relations.empty else relations
    edges_latest = relations.loc[relations["tax_year"] == latest_year] if not relations.empty else relations
    drift = analyze_drift(
        history.drop(columns="label", errors="ignore"),
        latest.drop(columns="label", errors="ignore"),
        edges_history,
        edges_latest,
    )
    outputs.update(drift.write(output))

    model = RiskScreeningModel(settings).fit(history, edges_history)
    outputs["model"] = str(model.save(output / "model.joblib"))
    importance = model.global_importance()
    importance.to_csv(output / "global_importance.csv", index=False)
    outputs["global_importance"] = str(output / "global_importance.csv")

    pooled = backtest.pooled
    environment = Environment(
        loader=PackageLoader("form990_xai", "templates"), autoescape=select_autoescape(["html", "j2"])
    )
    html = environment.get_template("experiment_report.html.j2").render(
        name=name,
        run_id=run_id,
        created_at=utc_now_iso(),
        version=__version__,
        dataset_kind=data_info["kind"],
        headline=[
            ("rows", f"{len(filings):,}"),
            ("organizations", f"{filings['ein'].nunique():,}"),
            ("pooled AUROC", f"{pooled['roc_auc']:.3f}"),
            ("pooled AUPRC", f"{pooled['average_precision']:.3f}"),
            (f"recall @ {budget:.0%} budget", f"{pooled['recall_at_budget']:.3f}"),
            ("ECE", f"{pooled['expected_calibration_error']:.3f}"),
        ],
        folds=backtest.folds,
        subgroups=backtest.subgroups,
        fusion_weights=model.metadata["stacking"]["fusion_weights"],
        importance=importance.head(15).to_dict("records"),
        drift=drift.summary,
        drift_rows=drift.feature_metrics.head(12).to_dict("records"),
        interpretation=INTERPRETATION,
    )
    html_path = output / "report.html"
    html_path.write_text(html, encoding="utf-8")
    outputs["html_report"] = str(html_path)

    run_manifest = {
        "name": name,
        "run_id": run_id,
        "created_at": utc_now_iso(),
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "config": config,
        "data": data_info,
        "dataset_fingerprints": manifest.fingerprints,
        "headline_metrics": {
            k: pooled[k]
            for k in (
                "roc_auc",
                "average_precision",
                "recall_at_budget",
                "precision_at_budget",
                "brier_score",
                "expected_calibration_error",
            )
        },
        "environment": environment_snapshot(),
        "interpretation": INTERPRETATION,
    }
    run_manifest_path = output / "run_manifest.json"
    outputs["run_manifest"] = str(run_manifest_path)
    run_manifest["outputs"] = outputs
    write_json(run_manifest_path, run_manifest)
    return run_manifest
