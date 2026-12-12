from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from form990_xai.benchmark import BenchmarkConfig, leaderboard_markdown, run_benchmark
from form990_xai.benchmark_plots import render_all
from form990_xai.synthetic import MECHANISMS, generate_synthetic_benchmark


@pytest.fixture(scope="module")
def quick_results(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    directory = tmp_path_factory.mktemp("bench")
    config = BenchmarkConfig.quick()
    config.organizations = 200
    config.throughput_returns = 60
    results = run_benchmark(config, directory, progress=lambda _: None)
    return results, directory


def test_quick_benchmark_produces_complete_results(quick_results: tuple[dict, Path]) -> None:
    _, directory = quick_results
    saved = json.loads((directory / "results.json").read_text())
    assert saved["benchmark"] == "TaxGuard-Bench"
    for key in ("rules", "isolation_forest", "hgb", "fusion", "fusion_weak"):
        assert 0.0 <= saved["aggregate"][key]["roc_auc"]["mean"] <= 1.0
    assert saved["throughput"]["xml_parse_failures"] == 0
    assert saved["throughput"]["xml_roundtrip_field_agreement"] == pytest.approx(1.0)
    assert saved["deletion_faithfulness"]["drop_top3_reasons"] > saved["deletion_faithfulness"]["drop_random3_features"]
    assert "| TaxGuard fusion |" in (directory / "leaderboard.md").read_text()
    assert set(saved["ablations"]) >= {"full model (spline GAM branches)", "without narrative text"}


def test_figures_are_valid_svg_in_both_themes(quick_results: tuple[dict, Path], tmp_path: Path) -> None:
    results, _ = quick_results
    written = render_all(results, tmp_path)
    names = {path.name for path in written}
    assert {"leaderboard_light.svg", "leaderboard_dark.svg", "mechanism_recall_dark.svg"} <= names
    for path in written:
        root = ET.parse(path).getroot()
        assert root.tag.endswith("svg")


def test_leaderboard_bolds_best_value(quick_results: tuple[dict, Path]) -> None:
    results, _ = quick_results
    assert "**" in leaderboard_markdown(results["aggregate"])


def test_cohort_ground_truth_is_consistent() -> None:
    cohort = generate_synthetic_benchmark(120, (2021, 2022, 2023), 5)
    assert len(cohort.truth) == len(cohort.filings)
    assert (cohort.truth["label"] == cohort.filings["label"]).all()
    planted = cohort.truth.loc[cohort.truth["clean_label"] == 1, "mechanisms"]
    assert planted.str.len().gt(0).all()
    assert set("|".join(planted).split("|")) <= set(MECHANISMS)
    assert cohort.filings["ein"].str.startswith("00").all()
