from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from form990_xai.cli import app

runner = CliRunner()


def invoke(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_version() -> None:
    assert "form990-xai" in invoke("version")


def test_real_sample_command(tmp_path: Path) -> None:
    invoke("real-sample", "--output-dir", str(tmp_path / "real"))
    summary = json.loads((tmp_path / "real" / "run_summary.json").read_text())
    assert summary["rows"] == 15
    assert (tmp_path / "real" / "review_bundle" / "review_queue.html").exists()


def test_end_to_end_supervised_workflow(tmp_path: Path) -> None:
    data = tmp_path / "data"
    invoke("synthetic", "--output-dir", str(data), "--organizations", "60", "--years", "2020,2021,2022,2023")
    filings, relations = str(data / "filings.csv"), str(data / "relations.csv")
    invoke("quality", "--filings", filings, "--relations", relations, "--output-dir", str(tmp_path / "quality"))
    invoke("weak-label", "--filings", filings, "--relations", relations, "--output", str(tmp_path / "weak.csv"))
    invoke(
        "anomaly",
        "--filings",
        filings,
        "--relations",
        relations,
        "--output",
        str(tmp_path / "anomaly.csv"),
        "--save-model",
        str(tmp_path / "anomaly.joblib"),
    )
    invoke("build-graph", "--filings", filings, "--output", str(tmp_path / "peers.csv"))
    invoke(
        "train",
        "--filings",
        filings,
        "--relations",
        relations,
        "--model",
        str(tmp_path / "model.joblib"),
        "--stacking-folds",
        "3",
    )
    invoke(
        "score",
        "--filings",
        filings,
        "--relations",
        relations,
        "--model",
        str(tmp_path / "model.joblib"),
        "--output",
        str(tmp_path / "scores.csv"),
        "--explanations",
        str(tmp_path / "explanations.jsonl"),
        "--review-dir",
        str(tmp_path / "review"),
    )
    invoke(
        "backtest",
        "--filings",
        filings,
        "--relations",
        relations,
        "--output-dir",
        str(tmp_path / "bt"),
        "--min-train-years",
        "2",
    )
    invoke("drift", "--filings", filings, "--relations", relations, "--output-dir", str(tmp_path / "drift"))
    first = json.loads((tmp_path / "explanations.jsonl").read_text().splitlines()[0])
    assert first["interpretation"] == "screening priority only; not a compliance finding"
    assert (tmp_path / "review" / "review_queue.html").exists()
    assert (tmp_path / "bt" / "backtest_report.json").exists()
    assert (tmp_path / "anomaly.joblib.manifest.json").exists()


def test_ingest_requires_a_salt_or_explicit_demo_opt_in(tmp_path: Path) -> None:
    fixtures = Path(__file__).parent / "fixtures"
    result = runner.invoke(
        app,
        ["ingest", "--xml-dir", str(fixtures), "--output-dir", str(tmp_path / "x")],
        env={"FORM990_ENTITY_SALT": ""},
    )
    assert result.exit_code != 0
    invoke("ingest", "--xml-dir", str(fixtures), "--output-dir", str(tmp_path / "ok"), "--allow-demo-salt")
    report = json.loads((tmp_path / "ok" / "parser_report.json").read_text())
    assert report["parsed_returns"] == 2
    assert (tmp_path / "ok" / "dataset_manifest.json").exists()
