"""Command-line interface: ``form990-xai`` (alias ``taxguard``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from . import INTERPRETATION, __version__

app = typer.Typer(
    name="form990-xai",
    help="TaxGuard-XAI: audit-first, explainable review prioritization for IRS Form 990 filings.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
console = Console()

FilingsOpt = Annotated[
    Path, typer.Option("--filings", "-f", help="Normalized filings CSV.", exists=True, dir_okay=False)
]
RelationsOpt = Annotated[Path | None, typer.Option("--relations", "-r", help="Relations CSV (optional).")]


def _filings(path: Path) -> pd.DataFrame:
    from .real_demo import load_filings

    return load_filings(path)


def _relations(path: Path | None) -> pd.DataFrame:
    from .real_demo import load_relations

    return load_relations(path)


def _done(message: str) -> None:
    console.print(f"[bold green]✓[/] {message}")
    console.print(f"[dim]{INTERPRETATION}[/]")


@app.command()
def version() -> None:
    """Print the package version."""
    console.print(f"form990-xai {__version__}")


@app.command("real-sample")
def real_sample(
    output_dir: Annotated[Path, typer.Option(help="Output directory.")] = Path("artifacts/real_sample"),
    filings: Annotated[Path, typer.Option(help="Snapshot filings CSV.")] = Path("data/real_sample/filings.csv"),
    relations: Annotated[Path, typer.Option(help="Snapshot relations CSV.")] = Path("data/real_sample/relations.csv"),
) -> None:
    """Run the label-free workflow on the checked-in real public snapshot."""
    from .real_demo import run_real_data_demo

    summary = run_real_data_demo(filings, output_dir, relations_path=relations)
    table = Table(title="Top of the review queue", show_lines=False)
    for column in ("rank", "filing_id", "organization_name", "priority_score"):
        table.add_column(column)
    for row in summary["top_of_queue"]:
        table.add_row(str(row["rank"]), row["filing_id"], row["organization_name"], f"{row['priority_score']:.3f}")
    console.print(table)
    _done(f"{summary['rows']} filings processed; review bundle in {output_dir / 'review_bundle'}")


@app.command()
def synthetic(
    output_dir: Annotated[Path, typer.Option(help="Output directory.")] = Path("data/synthetic"),
    organizations: Annotated[int, typer.Option(help="Number of organizations.")] = 300,
    years: Annotated[str, typer.Option(help="Comma-separated tax years.")] = "2019,2020,2021,2022,2023,2024",
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Generate a fictional labeled cohort with planted, typed mechanisms (for tests and benchmarks)."""
    from .synthetic import generate_synthetic_benchmark
    from .utils import write_json

    cohort = generate_synthetic_benchmark(organizations, [int(y) for y in years.split(",")], seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort.filings.to_csv(output_dir / "filings.csv", index=False)
    cohort.relations.to_csv(output_dir / "relations.csv", index=False)
    cohort.truth.to_csv(output_dir / "truth.csv", index=False)
    write_json(output_dir / "cohort.json", cohort.metadata)
    _done(f"{len(cohort.filings)} synthetic filings written to {output_dir}")


@app.command("fetch-propublica")
def fetch_propublica(
    ein: Annotated[list[str], typer.Option("--ein", help="EIN to fetch (repeatable).")],
    output_dir: Annotated[Path, typer.Option(help="Output directory.")] = Path("data/refresh"),
    build_graph: Annotated[bool, typer.Option(help="Also write derived analytical relations.")] = False,
    neighbors: Annotated[int, typer.Option(help="Peers per filing for --build-graph.")] = 3,
    refresh: Annotated[bool, typer.Option(help="Ignore cached raw responses.")] = False,
) -> None:
    """Fetch organizations from the ProPublica Nonprofit Explorer API v2 (cached and hashed)."""
    from .peer_graph import build_analytical_graph
    from .public_data import fetch_propublica_organizations

    manifest = fetch_propublica_organizations(ein, output_dir, refresh=refresh)
    if manifest["errors"]:
        console.print(f"[yellow]{len(manifest['errors'])} request(s) failed; see fetch_manifest.json[/]")
    if build_graph and manifest["rows"]:
        graph = build_analytical_graph(_filings(output_dir / "filings.csv"), neighbors=neighbors)
        graph.to_csv(output_dir / "relations.csv", index=False)
    _done(f"{manifest['rows']} filings written to {output_dir / 'filings.csv'}")


@app.command()
def discover(
    year: Annotated[int, typer.Option(help="Processing year of the IRS archives.")],
    output: Annotated[Path | None, typer.Option(help="Write the catalog JSON here.")] = None,
) -> None:
    """List official IRS TEOS XML archives for a year."""
    from .irs_download import discover_archives
    from .utils import write_json

    catalog = [item.to_dict() for item in discover_archives(year)]
    if output:
        write_json(output, {"year": year, "archives": catalog})
    for item in catalog:
        console.print(f"{item['period']:>4}  {item['url']}")
    _done(f"{len(catalog)} archives found")


@app.command()
def download(
    year: Annotated[int, typer.Option(help="Processing year.")],
    period: Annotated[str, typer.Option(help="Archive period, e.g. 01A.")],
    output_dir: Annotated[Path, typer.Option(help="Destination directory.")] = Path("data/raw/irs"),
    max_gb: Annotated[float, typer.Option(help="Abort if the download exceeds this many GiB.")] = 8.0,
    sha256: Annotated[str | None, typer.Option(help="Expected SHA-256 (optional).")] = None,
) -> None:
    """Download one official archive with a size ceiling, hashing and ZIP verification."""
    from .irs_download import archive_url, download_archive

    manifest = download_archive(
        archive_url(year, period.upper()), output_dir, max_bytes=int(max_gb * 1024**3), expected_sha256=sha256
    )
    _done(f"{manifest['bytes']:,} bytes saved to {manifest['path']} (sha256 {manifest['sha256'][:16]}…)")


@app.command()
def ingest(
    output_dir: Annotated[Path, typer.Option(help="Output directory for normalized tables.")],
    archive: Annotated[Path | None, typer.Option(help="IRS TEOS ZIP archive.")] = None,
    xml_dir: Annotated[Path | None, typer.Option(help="Directory of XML returns.")] = None,
    dataset_name: Annotated[str, typer.Option(help="Dataset name for the manifest.")] = "irs-ingest",
    entity_salt: Annotated[str | None, typer.Option(envvar="FORM990_ENTITY_SALT", help="Pseudonymization key.")] = None,
    allow_demo_salt: Annotated[bool, typer.Option(help="Use the public demo salt (throwaway demos only).")] = False,
    max_member_mb: Annotated[int, typer.Option(help="Skip archive members larger than this.")] = 64,
) -> None:
    """Parse IRS XML into filings, officers and relations tables plus quality and manifest reports."""
    from .entities import resolve_entity_salt
    from .provenance import build_dataset_manifest
    from .quality import audit_filings
    from .utils import sha256_file, write_json
    from .xml_parser import parse_xml_archive, parse_xml_directory

    if (archive is None) == (xml_dir is None):
        raise typer.BadParameter("pass exactly one of --archive or --xml-dir")
    salt = resolve_entity_salt(entity_salt, allow_demo_salt=allow_demo_salt)
    if archive is not None:
        bundle = parse_xml_archive(archive, entity_salt=salt, max_member_bytes=max_member_mb * 1024**2)
        sources = [{"path": str(archive), "sha256": sha256_file(archive)}]
    else:
        bundle = parse_xml_directory(xml_dir, entity_salt=salt, return_bundle=True)
        sources = [{"path": str(xml_dir)}]
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle.filings.to_csv(output_dir / "filings.csv", index=False)
    bundle.officers.to_csv(output_dir / "officers.csv", index=False)
    bundle.relations.to_csv(output_dir / "relations.csv", index=False)
    write_json(output_dir / "parser_report.json", bundle.report)
    if len(bundle.filings):
        audit_filings(bundle.filings, bundle.relations).write(output_dir / "quality")
    from . import PARSER_VERSION

    build_dataset_manifest(
        dataset_name=dataset_name,
        filings=bundle.filings,
        relations=bundle.relations,
        officers=bundle.officers,
        parser_version=PARSER_VERSION,
        sources=sources,
        extra={"parser_report": bundle.report},
    ).write(output_dir / "dataset_manifest.json")
    _done(f"{bundle.report['parsed_returns']} returns parsed, {bundle.report['failed_returns']} failed → {output_dir}")


@app.command("build-graph")
def build_graph(
    filings: FilingsOpt,
    output: Annotated[Path, typer.Option(help="Output relations CSV.")],
    neighbors: Annotated[int, typer.Option(help="Analytical peers per filing.")] = 3,
    same_sector: Annotated[bool, typer.Option(help="Restrict peers to the same NTEE major group.")] = False,
) -> None:
    """Build the analytical comparison graph (derived_* edges only)."""
    from .peer_graph import build_analytical_graph

    graph = build_analytical_graph(_filings(filings), neighbors=neighbors, same_sector=same_sector)
    output.parent.mkdir(parents=True, exist_ok=True)
    graph.to_csv(output, index=False)
    _done(f"{len(graph)} derived edges written to {output}")


@app.command()
def quality(
    filings: FilingsOpt,
    output_dir: Annotated[Path, typer.Option(help="Output directory.")],
    relations: RelationsOpt = None,
) -> None:
    """Run the data-quality audit."""
    from .quality import audit_filings

    audit = audit_filings(_filings(filings), _relations(relations))
    audit.write(output_dir)
    console.print_json(json.dumps({k: audit.summary[k] for k in ("rows_received", "issue_count", "issues_by_type")}))
    _done(f"quality report written to {output_dir}")


@app.command()
def anomaly(
    filings: FilingsOpt,
    output: Annotated[Path, typer.Option(help="Output scores CSV.")],
    relations: RelationsOpt = None,
    save_model: Annotated[Path | None, typer.Option(help="Persist the fitted detector.")] = None,
    model: Annotated[Path | None, typer.Option(help="Score with an existing detector instead of fitting.")] = None,
) -> None:
    """Label-free anomaly discovery with robust-z reasons."""
    from .anomaly import ExplainableAnomalyDetector

    frame, edges = _filings(filings), _relations(relations)
    detector = ExplainableAnomalyDetector.load(model) if model else ExplainableAnomalyDetector().fit(frame, edges)
    scores = detector.score(frame, edges)
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output, index=False)
    if save_model:
        detector.save(save_model)
    _done(f"{len(scores)} records scored → {output}")


@app.command("weak-label")
def weak_label(
    filings: FilingsOpt,
    output: Annotated[Path, typer.Option(help="Output weak-label CSV.")],
    relations: RelationsOpt = None,
    report: Annotated[Path | None, typer.Option(help="Write the labeling-function report JSON.")] = None,
    label_model: Annotated[str, typer.Option(help="noisy_or or dawid_skene.")] = "noisy_or",
) -> None:
    """Apply the 11 auditable labeling functions."""
    from .utils import write_json
    from .weak_supervision import apply_review_signals

    result = apply_review_signals(_filings(filings), _relations(relations), label_model=label_model)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.labels.to_csv(output, index=False)
    write_json(report or output.with_suffix(".report.json"), result.report)
    _done(f"coverage {result.report['coverage']:.1%}, weak-positive rate {result.report['weak_positive_rate']:.1%}")


@app.command()
def train(
    filings: FilingsOpt,
    model: Annotated[Path, typer.Option(help="Where to save the model artifact.")],
    relations: RelationsOpt = None,
    stacking_folds: Annotated[int, typer.Option(help="Grouped out-of-fold stacking folds.")] = 5,
    max_text_features: Annotated[int, typer.Option(help="TF-IDF vocabulary cap.")] = 5000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Train the explainable multimodal model on human-reviewed labels."""
    from .model import ModelSettings, RiskScreeningModel

    settings = ModelSettings(stacking_folds=stacking_folds, max_text_features=max_text_features, random_state=seed)
    fitted = RiskScreeningModel(settings).fit(_filings(filings), _relations(relations))
    fitted.save(model)
    console.print_json(json.dumps(fitted.metadata["stacking"]["fusion_weights"]))
    _done(f"model saved to {model} (+ checksum manifest)")


@app.command()
def score(
    filings: FilingsOpt,
    model: Annotated[Path, typer.Option(help="Trained model artifact.", exists=True)],
    output: Annotated[Path, typer.Option(help="Output scores CSV.")],
    relations: RelationsOpt = None,
    explanations: Annotated[Path | None, typer.Option(help="Write per-record explanations (JSONL).")] = None,
    review_dir: Annotated[Path | None, typer.Option(help="Also write a human-review bundle here.")] = None,
) -> None:
    """Score filings with a verified model artifact."""
    from .model import RiskScreeningModel
    from .review import build_review_queue, write_review_bundle
    from .utils import write_jsonl

    fitted = RiskScreeningModel.load(model)
    frame = _filings(filings).drop(columns="label", errors="ignore")
    scores, explained = fitted.predict(
        frame, _relations(relations), include_explanations=bool(explanations or review_dir)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output, index=False)
    if explanations:
        write_jsonl(explanations, explained)
    if review_dir:
        queue = build_review_queue(frame, risk_scores=scores, explanations=explained, top_n=500)
        write_review_bundle(queue, review_dir, title="Form 990 review queue (supervised model)")
    _done(f"{len(scores)} records scored → {output}")


@app.command()
def backtest(
    filings: FilingsOpt,
    output_dir: Annotated[Path, typer.Option(help="Output directory.")],
    relations: RelationsOpt = None,
    min_train_years: Annotated[int, typer.Option(help="Minimum training years per fold.")] = 3,
    review_budget: Annotated[float, typer.Option(help="Share of records reviewers can open.")] = 0.10,
) -> None:
    """Expanding-window out-of-time backtest."""
    from .evaluation import run_backtest

    report = run_backtest(
        _filings(filings), _relations(relations), min_train_years=min_train_years, review_budget=review_budget
    )
    report.write(output_dir)
    pooled = report.pooled
    console.print(
        f"pooled AUROC {pooled['roc_auc']:.3f} · AUPRC {pooled['average_precision']:.3f} · "
        f"recall@{review_budget:.0%} {pooled['recall_at_budget']:.3f} · ECE {pooled['expected_calibration_error']:.3f}"
    )
    _done(f"backtest written to {output_dir}")


@app.command()
def drift(
    filings: FilingsOpt,
    output_dir: Annotated[Path, typer.Option(help="Output directory.")],
    relations: RelationsOpt = None,
    candidate_year: Annotated[
        int | None, typer.Option(help="Year to compare against earlier years (default: latest).")
    ] = None,
) -> None:
    """Compare one tax year against all earlier years (PSI, KS, narrative vocabulary)."""
    from .drift import analyze_drift

    frame, edges = _filings(filings), _relations(relations)
    year = candidate_year or int(frame["tax_year"].max())
    report = analyze_drift(
        frame[frame["tax_year"] < year],
        frame[frame["tax_year"] == year],
        edges[edges["tax_year"] < year] if not edges.empty else edges,
        edges[edges["tax_year"] == year] if not edges.empty else edges,
    )
    report.write(output_dir)
    console.print(report.summary["recommendation"])
    _done(f"drift report written to {output_dir}")


@app.command()
def experiment(config: Annotated[Path, typer.Option(help="Experiment YAML/JSON config.", exists=True)]) -> None:
    """Run a configured, reproducible experiment."""
    from .experiment import run_experiment

    manifest = run_experiment(config)
    console.print_json(json.dumps(manifest["headline_metrics"]))
    _done(f"run {manifest['run_id']} → {Path(manifest['outputs']['run_manifest']).parent}")


@app.command()
def benchmark(
    output_dir: Annotated[Path, typer.Option(help="Where to write results.")] = Path("benchmarks/results"),
    config: Annotated[Path | None, typer.Option(help="Benchmark YAML config.")] = None,
    quick: Annotated[bool, typer.Option(help="Small, fast configuration for CI.")] = False,
) -> None:
    """Run TaxGuard-Bench (synthetic cohorts with planted mechanisms)."""
    from .benchmark import BenchmarkConfig, run_benchmark

    settings = BenchmarkConfig.quick() if quick else BenchmarkConfig.from_yaml(config) if config else BenchmarkConfig()
    results = run_benchmark(settings, output_dir, progress=console.print)
    console.print(results["leaderboard_markdown"])
    _done(f"benchmark results written to {output_dir}")


@app.command()
def serve(
    model: Annotated[Path, typer.Option(help="Trained model artifact.", exists=True)],
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:
    """Serve the scoring API (requires the 'api' extra)."""
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(model), host=host, port=port)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
