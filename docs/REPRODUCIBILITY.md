# Reproducibility

## Determinism

* Every stochastic component takes a seed: synthetic cohorts (`random_state`), stacking
  folds (`ModelSettings.random_state`), Isolation Forest, gradient boosting, PyTorch
  (`DeepSettings.seed`, plus `torch.manual_seed`, NumPy and `random`).
* Dataset fingerprints (`provenance.dataframe_fingerprint`) are order-independent, so the
  same rows in a different order produce the same hash.
* Experiment run IDs embed a hash of the full config (`<name>-<sha256[:10]>`).

## Reproduce the benchmark

```bash
pip install -e '.[deep]'
form990-xai benchmark --config configs/benchmark.yaml --output-dir benchmarks/results
# or the CI-sized version (≈10 s):
form990-xai benchmark --quick --output-dir /tmp/taxguard-bench
```

`results.json` records the config, package and library versions, CPU count and per-seed
values for every metric; `leaderboard.md`, `mechanism_recall.csv`, `label_noise.csv` and the
SVG figures are derived from it. Linear models, trees and the Isolation Forest are
bit-for-bit reproducible on the same platform; PyTorch results can vary in the last digits
across CPU instruction sets. Timings depend on hardware.

## Reproduce an experiment

```bash
form990-xai experiment --config configs/experiment_synthetic.yaml
```

The run directory contains `run_manifest.json` (config + hash, environment, dataset
fingerprints, headline metrics), `dataset_manifest.json`, `backtest_report.json`,
`backtest_predictions.csv`, `drift_summary.json`, `drift_features.csv`, `model.joblib`
with its checksum manifest, `global_importance.csv` and `report.html`.

## Development hygiene

```bash
pytest -q            # unit, workflow, CLI, benchmark and (if PyTorch is present) deep tests
ruff check src tests
python -m build      # wheel + sdist
```
