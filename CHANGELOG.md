# Changelog

## 1.0.0 — 2026-12-11

Complete rebuild. The previous tree shipped an unrelated ESG regex prototype (`esgx`) under
the `form990_xai` package name, while its README and tests described a Form 990 framework
whose modules did not exist.

### Added
- IRS e-file XML parser (990 / 990-EZ / 990-PF, 84 schema aliases), streaming ZIP ingestion,
  keyed person pseudonyms, Schedule R / L / Part VII relationship extraction.
- Safe IRS archive discovery/download/extraction and a cached, hashed ProPublica client.
- Data-quality audit, amendment resolution, dataset fingerprints and artifact checksums.
- 53 leakage-safe structured, temporal and graph features with documented neutral values.
- 11 auditable labeling functions with noisy-OR and Dawid–Skene label models.
- Isolation-Forest anomaly discovery with robust-z reasons.
- `RiskScreeningModel`: spline-GAM tabular branches, sentence-bounded TF-IDF text branch,
  grouped out-of-fold non-negative stacking, exact additive explanations, routing.
- Optional deep model: TCN, pure-PyTorch GATv2, Transformer, reliability-gated fusion,
  integrated gradients, token attributions and edge attention.
- Out-of-time backtests, calibration, review-budget metrics, cluster bootstrap, subgroup
  metrics, PSI/KS drift, config-driven experiments with HTML reports.
- **TaxGuard-Bench** with planted-mechanism cohorts, explanation hit-rate, deletion
  faithfulness, label-noise robustness, ablations and throughput; light/dark SVG figures.
- Typer CLI (`form990-xai` / `taxguard`), FastAPI service, Dockerfile, CI and CodeQL.

### Kept
- `LICENSE` and `requirements.txt` from the original upload, unchanged.
