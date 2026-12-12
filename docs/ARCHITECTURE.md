# Architecture

TaxGuard-XAI is organized as a one-way pipeline of small, testable modules. Every arrow
below is a plain pandas table with a documented contract (`schemas/`), so any stage can be
replaced or audited on its own.

```mermaid
flowchart LR
    subgraph Acquire
        A1[IRS TEOS ZIP<br/>irs_download.py] --> P
        A2[XML directory] --> P
        A3[ProPublica API v2<br/>public_data.py] --> N
    end
    P[xml_parser.py<br/>namespace-agnostic, aliases,<br/>HMAC pseudonyms] --> N[schema.py<br/>validate_filings / relations]
    N --> Q[quality.py<br/>reconciliation, gaps,<br/>duplicates, coverage]
    N --> F[features.py<br/>structured · temporal · graph · text]
    N --> G[peer_graph.py<br/>derived_* analytical edges] --> F
    F --> W[weak_supervision.py<br/>11 LFs + noisy-OR]
    F --> AN[anomaly.py<br/>Isolation Forest + robust z]
    F --> M[model.py<br/>3 branches + grouped OOF<br/>non-negative stacking]
    F --> D[deep/<br/>TCN · GATv2 · Transformer]
    W --> R[review.py<br/>queue CSV · JSONL · HTML]
    AN --> R
    M --> R
    Q --> R
    M --> E[evaluation.py · drift.py<br/>backtests, calibration, PSI]
    E --> X[experiment.py · benchmark.py]
```

## Modules

| Module | Responsibility | Key guarantees |
|---|---|---|
| `schema.py` | Canonical columns, EIN normalization, indicator coercion | Nine-digit string EINs, unique `filing_id`, binary labels with both classes for training |
| `entities.py` | Name normalization and keyed pseudonyms | HMAC-SHA256 with a study secret (≥ 12 chars); raw names never leave the parser |
| `xml_parser.py` | IRS 990 / 990-EZ / 990-PF XML → filings, officers, relations | Rejects DOCTYPE/ENTITY, streams ZIP members with size limits, skips (and reports) bad members |
| `irs_download.py` | Discover, download, extract official archives | HTTPS + IRS hosts only, byte ceilings, SHA-256 while streaming, traversal/symlink/zip-bomb defenses |
| `public_data.py` | ProPublica Nonprofit Explorer client | Raw bytes cached before normalization; URL, time, hash, size recorded |
| `quality.py` | Data-quality audit and amendment resolution | Issues are data problems, never risk signals |
| `features.py` | 29 structured, 13 temporal, 11 graph features + text | No NaN reaches a model; temporal features look backwards only |
| `peer_graph.py` | Analytical temporal and k-NN peer edges | Always typed `derived_*` with `"derived": true` |
| `weak_supervision.py` | Labeling functions and label models | Votes, thresholds, confidences and conflicts are preserved per record |
| `anomaly.py` | Label-free discovery | Empirical percentiles and robust-z reasons |
| `model.py` | Supervised multimodal screening | Exact additive explanations; grouped out-of-fold stacking; checksum-verified persistence |
| `deep/` | Optional neural branch | Pure PyTorch (no PyG/Captum); IG, token and edge-attention explanations |
| `evaluation.py`, `drift.py` | Backtests, calibration, review budgets, PSI/KS | Expanding-window folds never train on future years |
| `review.py` | Human-review bundles | Autoescaped HTML; only `http(s)` links; caveat on every record |
| `experiment.py`, `benchmark.py` | Reproducible runs | Config hashes, dataset fingerprints, environment snapshots |
| `cli.py`, `api.py` | Interfaces | The API verifies the artifact hash before unpickling |

## Data flow contracts

* **Facts** (filings), **derived features**, **weak signals**, **scores** and **explanations**
  live in separate columns or files. A reviewer can always see which is which.
* **Disclosed** relationships (officers, Schedule R, Schedule L) and **analytical** edges
  (`derived_*`) are never mixed: graph features compute them separately and the deep graph
  keeps typed edges.
* Every artifact that can be loaded back (`*.joblib`, `*.pt`) has an adjacent
  `*.manifest.json` with a SHA-256; loaders refuse mismatches.
