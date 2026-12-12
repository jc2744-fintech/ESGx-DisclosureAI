# Data sources and provenance

## 1. Checked-in real public snapshot (`data/real_sample/`)

* 15 organization-year rows for three Washington nonprofits (Seattle Children's Hospital,
  Fred Hutchinson Cancer Center, Seattle University), 2020–2025.
* Organization-level summary facts presented by ProPublica Nonprofit Explorer from IRS
  Form 990 data; source URLs per row; `manifest.json` holds the SHA-256 of `filings.csv`
  (`4ea4dc7b…3cd0`).
* Person names, individual compensation rows, addresses and contact details are excluded.
  There are **no labels** — the snapshot supports smoke tests and label-free demos only.
* Functional-expense breakdowns and governance answers are not in this summary layer; the
  feature layer marks them missing rather than guessing.

```bash
form990-xai real-sample --output-dir artifacts/real_sample
```

## 2. Official IRS bulk XML (TEOS)

The IRS publishes e-filed Form 990-series returns as ZIP archives of XML documents.

```bash
form990-xai discover --year 2026 --output artifacts/irs_catalog.json
form990-xai download --year 2026 --period 01A --output-dir data/raw/irs/2026 --max-gb 8
export FORM990_ENTITY_SALT="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
form990-xai ingest --archive data/raw/irs/2026/2026_TEOS_XML_01A.zip \
                   --dataset-name irs-2026-01A --output-dir data/processed/irs-2026-01A
```

What ingestion guarantees:

* only `https://apps.irs.gov` / `www.irs.gov` URLs are fetched; downloads stream to `.part`
  files under a byte ceiling and are SHA-256 hashed and ZIP-verified;
* archives are parsed **without extraction**; members with unsafe paths or over the size
  limit are skipped and reported in `parser_report.json`;
* 28 canonical fields are read through 84 schema aliases covering the 2009–2025 990, 990-EZ
  and 990-PF layouts; Part VII officers, Schedule R related organizations and Schedule L
  interested-person transactions become typed edges;
* person names are replaced with `person:<hmac>` pseudonyms keyed by `FORM990_ENTITY_SALT`
  (keep the secret private and per study; never commit it);
* outputs: `filings.csv`, `officers.csv`, `relations.csv`, `parser_report.json`,
  `quality/`, and `dataset_manifest.json` (row counts, order-independent table fingerprints,
  source hashes).

## 3. ProPublica Nonprofit Explorer API v2

```bash
form990-xai fetch-propublica --ein 91-0564748 --ein 91-1935159 --output-dir data/refresh --build-graph
```

Raw JSON responses are cached under `raw/propublica/<ein>.json` *before* normalization;
`fetch_manifest.json` records URL, retrieval time, SHA-256, byte count and cache path. The
client pauses between uncached requests. Review the source's terms before redistributing.

## 4. Synthetic cohorts (`form990_xai.synthetic`)

Fictional by construction: EINs start with `00` (never assigned by the IRS), source URLs use
`synthetic://`, names are random word pairs. Used for tests, CI and TaxGuard-Bench. See
[BENCHMARK.md](BENCHMARK.md) for the generative design.

## Tax-year conventions

IRS XML `TaxYr` is the year the tax period begins; some secondary sources key filings by
the year the period ends. Harmonize on `tax_period_end` before mixing sources.
