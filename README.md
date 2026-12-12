<p align="center">
  <img src="assets/banner.svg" alt="TaxGuard-XAI — explainable review prioritization for IRS Form 990 filings" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-3776AB?logo=python&logoColor=white" alt="Python 3.10–3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/tests-61%20passed-16a34a?logo=pytest&logoColor=white" alt="tests">
  <img src="https://img.shields.io/badge/coverage-92%25-16a34a" alt="coverage">
  <a href="#-taxguard-bench"><img src="https://img.shields.io/badge/TaxGuard--Bench-AUPRC%200.857-0f766e" alt="TaxGuard-Bench AUPRC"></a>
  <img src="https://img.shields.io/badge/explanations-exact%20%26%20additive-7c3aed" alt="exact additive explanations">
  <img src="https://img.shields.io/badge/lint-ruff-d7ff64?logo=ruff&logoColor=black" alt="ruff">
</p>

<h3 align="center">Find the Form 990 filings worth a second look — and show exactly why.</h3>

<p align="center">
  Parse IRS e-file XML · build leakage-safe features · rank with rules, anomalies or reviewed labels ·<br>
  explain every score down to the feature, the narrative phrase and the board relationship.
</p>

<p align="center">
  <a href="#-quick-start"><b>Quick start</b></a> ·
  <a href="#-taxguard-bench"><b>Benchmark</b></a> ·
  <a href="#-how-it-works"><b>How it works</b></a> ·
  <a href="#-explanations-you-can-audit"><b>Explanations</b></a> ·
  <a href="docs/"><b>Docs</b></a>
</p>

> [!IMPORTANT]
> TaxGuard-XAI ranks records for **human verification**. A score is never a finding of fraud,
> noncompliance, intent or legal liability, and every score, explanation, review bundle and API
> response carries that caveat.

---

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

**🔎 Explanations that add up**<br>
Spline-GAM and TF-IDF branches fused by a non-negative stacker, so a score decomposes
*exactly* into branch → feature / phrase contributions. Removing a record's top-3 reasons
drops its score by **0.77**; removing 3 random features drops it by **0.002**.

</td>
<td width="50%" valign="top">

**🏆 Accurate without a black box**<br>
On held-out TaxGuard-Bench cohorts the additive fusion model reaches **AUPRC 0.857**
and beats gradient boosting on **5 of 5** seeds — and degrades more gracefully
when review labels are noisy.

</td>
</tr>
<tr>
<td valign="top">

**🏷️ Works with zero labels**<br>
11 auditable labeling functions (noisy-OR label model) and an Isolation Forest with
robust-z reasons produce a ranked, explained review queue on day one.

</td>
<td valign="top">

**🧾 Real IRS data, safely**<br>
Streams official TEOS ZIP archives (990 / 990-EZ / 990-PF, 84 schema aliases) without
extracting them, at **1,607 returns/s** with a 100% field round-trip; people become
keyed pseudonyms before anything is written.

</td>
</tr>
<tr>
<td valign="top">

**🧠 Optional deep branch**<br>
Temporal CNN + pure-PyTorch GATv2 + Transformer with reliability-gated fusion,
integrated gradients, token attributions and edge attention. No PyG, no Captum.

</td>
<td valign="top">

**🛡️ Audit-first engineering**<br>
Order-independent dataset fingerprints, SHA-256-verified model artifacts, XXE and
zip-bomb defenses, autoescaped review HTML, drift reports, out-of-time backtests.

</td>
</tr>
</table>

---

## 🏆 TaxGuard-Bench

A reproducible benchmark with **planted, typed review mechanisms** — financial, temporal,
narrative and network — plus benign look-alikes, so we can measure not only *whether* a method
ranks the right filings first but whether its explanation names the **right cause**.
Fit on tax years ≤ 2022, evaluated on 2023–2024; five held-out cohorts of 1,500 fictional
organizations (seeds 100–104, never used during development).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/figures/leaderboard_dark.svg">
  <img alt="Out-of-time AUPRC leaderboard" src="benchmarks/results/figures/leaderboard_light.svg" width="100%">
</picture>

| Method | Labels | AUROC | AUPRC | Recall@10% | Precision@10% | ECE ↓ | Fit (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Rules (11 LFs, noisy-OR) | none | 0.795 ± 0.010 | 0.581 ± 0.011 | 0.428 ± 0.020 | 0.703 ± 0.018 | 0.053 ± 0.004 | 0.0 |
| Isolation Forest + robust-z | none | 0.780 ± 0.012 | 0.571 ± 0.018 | 0.413 ± 0.017 | 0.680 ± 0.038 | — | 0.6 |
| TaxGuard fusion, weak labels | weak (rules) | 0.777 ± 0.019 | 0.620 ± 0.016 | 0.456 ± 0.025 | 0.748 ± 0.015 | 0.080 ± 0.005 | 2.1 |
| Structured + temporal LR | reviewed | 0.857 ± 0.017 | 0.749 ± 0.026 | 0.556 ± 0.011 | 0.914 ± 0.026 | 0.029 ± 0.006 | 0.0 |
| Narrative TF-IDF LR | reviewed | 0.639 ± 0.008 | 0.407 ± 0.010 | 0.279 ± 0.008 | 0.459 ± 0.025 | 0.017 ± 0.006 | 0.1 |
| Graph-feature LR | reviewed | 0.610 ± 0.018 | 0.362 ± 0.031 | 0.255 ± 0.026 | 0.421 ± 0.060 | 0.011 ± 0.007 | 0.0 |
| Gradient boosting (black box) | reviewed | 0.905 ± 0.011 | 0.843 ± 0.020 | **0.593 ± 0.026** | **0.974 ± 0.011** | 0.017 ± 0.005 | 0.5 |
| TaxGuard fusion | reviewed | 0.921 ± 0.011 | 0.857 ± 0.015 | 0.589 ± 0.025 | 0.967 ± 0.010 | 0.038 ± 0.005 | 2.1 |
| TaxGuard deep multimodal | reviewed | **0.922 ± 0.012** | **0.860 ± 0.015** | 0.588 ± 0.022 | 0.966 ± 0.009 | 0.017 ± 0.006 | 66.1 |

<sub>Mean ± SD over 5 cohorts. Recall/Precision@10%: reviewers open the top 10% of 2023–2024 filings
(prevalence ≈ 16%, so the best possible recall at this budget is ≈ 0.61). Bold = best in column.
Fit time on 2 CPU cores.</sub>

**What the numbers say**

- 🥇 The two TaxGuard models lead on AUROC and AUPRC; the additive fusion beats the gradient-boosting
  black box on every cohort (mean +0.014 AUPRC) while every score stays exactly decomposable.
- 🏷️ Without a single label, the rules reach AUPRC 0.581 and precision 0.70 in the top 10% —
  a usable day-one queue. Training the fusion model on those weak labels lifts AUPRC to 0.620.
- 🧩 No single modality is enough: the narrative-only and graph-only models are weak on their own, yet
  removing the narrative from the fusion costs 0.064 AUPRC (see ablations below).

<details>
<summary><b>📈 Recall at every review budget</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/figures/review_budget_dark.svg">
  <img alt="Recall versus review budget" src="benchmarks/results/figures/review_budget_light.svg" width="100%">
</picture>
</details>

<details>
<summary><b>🧬 Which planted mechanisms each method catches</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/figures/mechanism_recall_dark.svg">
  <img alt="Recall by planted mechanism" src="benchmarks/results/figures/mechanism_recall_light.svg" width="100%">
</picture>

Every method has blind spots: the rules catch every narrative disclosure but few distress
trajectories; tabular models catch distress and governance but rarely narrative-only cases. That
is why the fused model routes records with a single confident branch to a *second look* instead
of averaging the signal away.
</details>

<details>
<summary><b>🧪 Robustness to noisy review labels</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/figures/label_noise_dark.svg">
  <img alt="AUPRC versus share of flipped training labels" src="benchmarks/results/figures/label_noise_light.svg" width="100%">
</picture>
</details>

<details>
<summary><b>🔬 Ablations, false alarms and throughput</b></summary>
<br>

**Ablations** (TaxGuard fusion, mean ± SD over 5 cohorts)

| Variant | AUPRC | AUROC | Recall@10% | Δ AUPRC vs full |
|---|:---:|:---:|:---:|:---:|
| full model (spline GAM branches) | 0.857 ± 0.015 | 0.921 | 0.589 | — |
| linear instead of spline branches | 0.823 ± 0.014 | 0.909 | 0.579 | -0.034 |
| without narrative text | 0.793 ± 0.022 | 0.881 | 0.582 | -0.064 |
| without graph features | 0.855 ± 0.015 | 0.920 | 0.589 | -0.002 |
| structured + temporal only | 0.791 ± 0.021 | 0.880 | 0.580 | -0.066 |

**False alarms on benign look-alikes** (share of clean filings that land in the top 10%)

| Method | Benign look-alikes (decoys) | Other clean filings |
|---|:---:|:---:|
| Rules (11 LFs, noisy-OR) | 5.01% | 2.54% |
| Isolation Forest + robust-z | 5.99% | 2.63% |
| Gradient boosting (black box) | 0.03% | 0.02% |
| TaxGuard fusion | 0.12% | 0.02% |
| TaxGuard deep multimodal | 0.21% | 0.06% |

**Throughput** (single process, 2-core cloud VM)

| Stage | Rate | Notes |
|---|---:|---|
| IRS XML parsing (streamed from ZIP) | 1,607 returns/s | 2,000 returns, 14,326 officers, 0 failures, 100% field round-trip agreement |
| Feature engineering | 13,974 rows/s | 53 features + text, 8,087 rows |
| Scoring | 40,174 rows/s | fused score + routing |
| Scoring with explanations | 5,678 rows/s | all reasons for every row |

</details>

Full protocol and generator design: [docs/BENCHMARK.md](docs/BENCHMARK.md) ·
raw numbers: [benchmarks/results/results.json](benchmarks/results/results.json)

---

## 🚀 Quick start

```bash
git clone <this repository> taxguard-xai && cd taxguard-xai
python -m venv .venv && source .venv/bin/activate
pip install -e '.[api,dev]'          # add ,deep for the PyTorch branch

form990-xai real-sample               # label-free review queue on real public filings
form990-xai benchmark --quick         # 10-second TaxGuard-Bench
pytest -q                             # 61 tests
```

`real-sample` runs the whole label-free workflow on 15 real organization-years from three
Washington nonprofits and writes a quality audit, weak signals, anomaly scores, a checksummed
anomaly model and a review bundle (`review_queue.csv / .jsonl / .html`) to `artifacts/real_sample/`.

---

## 🧭 How it works

```mermaid
flowchart LR
    subgraph S[" Sources "]
        X[IRS TEOS XML<br/>ZIP archives]
        P[ProPublica API v2]
    end
    X --> PA[Safe streaming parser<br/>84 aliases · HMAC pseudonyms]
    P --> NO
    PA --> NO[Validated tables<br/>filings · officers · relations]
    NO --> QA[Quality audit<br/>reconciliation · gaps · duplicates]
    NO --> FE[53 leakage-safe features<br/>+ narrative text]
    NO --> PG[Analytical peer graph<br/>derived_* edges only]
    PG --> FE
    FE --> WS[11 labeling functions<br/>noisy-OR]
    FE --> AN[Isolation Forest<br/>robust-z reasons]
    FE --> MO[Spline-GAM · TF-IDF · graph<br/>grouped OOF stacking]
    FE --> DL[TCN · GATv2 · Transformer<br/>optional]
    WS --> RQ[Review bundle<br/>CSV · JSONL · HTML]
    AN --> RQ
    MO --> RQ
    QA --> RQ
    MO --> EV[Backtests · calibration<br/>drift · TaxGuard-Bench]
```

| Mode | You have | Command | Output |
|---|---|---|---|
| **Label-free** | filings only | `form990-xai anomaly` · `form990-xai weak-label` | percentiles + robust-z reasons; rule votes with thresholds |
| **Weak supervision** | filings only | `weak-label`, then `train` on the weak labels | a first supervised model — treat as a hypothesis generator |
| **Supervised** | reviewed labels | `backtest` → `train` → `score --review-dir` | calibrated scores, exact explanations, routing, review bundle |

<details>
<summary><b>⌨️ Full CLI reference</b> (<code>form990-xai</code>, alias <code>taxguard</code>)</summary>

```bash
# acquire
form990-xai discover --year 2026 --output artifacts/irs_catalog.json
form990-xai download --year 2026 --period 01A --output-dir data/raw/irs/2026 --max-gb 8
form990-xai ingest --archive data/raw/irs/2026/2026_TEOS_XML_01A.zip --output-dir data/processed/2026_01A
form990-xai fetch-propublica --ein 91-0564748 --ein 91-1935159 --output-dir data/refresh --build-graph

# prepare
form990-xai quality      --filings F.csv --relations R.csv --output-dir artifacts/quality
form990-xai build-graph  --filings F.csv --neighbors 3 --output artifacts/peers.csv

# label-free
form990-xai weak-label   --filings F.csv --relations R.csv --output artifacts/weak.csv
form990-xai anomaly      --filings F.csv --relations R.csv --output artifacts/anomaly.csv --save-model artifacts/anomaly.joblib

# supervised (reviewed labels)
form990-xai backtest     --filings L.csv --relations R.csv --min-train-years 3 --review-budget 0.10 --output-dir artifacts/backtest
form990-xai train        --filings L.csv --relations R.csv --model artifacts/risk_model.joblib
form990-xai score        --filings F.csv --relations R.csv --model artifacts/risk_model.joblib \
                         --output artifacts/scores.csv --explanations artifacts/explanations.jsonl --review-dir artifacts/review
form990-xai drift        --filings F.csv --relations R.csv --output-dir artifacts/drift

# research
form990-xai synthetic    --organizations 300 --output-dir data/synthetic
form990-xai experiment   --config configs/experiment_synthetic.yaml
form990-xai benchmark    --config configs/benchmark.yaml
form990-xai serve        --model artifacts/risk_model.joblib      # FastAPI: /health /model /score
```

`ingest` needs a private pseudonymization key: `export FORM990_ENTITY_SALT=...` (≥ 12 characters,
one per study). `--allow-demo-salt` exists for throwaway demos only.
</details>

---

## 🔍 Explanations you can audit

<p align="center">
  <img src="assets/review_queue.png" alt="Generated review queue (fictional demo cohort)" width="100%">
  <br><sub>A generated <code>review_queue.html</code> for a fictional demo cohort: rule signals, model reasons with values and
  contributions, and the caveat on every page.</sub>
</p>

Every supervised score ships with an explanation whose numbers add up. A real (abridged) output
for a fictional filing whose planted mechanism is *governance breakdown*:

```jsonc
{
  "filing_id": "004366900-2024",
  "risk_score": 0.9996,
  "routing": "priority_review",                  // or second_look_single_branch_alert / routine
  "fusion": {                                    // -1.516 + 6.744 + 2.542 - 0.061 = 7.708 = logit(0.9996)
    "structured_temporal": {"probability": 0.996, "fusion_weight": 0.809, "contribution": 6.744},
    "text":                {"probability": 0.858, "fusion_weight": 1.087, "contribution": 2.542},
    "graph":               {"probability": 0.134, "fusion_weight": 0.249, "contribution": -0.061}
  },
  "fusion_intercept": -1.516,
  "structured_temporal_reasons": [
    {"feature": "independent_board_share", "value": 0.40, "fused_contribution": 5.228, "family": "governance"},
    {"feature": "material_diversion",      "value": 1.0,  "fused_contribution": 1.333, "family": "governance"}
  ],
  "text_reasons": [{"token": "not", "contribution": 0.521}, {"token": "does not", "contribution": 0.317}],
  "interpretation": "screening priority only; not a compliance finding"
}
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/figures/explanations_dark.svg">
  <img alt="Explanation hit-rate and deletion faithfulness" src="benchmarks/results/figures/explanations_light.svg" width="100%">
</picture>

- **Hit-rate.** For true positives in the top 10%, the top-1 reason names the planted mechanism
  85% of the time (top-3: 97%).
- **Faithfulness.** Replacing the top-3 reasons with training medians pushes 91% of those
  records below the review threshold; replacing three random features moves 0.4%.

More in [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md).

---

## 🐍 Python API

```python
from form990_xai.synthetic import generate_synthetic_dataset
from form990_xai.model import RiskScreeningModel
from form990_xai.weak_supervision import apply_review_signals
from form990_xai.anomaly import ExplainableAnomalyDetector

filings, relations = generate_synthetic_dataset(organizations=300, years=(2020, 2021, 2022, 2023, 2024))
history = filings[filings.tax_year <= 2023]

# label-free
weak = apply_review_signals(filings, relations)                # votes, noisy-OR probability, reasons
anomaly = ExplainableAnomalyDetector().fit(history, relations).score(filings, relations)

# supervised
model = RiskScreeningModel().fit(history, relations[relations.tax_year <= 2023])
scores, explanations = model.predict(filings.drop(columns="label"), relations)
print(model.metadata["stacking"]["fusion_weights"])
print(model.global_importance().head(10))
model.save("artifacts/risk_model.joblib")                     # + SHA-256 manifest, verified on load
```

<details>
<summary><b>🧠 Optional deep multimodal model</b></summary>

```python
from form990_xai.deep.train import DeepMultimodalRiskModel, DeepSettings

deep = DeepMultimodalRiskModel(DeepSettings(epochs=30)).fit(history, relations[relations.tax_year <= 2023])
deep_scores = deep.predict(filings, relations)        # risk + per-branch scores + per-record fusion weights
deep.explain(filings, relations, [deep_scores.filing_id.iloc[0]])
# → integrated gradients over the filing history, token attributions, GATv2 edge attention
```

Dilated causal TCN over the last four filings · two GATv2 layers over a typed filing graph (temporal,
shared officer, disclosed organization, analytical peer) · a compact Transformer over the narrative ·
reliability gates that weight each branch per record. Details: [docs/DEEP_MODEL.md](docs/DEEP_MODEL.md).
</details>

---

## 🏛️ Data

| Source | What | How |
|---|---|---|
| **Checked-in real snapshot** | 15 organization-years, 3 Washington nonprofits, top-line facts, SHA-256 manifest, no person data, no labels | `form990-xai real-sample` |
| **Official IRS TEOS XML** | every e-filed 990 / 990-EZ / 990-PF | `discover` → `download` → `ingest` |
| **ProPublica Nonprofit Explorer API v2** | organization histories, no key required | `fetch-propublica` (raw responses cached and hashed) |
| **Synthetic cohorts** | fictional organizations with planted mechanisms (EINs start with `00`) | `synthetic`, `benchmark` |

See [docs/DATA.md](docs/DATA.md) for provenance, pseudonymization and tax-year conventions.

---

## 🗂️ Repository layout

```text
src/form990_xai/
├── schema.py  entities.py  provenance.py  quality.py        contracts, pseudonyms, fingerprints, audits
├── xml_parser.py  irs_download.py  public_data.py           acquisition and parsing
├── features.py  peer_graph.py                               53 features, analytical graph
├── weak_supervision.py  anomaly.py                          label-free signals
├── model.py  evaluation.py  drift.py                        supervised model, backtests, monitoring
├── review.py  templates/                                    human-review bundles
├── experiment.py  benchmark.py  benchmark_plots.py          experiments and TaxGuard-Bench
├── cli.py  api.py                                           interfaces
└── deep/   dataset.py  models.py  train.py  explainability.py
configs/       benchmark, experiment and deep-model configs
schemas/       JSON Schema contracts (filings, relations, review records)
benchmarks/    results.json, leaderboard.md and figures
data/          real public snapshot with provenance
docs/          architecture, methodology, explainability, benchmark, data, governance, threat model
tests/         61 tests: parser fixtures, workflows, CLI, API, benchmark, deep model, security
```

---

## 🛡️ Responsible use

Before any real decision support: freeze and fingerprint the cohort · resolve amendments ·
create independently reviewed labels · use out-of-time testing and review-budget metrics ·
check subgroup performance and calibration · test explanation usefulness with reviewers ·
verify every flagged record against the original filing · record reviewer decisions ·
stop on material drift or failed validation.

[Governance & label protocol](docs/GOVERNANCE.md) · [Threat model](docs/THREAT_MODEL.md) ·
[Model card](docs/MODEL_CARD.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

## 📚 Documentation

[Architecture](docs/ARCHITECTURE.md) · [Methodology](docs/METHODOLOGY.md) ·
[Explainability](docs/EXPLAINABILITY.md) · [TaxGuard-Bench](docs/BENCHMARK.md) ·
[Deep model](docs/DEEP_MODEL.md) · [Data](docs/DATA.md) · [Changelog](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md)

## 📄 License & citation

MIT — see [LICENSE](LICENSE). If you use TaxGuard-XAI or TaxGuard-Bench, please cite it via
[CITATION.cff](CITATION.cff). Public filing data remain subject to their sources' terms.
