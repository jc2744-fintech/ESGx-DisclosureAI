# TaxGuard-Bench protocol

TaxGuard-Bench asks one operational question — *if reviewers can open only the top k% of
filings, how many review-worthy filings do they find, and do the explanations point at the
real cause?* — on data where the cause is known.

> Synthetic results validate the pipeline and the explanation machinery. They are **not**
> estimates of real-world detection performance, which requires independently reviewed
> labels (see [GOVERNANCE.md](GOVERNANCE.md)).

## Cohorts

`form990_xai.synthetic.generate_synthetic_benchmark` builds fictional organizations with
realistic structure:

* six NTEE sectors with sector-specific revenue scale, program ratios, contribution
  dependence, grant-making and leverage; fiscal years ending June, September or December;
* an unbalanced panel (20% of organizations start filing late, 5% stop early);
* Part VII officers with turnover, community leaders serving on 2–4 boards, Schedule R
  related-organization systems, occasional benign Schedule L transactions;
* accounting identities that hold exactly, so the data-quality audit reports zero issues.

About 20% of organizations carry one or two **planted mechanisms** with random onset,
persistence (88% per year) and intensity (0.5–1.4×):

| Mechanism | Visible through | What changes |
|---|---|---|
| `overhead_inflation` | financial ratios | program share falls, management/fundraising rise |
| `governance_breakdown` | Part VI answers (+ sometimes Schedule O text) | missing policies, low board independence, family relationships, occasional diversion disclosure |
| `insider_benefit` | ratios + Schedule L | officer compensation and interested-person transactions rise |
| `financial_distress` | time series | repeated deficits, rising leverage |
| `revenue_anomaly` | time series | contribution-driven revenue spike, then a crash |
| `narrative_disclosure` | narrative text only | sentences about insider loans, excess-benefit transactions, diversion… |
| `network_exposure` | officer graph | "hub" persons sitting on every board of a small ring |

Benign **decoys** (≈30% of clean organizations) imitate single cues: capital campaigns,
start-up overhead, bond-financed leverage, small boards without policies, community
interlocks, planned deficits, and narratives that mention loans, investigations or
affiliated foundations innocently. Observed labels have 3% random noise.

## Split and tracks

* **Out-of-time**: fit on tax years ≤ 2022; evaluate on 2023–2024. Features only look
  backwards; relations are filtered to allowed years when fitting.
* **Seeds**: five cohorts of 1,500 organizations, seeds 100–104. Model design and defaults
  were developed on seeds 0–7; seeds 100–104 were run only for the reported results.
* **Tracks**: label-free (rules, Isolation Forest), weak labels only (fusion trained on
  noisy-OR weak labels), and reviewed labels (single branches, gradient boosting, fusion,
  deep model).

## Metrics

| Metric | Definition |
|---|---|
| AUROC, AUPRC | ranking quality on 2023–2024 filings (observed labels) |
| Precision / recall @ k% | reviewers open the top k% (k = 5, 10, 20) |
| ECE, Brier | calibration (Isolation Forest scores are percentiles, not probabilities: not reported) |
| Mechanism recall | share of positives with a given planted mechanism inside the top 10% |
| Decoy flag rate | share of decoy negatives inside the top 10% (vs. plain negatives) |
| Explanation hit-rate | top-1 / top-3 explanation families name the planted mechanism (single-mechanism true positives in the top 10%) |
| Deletion faithfulness | score drop after replacing a record's top-3 positive reasons with training medians, vs. three random features |
| Label-noise robustness | AUPRC when 0–40% of training labels are flipped (seed 100) |
| Ablations | fusion with linear branches, without narrative text, without graph features |
| Throughput | XML returns parsed per second (with a field-level round-trip check), feature rows/s, scoring rows/s with and without explanations |

## Running it

```bash
form990-xai benchmark --config configs/benchmark.yaml --output-dir benchmarks/results   # ≈ 8 min on 2 CPU cores
form990-xai benchmark --quick --output-dir /tmp/bench                                   # ≈ 10 s, CI size
```

Outputs: `results.json` (everything, including per-seed values and the environment),
`leaderboard.md`, `mechanism_recall.csv`, `label_noise.csv`, and light/dark SVG figures in
`figures/`.

## Known limitations

* The generator encodes the author's assumptions about how review-worthy patterns look;
  methods that share those assumptions (including the labeling functions) are favored.
* Mechanisms are independent across organizations except for network rings; real
  misconduct can be coordinated and adaptive.
* Throughput numbers are single-process and hardware-dependent.
