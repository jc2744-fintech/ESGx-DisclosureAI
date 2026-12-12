# Methodology

## 1. Normalization

All sources are mapped to one filings table (`schemas/filings.schema.json`) and one edge
table (`schemas/relations.schema.json`). EINs are nine-digit strings; Form 990 checkbox
encodings (`X`, `true`, `1`) become `1.0`; `false`/`0` become `0.0`; anything else is missing.

**Tax-year convention.** The XML parser uses the IRS `TaxYr` element (the calendar year in
which the tax period *begins*). ProPublica rows use the source's `tax_prd_yr`. Do not mix
sources in one cohort without harmonizing on `tax_period_end`.

## 2. Features

| Family | Examples | Notes |
|---|---|---|
| Spending efficiency | program / management / fundraising shares, fundraising cost per contributed dollar | Missing functional breakdown → neutral value + `functional_expenses_missing = 1` |
| Insider benefit | officer compensation share, salary share, Schedule L share | |
| Financial distress | surplus margin, leverage, consecutive deficits | |
| Revenue pattern | contribution dependence, log revenue change, volatility, z-score vs own history | |
| Governance | seven Part VI safeguards, independent-board share, gap count | Missing answers are *not* counted as gaps |
| Network | officers, Schedule R links, shared officers, max board seats, neighbors' governance gaps | Disclosed edges only |
| Peer context | gaps to analytical peers' program ratio and margin | `derived_*` edges only |
| Data quality | reconciliation gap, missing-field shares, amended flag, history depth | |

**Neutral values.** When a ratio's inputs are missing, the feature takes a documented
neutral value (`features.NEUTRAL_VALUES`, e.g. program ratio 0.75, leverage 0.35) and a
missingness indicator is set. "Unknown" therefore never looks like "risky".

**No look-ahead.** Temporal features use the current and earlier filings of the same EIN
only. Building features on a table that also contains later years does not change earlier
rows, which is what makes out-of-time evaluation valid.

**Text.** The supervised text branch reads the *narrative* (activities, program
accomplishments, Schedule O), not the mission statement or the organization name. Mission
statements identify organizations rather than describe conduct, and in development they
let the model memorize identities. N-grams never cross sentence boundaries.

## 3. Label-free signals

### Weak supervision

Eleven labeling functions vote *review*, *no concern* or abstain. Each has a documented
threshold and a declared confidence (prior precision):

| Labeling function | Votes *review* when | Confidence |
|---|---|---:|
| `low_program_spending` | program share < 0.50 | 0.50 |
| `management_overhead` | management share > 0.35 | 0.40 |
| `fundraising_inefficiency` | > $0.35 fundraising per contributed $1 | 0.25 |
| `governance_gaps` | ≥ 3 safeguards absent | 0.40 |
| `material_diversion_disclosed` | Part VI line 5 answered yes | 0.90 |
| `insider_compensation` | officer compensation > 10% of expenses | 0.50 |
| `related_party_concentration` | Schedule L > 5% of expenses | 0.50 |
| `sustained_deficits` | ≥ 3 consecutive deficits | 0.30 |
| `revenue_shock` | revenue moved > 2.5× year over year | 0.30 |
| `board_interlock_hub` | an officer sits on ≥ 4 boards | 0.20 |
| `narrative_red_flag` | narrative mentions excess-benefit, insider loans, diversion, inquiries… | 0.70 |

The default label model is a **noisy-OR**: `P(review) = 1 − (1 − 0.05) ∏ (1 − c_j)` over
LFs voting *review*. "No concern" votes are kept for conflict reporting but do not lower the
probability — an organization can be unremarkable on one dimension and still warrant a look
on another. A one-sided, prior-anchored **Dawid–Skene** EM is available
(`--label-model dawid_skene`); in development it over-trusted clusters of correlated rules
(insider compensation and related-party rules fire together), so it is not the default.

### Anomaly discovery

An Isolation Forest is fitted on robust-scaled features (median / MAD, falling back to IQR
and SD). Scores are reported as empirical percentiles against the reference data, and each
record lists the features with the largest robust z-scores.

## 4. Supervised screening model

Three branches, each producing a logit:

1. **Structured + temporal**: an additive model (GAM) — every feature is expanded into
   its own cubic B-spline basis (5 quantile knots) and an L2 logistic regression is fitted
   on the standardized basis. The logit decomposes exactly into one contribution per
   feature, while thresholds and saturation effects are captured.
2. **Text**: TF-IDF (1–2-grams within sentences, sublinear TF) + logistic regression.
3. **Graph**: the same additive model on the 11 graph features.

Branches are trained with balanced class weights. Their logits are produced **out of fold**
with `StratifiedGroupKFold` grouped by EIN, and a **non-negative** logistic regression on
those logits learns global fusion weights (non-negativity keeps "this branch raises
priority" readable). The final branches are refit on all training data. Branch
probabilities are Platt-calibrated on the out-of-fold logits; the fused score is calibrated
by construction because the fusion layer is fitted on unweighted out-of-fold predictions.

**Routing.** Records at or above the training 90th percentile are `priority_review`. A
record below it but with one branch ≥ 0.70 is routed to `second_look_single_branch_alert`,
so a strong single-modality signal is not silently averaged away.

## 5. Evaluation

* **Out-of-time.** Expanding-window folds (`rolling_origin_folds`) train on all years before
  the test year and never on later years. Relations are filtered to the allowed years.
* **Review-budget metrics.** Precision, recall and lift when reviewers can open only the top
  *k*% — the operational question.
* **Calibration.** ECE (10 equal-width bins), Brier score, log loss.
* **Uncertainty.** Organization-level cluster bootstrap for AUROC confidence intervals.
* **Subgroups.** NTEE major group and revenue size band.
* **Drift.** PSI with reference-quantile bins (0.10 moderate, 0.25 major), KS tests and the
  unseen-token rate of narratives.
