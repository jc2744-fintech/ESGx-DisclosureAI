# Governance and responsible use

> Scores rank records for **human verification**. They are never findings of fraud,
> noncompliance, intent, or legal liability, and must not be used as the sole basis for any
> adverse action.

## Separation of concerns

| Layer | Example | Who may change it |
|---|---|---|
| Facts | `total_revenue`, `material_diversion` from the filing | Only re-ingestion from source |
| Derived features | `program_expense_ratio`, `deficit_run` | Code (versioned) |
| Weak signals | `governance_gaps` vote | Code (versioned) |
| Scores | `risk_score`, `anomaly_percentile` | A validated, fingerprinted model |
| Explanations | contributions, tokens, attention | Generated with the score |
| Reviewer decisions | disposition, notes, corrections | Humans only |

## Label protocol (for supervised use)

1. Define the review question precisely (e.g. "would a qualified reviewer escalate this
   return for follow-up?"). Write it down before labeling.
2. Sample with a documented design (stratified by sector and size); record the sampling
   frame and its fingerprint.
3. Two independent reviewers per record, blind to model scores; adjudicate disagreements;
   report inter-rater agreement (Cohen's κ).
4. Store the label, the reviewer IDs (pseudonymous), the evidence consulted, and the date.
5. Never treat weak labels, anomaly scores, or model outputs as ground truth.

## Pre-deployment checklist

- [ ] Cohort frozen and fingerprinted (`dataset_manifest.json`)
- [ ] Amendments resolved (`quality.resolve_amendments`) and tax-period convention harmonized
- [ ] Independently reviewed labels with agreement statistics
- [ ] Out-of-time backtest with review-budget metrics and calibration
- [ ] Subgroup metrics by sector and size band reviewed for disparities
- [ ] Explanation usefulness tested with reviewers; deletion faithfulness checked
- [ ] Drift monitoring thresholds agreed (PSI ≥ 0.25 → re-validate)
- [ ] Reviewer disposition and correction workflow in place
- [ ] Stop conditions documented (failed validation, material drift, complaints)

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Scores read as accusations | Medium | High | Caveat on every record/response; routing language; training for reviewers |
| Labels encode past enforcement bias | Medium | High | Label protocol; subgroup metrics; label-free modes as a cross-check |
| Small or unusual organizations over-flagged | Medium | Medium | Neutral values for missing data; size-band metrics; peer context features |
| Parser misreads a schema version | Low | High | Alias table, round-trip tests, quality audit, source hash per row |
| Re-identification of people | Low | High | Keyed pseudonyms; names never stored; per-study secrets |
| Model artifact tampering | Low | High | SHA-256 manifests verified before loading |
| Silent population drift | Medium | Medium | PSI/KS drift reports per tax year |
| Over-claiming from synthetic results | Medium | Medium | Benchmark caveats; real-data metrics only from reviewed labels |
