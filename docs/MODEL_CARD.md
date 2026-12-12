# Model card — `RiskScreeningModel` (TaxGuard fusion)

| | |
|---|---|
| **Type** | Stacked ensemble of three interpretable branches: spline-GAM logistic regression on 41 structured/temporal features, TF-IDF logistic regression on filing narratives, spline-GAM logistic regression on 11 graph features; non-negative logistic fusion fitted on grouped out-of-fold logits |
| **Output** | `risk_score` in [0, 1] (screening priority), calibrated branch probabilities, routing (`priority_review`, `second_look_single_branch_alert`, `routine`), exact additive explanations |
| **Intended use** | Ranking Form 990 filings for human verification by trained reviewers, with the original filing at hand |
| **Out of scope** | Determinations of fraud, noncompliance, intent or liability; automated adverse actions; ranking individuals; use on populations it was not validated on |
| **Training data** | Whatever reviewed labels you supply. The repository ships no real labels; benchmark numbers come from synthetic cohorts |
| **Version** | `risk-screening-1.0.0` (stored in `model.metadata["model_version"]` with a training-data fingerprint) |

## Evaluation (TaxGuard-Bench, synthetic, out-of-time, 5 held-out cohorts)

| Metric | TaxGuard fusion | Gradient boosting (reference) |
|---|---|---|
| AUROC | 0.921 ± 0.011 | 0.905 ± 0.011 |
| AUPRC | 0.857 ± 0.015 | 0.843 ± 0.020 |
| Recall @ 10% budget | 0.589 ± 0.025 | 0.593 ± 0.026 |
| ECE | 0.038 ± 0.005 | 0.017 ± 0.005 |

Explanation quality on the same cohorts: the top-1 reason names the planted mechanism for
85% of true positives in the top 10%; removing the top-3 reasons lowers the score by
0.77 on average versus 0.002 for three random features.

These are pipeline-validation numbers on fictional data, not real-world performance.

## Known limitations

* Calibration is weaker than a gradient-boosted model's on the benchmark; recalibrate on a
  held-out, reviewed sample before interpreting scores as probabilities.
* Graph features add little once governance features are present (ablation: within noise).
* The text branch learns the vocabulary of its training narratives; new disclosure styles
  require re-validation (watch `narrative_unseen_token_rate` in drift reports).
* Correlated features share credit in additive explanations; read reason *families*.
* Performance on small organizations with sparse 990-EZ data is untested.

## Ethical considerations

Labels derived from past enforcement can encode historical bias toward particular sectors,
sizes or regions. Report subgroup metrics (`evaluation.subgroup_metrics`), keep label-free
modes as a cross-check, and record every reviewer disposition so errors can be corrected.
