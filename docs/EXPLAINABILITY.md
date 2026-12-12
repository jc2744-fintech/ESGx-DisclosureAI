# Explainability

TaxGuard-XAI treats explanations as a product requirement, not a post-hoc add-on. Each
component emits explanations that are **exact for that component**; none of them is a
claim about causation or wrongdoing.

## What a supervised explanation contains

```jsonc
{
  "filing_id": "006855732-2024",
  "risk_score": 0.94,
  "routing": "priority_review",
  "fusion": {                         // fused logit = intercept + Σ contribution
    "structured_temporal": {"probability": 0.97, "logit": 4.1, "fusion_weight": 0.78, "contribution": 3.2},
    "text":                {"probability": 0.41, "logit": 0.3, "fusion_weight": 1.13, "contribution": 0.34},
    "graph":               {"probability": 0.62, "logit": 0.9, "fusion_weight": 0.22, "contribution": 0.2}
  },
  "structured_temporal_reasons": [    // Σ contributions = branch logit − intercept
    {"feature": "related_party_ratio", "value": 0.114, "contribution": 2.1, "fused_contribution": 1.64,
     "direction": "raises priority", "family": "insider_benefit",
     "description": "reported interested-person transactions as a share of expenses"}
  ],
  "text_reasons": [{"token": "excess benefit", "tfidf": 0.21, "contribution": 0.42, "direction": "raises priority"}],
  "graph_reasons": [ ... ],
  "interpretation": "screening priority only; not a compliance finding"
}
```

## Exactness

* **Additive tabular branches.** For the spline GAM, feature *j*'s contribution is the sum
  of its basis terms `Σ_b coef_b · z_b(x_j)`. Contributions plus the intercept equal the
  branch logit exactly. Contributions are relative to the average training record.
* **Text branch.** A token's contribution is `coef_t · tfidf_t`; the sum over the record's
  tokens plus the intercept equals the text logit.
* **Fusion.** `fused_logit = intercept + Σ_b w_b · logit_b` with `w_b ≥ 0`, so
  `fused_contribution = w_b × feature contribution` is directly comparable across branches.

## Label-free explanations

* **Weak supervision**: every non-abstaining rule with its value, threshold, vote, declared
  confidence and explanation family.
* **Anomaly**: the features with the largest robust z-scores, the reference median and the
  direction ("above / below reference").

## Deep model explanations

* **Temporal**: integrated gradients (trapezoid rule, zero = training-mean baseline) on the
  TCN logit, summed over the time window.
* **Text**: gradient × input on token embeddings, merged across sub-word pieces.
* **Graph**: GATv2 attention on incoming edges, with edge types (temporal predecessor,
  shared officer, disclosed organization, analytical peer).
* **Fusion**: per-record reliability weights (softmax over branch gates).

Attention is reported as *what the model attended to*, which is not the same as feature
importance; integrated gradients and gradient × input are approximations for non-linear
networks. Prefer the additive model when exact attributions matter.

## How explanation quality is tested (TaxGuard-Bench)

1. **Mechanism hit-rate.** Synthetic positives carry a *planted* mechanism (e.g. insider
   benefit). For true positives in the top 10% with a single mechanism, we check whether
   the top-1 / top-3 explanation families name it.
2. **Deletion faithfulness.** For true positives, we replace the record's top-3 positive
   reasons with training medians (or remove the narrative tokens) and measure the score
   drop, versus replacing three random features. Faithful explanations produce large drops
   for the named reasons and small drops for random ones.

## Limits

* Explanations describe the model, not the organization. A reason such as
  "officer compensation share" means the model relies on it, not that compensation is
  improper.
* Correlated features share credit unpredictably in any additive model; read families
  (governance, insider benefit…) rather than single features when they disagree.
* Narrative tokens can reflect writing style. Always read the full filing.
