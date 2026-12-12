# Deep multimodal model (optional)

```bash
pip install -e '.[deep]'     # PyTorch only; no PyTorch Geometric or Captum required
```

```python
from form990_xai.deep.train import DeepMultimodalRiskModel, DeepSettings

model = DeepMultimodalRiskModel(DeepSettings(epochs=30)).fit(train_filings, train_relations)
scores = model.predict(all_filings, all_relations)            # risk_score + branch scores + fusion weights
reasons = model.explain(all_filings, all_relations, ["006855732-2024"])
model.save("artifacts/deep.pt")                               # + deep.pt.manifest.json (SHA-256)
```

## Components (`form990_xai.deep.models`)

| Component | Input | Design |
|---|---|---|
| `TemporalConvRiskModel` | last 4 filings × 42 structured/temporal features | causal dilated residual Conv1d blocks (dilation 1, 2), GELU, masked padding |
| `GraphAttentionRiskModel` | filing graph, 53 node features, 4 edge types | two **GATv2** layers written in plain PyTorch (scatter softmax via `scatter_reduce` / `index_add`), typed-edge embeddings, self loops |
| `NarrativeTransformerModel` | narrative tokens (≤ 64) | 2-layer Transformer encoder, learned positions, masked mean pooling; vocabulary built on training text |
| `MultimodalForm990RiskModel` | the three embeddings and logits | per-record **reliability gates** → softmax weights → fused logit `Σ w_b · l_b` |

Training (`deep.train`): AdamW, balanced BCE plus 0.3 × per-branch auxiliary losses (keeps
each branch logit meaningful), gradient clipping, early stopping on validation AUPRC with
validation organizations held out by EIN, and Platt calibration on the validation split.
Seeds are fixed; CPU training of a 1,500-organization cohort takes about a minute and a half.

## Graph construction (`deep.dataset.build_graph_arrays`)

One node per filing. Undirected typed edges:

0. `temporal_predecessor` — consecutive filings of the same EIN
1. `shared_officer` — filings in the same tax year listing the same pseudonymous person
2. `disclosed_organization` — Schedule R / Schedule L counterparties with a filing that year
3. `analytical_peer` — `derived_peer_*` edges (kept as their own type, never merged with disclosed links)

## When to use it

On TaxGuard-Bench the deep model is competitive with, but not better than, the additive
stacked model, and its explanations are approximate. Use it for research on richer
representations; use `RiskScreeningModel` where exact, auditable attributions matter.
