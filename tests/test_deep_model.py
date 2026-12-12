from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from form990_xai.synthetic import generate_synthetic_dataset

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch not installed")


def test_deep_multimodal_trains_scores_explains_and_roundtrips(tmp_path: Path) -> None:
    from form990_xai.deep.train import DeepMultimodalRiskModel, DeepSettings

    filings, relations = generate_synthetic_dataset(40, (2021, 2022, 2023), 11)
    model = DeepMultimodalRiskModel(DeepSettings(epochs=2, batch_size=64, hidden=8, d_model=16, text_layers=1))
    model.fit(filings, relations)
    scores = model.predict(filings, relations)
    assert scores["risk_score"].between(0, 1).all()
    weights = scores[["temporal_fusion_weight", "text_fusion_weight", "graph_fusion_weight"]].sum(axis=1)
    assert np.allclose(weights, 1.0, atol=1e-5)
    explanation = model.explain(filings, relations, [scores["filing_id"].iloc[0]])[0]
    assert explanation["temporal_integrated_gradients"]
    assert set(explanation["fusion_weights"]) == {"temporal", "text", "graph"}
    path = model.save(tmp_path / "deep.pt")
    reloaded = DeepMultimodalRiskModel.load(path)
    assert np.allclose(reloaded.predict(filings, relations)["risk_score"], scores["risk_score"], atol=1e-5)


def test_integrated_gradients_completeness() -> None:
    import torch

    from form990_xai.deep.models import integrated_gradients

    weights = torch.tensor([[0.5, -1.0, 2.0]])

    def forward(x: torch.Tensor) -> torch.Tensor:
        return (weights * x**2).sum(dim=1)

    inputs = torch.tensor([[1.0, 2.0, -1.5]])
    attributions = integrated_gradients(forward, inputs, steps=64)
    assert torch.isclose(attributions.sum(), forward(inputs).sum(), atol=1e-2)


def test_gatv2_attention_is_normalized_per_node() -> None:
    import torch

    from form990_xai.deep.models import GATv2Layer

    torch.manual_seed(0)
    layer = GATv2Layer(4, 3, heads=2, edge_types=2, dropout=0.0)
    x = torch.randn(5, 4)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    _, alpha, _, target = layer(x, edges, torch.tensor([0, 1, 0, 1]))
    totals = torch.zeros(5).index_add(0, target, alpha)
    assert torch.allclose(totals, torch.ones(5), atol=1e-5)
