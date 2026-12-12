"""Training, calibration, scoring and explanation for the deep multimodal model."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .. import INTERPRETATION, __version__
from ..features import (
    ALL_NUMERIC_FEATURES,
    NARRATIVE_COLUMN,
    STRUCTURED_TEMPORAL_FEATURES,
    build_model_frame,
)
from ..provenance import verify_artifact_manifest, write_artifact_manifest
from ..schema import validate_filings
from ..utils import utc_now_iso
from .dataset import EDGE_TYPES, build_graph_arrays, build_temporal_arrays
from .explainability import aggregate_token_attributions, top_edges, top_numeric_attributions
from .models import F as functional
from .models import (
    GraphAttentionRiskModel,
    MultimodalForm990RiskModel,
    NarrativeTransformerModel,
    TemporalConvRiskModel,
    Vocabulary,
    integrated_gradients,
    torch,
)


@dataclass
class DeepSettings:
    sequence_length: int = 4
    hidden: int = 32
    heads: int = 2
    d_model: int = 48
    text_heads: int = 4
    text_layers: int = 2
    max_tokens: int = 64
    epochs: int = 40
    batch_size: int = 256
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 6
    grad_clip: float = 1.0
    aux_weight: float = 0.3
    dropout: float = 0.1
    valid_fraction: float = 0.15
    seed: int = 0
    threads: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> DeepSettings:
        payload = dict(payload or {})
        unknown = sorted(set(payload) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown deep settings: {unknown}")
        return cls(**payload)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class DeepMultimodalRiskModel:
    """TCN + GATv2 + Transformer with reliability-gated fusion and Platt calibration."""

    def __init__(self, settings: DeepSettings | None = None) -> None:
        self.settings = settings or DeepSettings()
        self.metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ data
    def _texts(self, frame: pd.DataFrame) -> list[str]:
        narrative = frame[NARRATIVE_COLUMN].where(frame[NARRATIVE_COLUMN] != "", "no narrative reported")
        return ("sector " + frame["ntee_major"].astype(str).str.lower() + " . " + narrative).tolist()

    def _prepare(self, filings: pd.DataFrame, relations: pd.DataFrame | None, *, fit: bool) -> dict[str, Any]:
        frame = build_model_frame(filings, relations)
        temporal = build_temporal_arrays(
            filings,
            relations,
            sequence_length=self.settings.sequence_length,
            features=STRUCTURED_TEMPORAL_FEATURES,
            model_frame=frame,
        )
        graph = build_graph_arrays(filings, relations, features=ALL_NUMERIC_FEATURES, model_frame=frame)
        texts = self._texts(frame)
        if fit:
            valid = temporal.sequences[temporal.mask]
            self.temporal_mean_ = valid.mean(axis=0)
            self.temporal_std_ = np.where(valid.std(axis=0) > 1e-6, valid.std(axis=0), 1.0)
            self.node_mean_ = graph.node_features.mean(axis=0)
            self.node_std_ = np.where(graph.node_features.std(axis=0) > 1e-6, graph.node_features.std(axis=0), 1.0)
            self.vocab_ = Vocabulary.build(texts, min_freq=2)
        sequences = np.clip((temporal.sequences - self.temporal_mean_) / self.temporal_std_, -10, 10)
        sequences = sequences * temporal.mask[..., None]
        nodes = np.clip((graph.node_features - self.node_mean_) / self.node_std_, -10, 10)
        return {
            "frame": frame,
            "sequences": torch.tensor(sequences, dtype=torch.float32),
            "mask": torch.tensor(temporal.mask, dtype=torch.float32),
            "tokens": self.vocab_.encode(texts, self.settings.max_tokens),
            "nodes": torch.tensor(nodes, dtype=torch.float32),
            "edge_index": torch.tensor(graph.edge_index, dtype=torch.long),
            "edge_type": torch.tensor(graph.edge_type, dtype=torch.long),
            "labels": None if temporal.labels is None else torch.tensor(temporal.labels, dtype=torch.float32),
        }

    def _build_network(self) -> MultimodalForm990RiskModel:
        s = self.settings
        return MultimodalForm990RiskModel(
            TemporalConvRiskModel(len(STRUCTURED_TEMPORAL_FEATURES), s.hidden, dropout=s.dropout),
            NarrativeTransformerModel(
                len(self.vocab_), s.d_model, s.text_heads, s.text_layers, s.max_tokens, s.dropout
            ),
            GraphAttentionRiskModel(len(ALL_NUMERIC_FEATURES), s.hidden, s.heads, len(EDGE_TYPES), s.dropout),
            hidden=s.hidden,
            d_model=s.d_model,
        )

    def _forward(self, data: dict[str, Any], index: torch.Tensor, graph_cache=None) -> dict[str, torch.Tensor]:
        if graph_cache is None:
            logits, hidden, _ = self.network_.graph(data["nodes"], data["edge_index"], data["edge_type"])
            graph_cache = (logits, hidden)
        return self.network_(
            data["sequences"][index], data["mask"][index], data["tokens"][index], index, graph_cache=graph_cache
        )

    # ------------------------------------------------------------------ training
    def fit(self, filings: pd.DataFrame, relations: pd.DataFrame | None = None) -> DeepMultimodalRiskModel:
        s = self.settings
        seed_everything(s.seed)
        torch.set_num_threads(s.threads)
        validated = validate_filings(filings, require_label=True)
        data = self._prepare(validated, relations, fit=True)
        labels = data["labels"]
        frame = data["frame"]
        rng = np.random.default_rng(s.seed)
        orgs = frame["ein"].unique()
        valid_orgs = set(rng.choice(orgs, size=max(1, int(round(s.valid_fraction * len(orgs)))), replace=False))
        is_valid = frame["ein"].isin(valid_orgs).to_numpy()
        if labels[torch.tensor(is_valid)].unique().numel() < 2 or labels[torch.tensor(~is_valid)].unique().numel() < 2:
            is_valid = rng.random(len(frame)) < s.valid_fraction
        train_index = torch.tensor(np.flatnonzero(~is_valid), dtype=torch.long)
        valid_index = torch.tensor(np.flatnonzero(is_valid), dtype=torch.long)
        positives = float(labels[train_index].sum())
        pos_weight = torch.tensor((len(train_index) - positives) / max(positives, 1.0))

        self.network_ = self._build_network()
        optimizer = torch.optim.AdamW(self.network_.parameters(), lr=s.learning_rate, weight_decay=s.weight_decay)
        best_state, best_score, stale, history = None, -np.inf, 0, []
        for epoch in range(1, s.epochs + 1):
            self.network_.train()
            permutation = train_index[torch.randperm(len(train_index))]
            losses = []
            for start in range(0, len(permutation), s.batch_size):
                batch = permutation[start : start + s.batch_size]
                output = self._forward(data, batch)
                target = labels[batch]
                loss = functional.binary_cross_entropy_with_logits(output["logit"], target, pos_weight=pos_weight)
                aux = (
                    sum(
                        functional.binary_cross_entropy_with_logits(
                            output["branch_logits"][:, b], target, pos_weight=pos_weight
                        )
                        for b in range(3)
                    )
                    / 3
                )
                total = loss + s.aux_weight * aux
                optimizer.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.network_.parameters(), s.grad_clip)
                optimizer.step()
                losses.append(total.item())
            self.network_.eval()
            with torch.no_grad():
                valid_logit = self._forward(data, valid_index)["logit"].numpy()
            score = float(average_precision_score(labels[valid_index].numpy(), valid_logit))
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "valid_average_precision": score})
            if score > best_score + 1e-4:
                best_score, best_state, stale = score, copy.deepcopy(self.network_.state_dict()), 0
            else:
                stale += 1
                if stale >= s.patience:
                    break
        if best_state is not None:
            self.network_.load_state_dict(best_state)
        self.network_.eval()
        with torch.no_grad():
            valid_logit = self._forward(data, valid_index)["logit"]
        self.calibration_ = self._platt(valid_logit.numpy(), labels[valid_index].numpy())
        self.metadata = {
            "model_version": f"deep-multimodal-{__version__}",
            "trained_at": utc_now_iso(),
            "training_rows": len(frame),
            "validation_rows": len(valid_index),
            "best_valid_average_precision": best_score,
            "epochs_run": len(history),
            "history": history,
            "settings": s.to_dict(),
            "vocabulary_size": len(self.vocab_),
            "parameters": int(sum(p.numel() for p in self.network_.parameters())),
            "interpretation": INTERPRETATION,
        }
        return self

    @staticmethod
    def _platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        from sklearn.linear_model import LogisticRegression

        if len(np.unique(y)) < 2:
            return (1.0, 0.0)
        model = LogisticRegression(C=1e4, max_iter=1000).fit(logits.reshape(-1, 1), y)
        return float(model.coef_[0, 0]), float(model.intercept_[0])

    # ------------------------------------------------------------------ scoring
    def predict(self, filings: pd.DataFrame, relations: pd.DataFrame | None = None) -> pd.DataFrame:
        data = self._prepare(filings.drop(columns="label", errors="ignore"), relations, fit=False)
        index = torch.arange(len(data["frame"]))
        with torch.no_grad():
            output = self._forward(data, index)
        a, b = self.calibration_
        logits = output["logit"].numpy()
        branch = torch.sigmoid(output["branch_logits"]).numpy()
        weights = output["fusion_weights"].numpy()
        frame = data["frame"]
        result = pd.DataFrame(
            {
                "filing_id": frame["filing_id"].to_numpy(),
                "ein": frame["ein"].to_numpy(),
                "tax_year": frame["tax_year"].to_numpy(),
                "risk_score": 1.0 / (1.0 + np.exp(-(a * logits + b))),
            }
        )
        for column, name in enumerate(MultimodalForm990RiskModel.BRANCHES):
            result[f"{name}_branch_score"] = branch[:, column]
            result[f"{name}_fusion_weight"] = weights[:, column]
        return result

    def explain(
        self, filings: pd.DataFrame, relations: pd.DataFrame | None, filing_ids: list[str], k: int = 5
    ) -> list[dict[str, Any]]:
        """Integrated gradients (temporal), gradient x input (tokens), attention (edges)."""
        data = self._prepare(filings.drop(columns="label", errors="ignore"), relations, fit=False)
        frame = data["frame"]
        lookup = pd.Series(np.arange(len(frame)), index=frame["filing_id"].to_numpy())
        net = self.network_
        with torch.no_grad():
            graph_logits, graph_hidden, graph_info = net.graph(data["nodes"], data["edge_index"], data["edge_type"])
        attention = graph_info["attention"].numpy()
        edge_index = np.stack([graph_info["source"].numpy(), graph_info["target"].numpy()])
        edge_kinds = np.concatenate([data["edge_type"].numpy(), np.full(len(frame), len(EDGE_TYPES))])
        type_names = [*EDGE_TYPES, "self"]
        names = frame["filing_id"].to_numpy()
        explanations = []
        for filing_id in filing_ids:
            row = int(lookup[filing_id])
            index = torch.tensor([row])
            with torch.no_grad():
                output = net(
                    data["sequences"][index],
                    data["mask"][index],
                    data["tokens"][index],
                    index,
                    graph_cache=(graph_logits, graph_hidden),
                )
            mask = data["mask"][index]
            ig = integrated_gradients(lambda x, m=mask: net.temporal(x, m)[0], data["sequences"][index])[0]
            per_feature = ig.sum(0).numpy()
            current = data["sequences"][row, -1].numpy() * self.temporal_std_ + self.temporal_mean_
            tokens = data["tokens"][index]
            embedded = net.text.embed(tokens).detach().requires_grad_(True)
            text_logit = net.text.head(net.text.encode_embedded(embedded, tokens)).sum()
            (gradient,) = torch.autograd.grad(text_logit, embedded)
            token_scores = (gradient * embedded).sum(-1)[0].detach().numpy()
            token_strings = [self.vocab_.itos[int(t)] for t in tokens[0]]
            weights = output["fusion_weights"][0].detach().numpy()
            explanations.append(
                {
                    "filing_id": filing_id,
                    "branch_probabilities": dict(
                        zip(MultimodalForm990RiskModel.BRANCHES, torch.sigmoid(output["branch_logits"][0]).tolist())
                    ),
                    "fusion_weights": dict(zip(MultimodalForm990RiskModel.BRANCHES, weights.tolist())),
                    "temporal_integrated_gradients": [
                        a.to_dict()
                        for a in top_numeric_attributions(STRUCTURED_TEMPORAL_FEATURES, current, per_feature, k)
                    ],
                    "token_attributions": [
                        a.to_dict() for a in aggregate_token_attributions(token_strings, token_scores, k)
                    ],
                    "edge_attention": top_edges(edge_index, attention, row, names, edge_kinds, type_names, k),
                    "interpretation": INTERPRETATION,
                }
            )
        return explanations

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        state = {key: value for key, value in self.__dict__.items() if key != "network_"}
        torch.save({"state": state, "network": self.network_.state_dict()}, target)
        write_artifact_manifest(
            target, {"kind": "deep_multimodal_model", "model_version": self.metadata.get("model_version")}
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> DeepMultimodalRiskModel:
        verify_artifact_manifest(path)
        payload = torch.load(path, weights_only=False)  # integrity verified above; load only trusted artifacts
        model = cls.__new__(cls)
        model.__dict__.update(payload["state"])
        model.network_ = model._build_network()
        model.network_.load_state_dict(payload["network"])
        model.network_.eval()
        return model
