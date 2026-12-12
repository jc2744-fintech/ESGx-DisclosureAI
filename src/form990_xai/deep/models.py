"""PyTorch encoders and the reliability-gated multimodal fusion model (no PyG / Captum needed)."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover - exercised only without torch
    raise ImportError("form990_xai.deep.models requires PyTorch: pip install 'taxguard-xai[deep]'") from error

_WORD = re.compile(r"[a-z][a-z0-9\-]+|[.]")


# ----------------------------------------------------------------------------- text vocabulary
class Vocabulary:
    PAD, UNK = 0, 1

    def __init__(self, tokens: list[str]) -> None:
        self.itos = ["<pad>", "<unk>", *tokens]
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return _WORD.findall(text.lower())

    @classmethod
    def build(cls, texts: Iterable[str], *, min_freq: int = 2, max_size: int = 8000) -> Vocabulary:
        counts = Counter(token for text in texts for token in cls.tokenize(text))
        tokens = [token for token, count in counts.most_common() if count >= min_freq][:max_size]
        return cls(tokens)

    def encode(self, texts: Iterable[str], max_len: int) -> Tensor:
        rows = []
        for text in texts:
            ids = [self.stoi.get(token, self.UNK) for token in self.tokenize(text)][:max_len]
            rows.append(ids + [self.PAD] * (max_len - len(ids)))
        return torch.tensor(rows, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.itos)


# ----------------------------------------------------------------------------- temporal
class _CausalBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        y = F.gelu(self.conv1(F.pad(x, (self.pad, 0))))
        y = self.dropout(y)
        y = self.conv2(F.pad(y, (self.pad, 0)))
        return F.gelu(x + y)


class TemporalConvRiskModel(nn.Module):
    """Dilated residual causal TCN over an organization's recent filings."""

    def __init__(self, n_features: int, hidden: int = 32, levels: int = 2, kernel: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input = nn.Conv1d(n_features, hidden, 1)
        self.blocks = nn.ModuleList(_CausalBlock(hidden, kernel, 2**level, dropout) for level in range(levels))
        self.head = nn.Linear(hidden, 1)

    def encode(self, sequences: Tensor, mask: Tensor) -> Tensor:
        x = self.input((sequences * mask.unsqueeze(-1)).transpose(1, 2))
        for block in self.blocks:
            x = block(x)
        return x[:, :, -1]

    def forward(self, sequences: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        embedding = self.encode(sequences, mask)
        return self.head(embedding).squeeze(-1), embedding


# ----------------------------------------------------------------------------- graph
def scatter_softmax(scores: Tensor, index: Tensor, num_nodes: int) -> Tensor:
    """Softmax of ``scores`` (E, H) grouped by destination ``index`` (E,)."""
    heads = scores.shape[1]
    maximum = torch.full((num_nodes, heads), -math.inf, dtype=scores.dtype, device=scores.device)
    maximum = maximum.scatter_reduce(0, index.unsqueeze(-1).expand_as(scores), scores, "amax", include_self=True)
    exp = torch.exp(scores - maximum[index])
    total = torch.zeros((num_nodes, heads), dtype=scores.dtype, device=scores.device).index_add(0, index, exp)
    return exp / (total[index] + 1e-16)


class GATv2Layer(nn.Module):
    """GATv2 (Brody et al., 2022) with typed-edge embeddings, implemented in plain PyTorch."""

    def __init__(self, in_dim: int, out_dim: int, heads: int = 2, edge_types: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads, self.out_dim = heads, out_dim
        self.source = nn.Linear(in_dim, heads * out_dim)
        self.target = nn.Linear(in_dim, heads * out_dim)
        self.edge = nn.Embedding(edge_types + 1, heads * out_dim)  # last id = self loop
        self.attention = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.attention)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        n = x.shape[0]
        loops = torch.arange(n, device=x.device)
        src = torch.cat([edge_index[0], loops])
        dst = torch.cat([edge_index[1], loops])
        kinds = torch.cat([edge_type, torch.full((n,), self.edge.num_embeddings - 1, device=x.device)])
        xs = self.source(x).view(n, self.heads, self.out_dim)
        xt = self.target(x).view(n, self.heads, self.out_dim)
        message = xs[src] + self.edge(kinds).view(-1, self.heads, self.out_dim)
        scores = (F.leaky_relu(message + xt[dst], 0.2) * self.attention).sum(-1)
        alpha = scatter_softmax(scores, dst, n)
        weighted = self.dropout(alpha).unsqueeze(-1) * message
        out = torch.zeros((n, self.heads, self.out_dim), dtype=x.dtype, device=x.device).index_add(0, dst, weighted)
        return out.reshape(n, self.heads * self.out_dim), alpha.mean(-1), src, dst


class GraphAttentionRiskModel(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, heads: int = 2, edge_types: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layer1 = GATv2Layer(n_features, hidden, heads, edge_types, dropout)
        self.layer2 = GATv2Layer(hidden * heads, hidden, 1, edge_types, dropout)
        self.norm = nn.LayerNorm(hidden * heads)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: Tensor, edge_index: Tensor, edge_type: Tensor) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        h, _, _, _ = self.layer1(x, edge_index, edge_type)
        h = F.gelu(self.norm(h))
        h, alpha, src, dst = self.layer2(h, edge_index, edge_type)
        h = F.gelu(h)
        return self.head(h).squeeze(-1), h, {"attention": alpha, "source": src, "target": dst}


# ----------------------------------------------------------------------------- text
class NarrativeTransformerModel(nn.Module):
    """Compact Transformer encoder trained from scratch on filing narratives."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 48,
        heads: int = 4,
        layers: int = 2,
        max_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=Vocabulary.PAD)
        self.position = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=2 * d_model, dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def embed(self, tokens: Tensor) -> Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
        return self.embedding(tokens) + self.position(positions)

    def encode_embedded(self, embedded: Tensor, tokens: Tensor) -> Tensor:
        padding = tokens == Vocabulary.PAD
        all_padding = padding.all(dim=1)
        padding = padding.clone()
        padding[all_padding, 0] = False  # avoid NaN for empty narratives
        hidden = self.encoder(embedded, src_key_padding_mask=padding)
        keep = (~padding).unsqueeze(-1).float()
        return (hidden * keep).sum(1) / keep.sum(1).clamp(min=1.0)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        pooled = self.encode_embedded(self.embed(tokens), tokens)
        return self.head(pooled).squeeze(-1), pooled


# ----------------------------------------------------------------------------- fusion
class MultimodalForm990RiskModel(nn.Module):
    """Late fusion with per-record reliability gates.

    Each branch emits a logit ``l_b`` and an embedding ``h_b``; a small gate maps each
    embedding to a reliability score, softmax-normalized across branches into weights
    ``w_b``. The fused logit is ``sum_b w_b * l_b``: every prediction reports its branch
    probabilities and the weight given to each branch.
    """

    BRANCHES = ("temporal", "text", "graph")

    def __init__(
        self,
        temporal: TemporalConvRiskModel,
        text: NarrativeTransformerModel,
        graph: GraphAttentionRiskModel,
        hidden: int,
        d_model: int,
    ):
        super().__init__()
        self.temporal, self.text, self.graph = temporal, text, graph
        self.gates = nn.ModuleList([nn.Linear(hidden, 1), nn.Linear(d_model, 1), nn.Linear(hidden, 1)])
        self.bias = nn.Parameter(torch.zeros(1))

    def fuse(self, logits: list[Tensor], embeddings: list[Tensor]) -> dict[str, Tensor]:
        reliability = torch.cat([gate(h) for gate, h in zip(self.gates, embeddings)], dim=1)
        weights = torch.softmax(reliability, dim=1)
        stacked = torch.stack(logits, dim=1)
        return {"logit": (weights * stacked).sum(1) + self.bias, "branch_logits": stacked, "fusion_weights": weights}

    def forward(
        self,
        sequences: Tensor,
        mask: Tensor,
        tokens: Tensor,
        node_ids: Tensor,
        graph_cache: tuple[Tensor, Tensor] | None = None,
        graph_inputs: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        temporal_logit, temporal_h = self.temporal(sequences, mask)
        text_logit, text_h = self.text(tokens)
        if graph_cache is None:
            if graph_inputs is None:
                raise ValueError("graph_inputs or graph_cache is required")
            graph_logits, graph_h, _ = self.graph(*graph_inputs)
        else:
            graph_logits, graph_h = graph_cache
        result = self.fuse(
            [temporal_logit, text_logit, graph_logits[node_ids]], [temporal_h, text_h, graph_h[node_ids]]
        )
        return result


def integrated_gradients(
    forward: Callable[[Tensor], Tensor],
    inputs: Tensor,
    baseline: Tensor | None = None,
    steps: int = 32,
) -> Tensor:
    """Riemann-trapezoid integrated gradients of ``forward(x).sum()`` w.r.t. ``inputs``."""
    baseline = torch.zeros_like(inputs) if baseline is None else baseline
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=inputs.device)
    total = torch.zeros_like(inputs)
    for index, alpha in enumerate(alphas):
        point = (baseline + alpha * (inputs - baseline)).detach().requires_grad_(True)
        output = forward(point).sum()
        (gradient,) = torch.autograd.grad(output, point)
        weight = 0.5 if index in (0, steps) else 1.0
        total += weight * gradient
    return (inputs - baseline) * total / steps
