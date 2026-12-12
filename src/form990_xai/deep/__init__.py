"""Optional deep-learning branch (``pip install taxguard-xai[deep]``).

``dataset`` and ``explainability`` are NumPy-only and always importable. ``models`` and
``train`` require PyTorch; they implement a dilated temporal convolution network, a
pure-PyTorch GATv2 graph encoder, a compact Transformer narrative encoder, and a
reliability-gated late-fusion model - with integrated gradients, token attributions and
edge attention as built-in explanations.
"""

from .dataset import GraphArrays, TemporalArrays, build_graph_arrays, build_temporal_arrays, build_text_records
from .explainability import Attribution, aggregate_token_attributions, top_numeric_attributions

__all__ = [
    "Attribution",
    "GraphArrays",
    "TemporalArrays",
    "aggregate_token_attributions",
    "build_graph_arrays",
    "build_temporal_arrays",
    "build_text_records",
    "top_numeric_attributions",
]


def torch_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None
