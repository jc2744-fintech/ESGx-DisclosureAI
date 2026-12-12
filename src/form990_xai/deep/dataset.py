"""NumPy dataset builders for the deep branch: temporal windows, filing graphs, text records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features import ALL_NUMERIC_FEATURES, STRUCTURED_TEMPORAL_FEATURES, build_model_frame
from ..schema import is_derived_relation, validate_filings, validate_relations

EDGE_TYPES = ("temporal_predecessor", "shared_officer", "disclosed_organization", "analytical_peer")


@dataclass
class TemporalArrays:
    sequences: np.ndarray  # (n, L, F) float32, right-aligned: index L-1 is the current filing
    mask: np.ndarray  # (n, L) bool, True where a filing exists
    feature_names: list[str]
    filing_ids: np.ndarray
    labels: np.ndarray | None


@dataclass
class GraphArrays:
    node_features: np.ndarray  # (n, F) float32
    edge_index: np.ndarray  # (2, E) int64, source -> target, undirected (both directions present)
    edge_type: np.ndarray  # (E,) int64 indexing EDGE_TYPES
    feature_names: list[str]
    filing_ids: np.ndarray
    labels: np.ndarray | None


def _frame(filings: pd.DataFrame, relations: pd.DataFrame | None, model_frame: pd.DataFrame | None) -> pd.DataFrame:
    return model_frame if model_frame is not None else build_model_frame(filings, relations)


def _labels(frame: pd.DataFrame) -> np.ndarray | None:
    if "label" in frame.columns and frame["label"].notna().all():
        return frame["label"].to_numpy(dtype=np.float32)
    return None


def build_temporal_arrays(
    filings: pd.DataFrame,
    relations: pd.DataFrame | None = None,
    *,
    sequence_length: int = 4,
    features: list[str] | None = None,
    model_frame: pd.DataFrame | None = None,
) -> TemporalArrays:
    """For each filing, stack the current and up to ``sequence_length - 1`` earlier filings."""
    frame = _frame(filings, relations, model_frame)
    names = list(features or STRUCTURED_TEMPORAL_FEATURES)
    values = frame[names].to_numpy(dtype=np.float32)
    n = len(frame)
    order = np.lexsort((frame["filing_id"].to_numpy(), frame["tax_year"].to_numpy(), frame["ein"].to_numpy()))
    eins = frame["ein"].to_numpy()[order]
    group_start = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        group_start[i] = group_start[i - 1] if eins[i] == eins[i - 1] else i
    sequences = np.zeros((n, sequence_length, len(names)), dtype=np.float32)
    mask = np.zeros((n, sequence_length), dtype=bool)
    sorted_values = values[order]
    for offset in range(sequence_length):
        source = np.arange(n) - offset
        valid = source >= group_start
        rows = order[valid]
        sequences[rows, sequence_length - 1 - offset] = sorted_values[source[valid]]
        mask[rows, sequence_length - 1 - offset] = True
    return TemporalArrays(sequences, mask, names, frame["filing_id"].to_numpy(), _labels(frame))


def build_graph_arrays(
    filings: pd.DataFrame,
    relations: pd.DataFrame | None = None,
    *,
    features: list[str] | None = None,
    model_frame: pd.DataFrame | None = None,
) -> GraphArrays:
    """Filing-level graph: one node per filing, typed undirected edges between filings."""
    frame = _frame(filings, relations, model_frame)
    names = list(features or ALL_NUMERIC_FEATURES)
    node_index = pd.Series(np.arange(len(frame)), index=frame["filing_id"].to_numpy())
    by_org_year = pd.Series(
        np.arange(len(frame)), index=pd.MultiIndex.from_arrays([frame["ein"].to_numpy(), frame["tax_year"].to_numpy()])
    )
    by_org_year = by_org_year[~by_org_year.index.duplicated(keep="last")]
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    types: list[np.ndarray] = []

    def add(src: np.ndarray, dst: np.ndarray, edge_type: int) -> None:
        keep = src != dst
        if keep.any():
            sources.append(src[keep])
            targets.append(dst[keep])
            types.append(np.full(int(keep.sum()), edge_type))

    ordered = frame.sort_values(["ein", "tax_year", "filing_id"])
    same_org = ordered["ein"].to_numpy()[1:] == ordered["ein"].to_numpy()[:-1]
    idx = node_index[ordered["filing_id"].to_numpy()].to_numpy()
    add(idx[1:][same_org], idx[:-1][same_org], 0)

    edges = validate_relations(relations)
    if not edges.empty:
        edges = edges.loc[edges["source_filing_id"].isin(node_index.index)].copy()
        edges["src"] = node_index[edges["source_filing_id"].to_numpy()].to_numpy()
        edges["year"] = frame["tax_year"].to_numpy()[edges["src"].to_numpy()]
        officers = edges.loc[
            (edges["relation_type"] == "officer") & (edges["target_id"] != ""), ["src", "year", "target_id"]
        ]
        if not officers.empty:
            pairs = officers.merge(officers, on=["year", "target_id"], suffixes=("", "_other"))
            pairs = pairs.loc[pairs["src"] < pairs["src_other"], ["src", "src_other"]].drop_duplicates()
            add(pairs["src"].to_numpy(), pairs["src_other"].to_numpy(), 1)
        linked = edges.loc[edges["target_ein"] != ""]
        if not linked.empty:
            keys = list(zip(linked["target_ein"], linked["year"]))
            target = np.array([by_org_year.get(key, -1) for key in keys], dtype=np.int64)
            derived = linked["relation_type"].map(is_derived_relation).to_numpy()
            found = target >= 0
            src = linked["src"].to_numpy()
            add(src[found & ~derived], target[found & ~derived], 2)
            add(src[found & derived], target[found & derived], 3)

    if sources:
        src = np.concatenate(sources)
        dst = np.concatenate(targets)
        kind = np.concatenate(types)
        both = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
        kinds = np.concatenate([kind, kind])
        unique = pd.DataFrame({"s": both[0], "t": both[1], "k": kinds}).drop_duplicates(["s", "t"])
        edge_index = unique[["s", "t"]].to_numpy(dtype=np.int64).T
        edge_type = unique["k"].to_numpy(dtype=np.int64)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_type = np.zeros(0, dtype=np.int64)
    return GraphArrays(
        node_features=frame[names].to_numpy(dtype=np.float32),
        edge_index=edge_index,
        edge_type=edge_type,
        feature_names=names,
        filing_ids=frame["filing_id"].to_numpy(),
        labels=_labels(frame),
    )


def build_text_records(filings: pd.DataFrame) -> pd.DataFrame:
    """Narrative text per filing with a short structural prefix (no organization names)."""
    frame = validate_filings(filings)
    narrative = frame["narrative"].where(frame["narrative"] != "", "no narrative reported")
    prefix = (
        "form "
        + frame["filing_type"].replace("", "990")
        + " sector "
        + frame["ntee_code"].str[:1].replace("", "unknown")
    )
    records = pd.DataFrame({"filing_id": frame["filing_id"], "text": prefix + " . " + narrative})
    if "label" in frame.columns:
        records["label"] = frame["label"]
    return records
