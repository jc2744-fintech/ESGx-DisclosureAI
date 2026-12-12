"""Analytical comparison graph (temporal predecessors and nearest financial peers).

These edges are *created by code* for representation learning and peer context. They do
not assert affiliation, common control, transactions, or shared personnel, and they are
always typed ``derived_*`` with ``"derived": true`` in their metadata.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .features import build_model_frame
from .schema import RELATION_COLUMNS

PEER_FEATURES = [
    "log_total_revenue",
    "log_total_assets",
    "program_expense_ratio",
    "leverage_ratio",
    "surplus_margin",
    "contribution_dependence",
    "program_revenue_share",
]

_DISCLAIMER = "analytical comparison edge; not a disclosed legal relationship"


def _edge_id(*parts: object) -> str:
    return "rel:" + hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:24]


def build_analytical_graph(
    filings: pd.DataFrame,
    *,
    neighbors: int = 3,
    same_sector: bool = False,
) -> pd.DataFrame:
    """Return ``derived_temporal_predecessor`` and ``derived_peer_similarity`` edges."""
    frame = build_model_frame(filings)
    rows: list[dict[str, object]] = []

    ordered = frame.sort_values(["ein", "tax_year", "filing_id"])
    previous = ordered.groupby("ein")[["filing_id", "tax_year"]].shift(1)
    for (_, current), (_, prior) in zip(ordered.iterrows(), previous.iterrows()):
        if pd.isna(prior["filing_id"]):
            continue
        metadata = {
            "derived": True,
            "method": "same EIN, immediately preceding available tax year",
            "gap_years": int(current["tax_year"] - prior["tax_year"]),
            "disclaimer": _DISCLAIMER,
        }
        rows.append(
            {
                "relation_id": _edge_id("temporal", current["filing_id"], prior["filing_id"]),
                "source_filing_id": current["filing_id"],
                "source_ein": current["ein"],
                "target_id": f"filing:{prior['filing_id']}",
                "target_ein": "",
                "target_name_hash": "",
                "target_kind": "filing",
                "tax_year": int(current["tax_year"]),
                "relation_type": "derived_temporal_predecessor",
                "amount": 0.0,
                "title": "prior-year filing",
                "metadata_json": json.dumps(metadata),
            }
        )

    keys = ["tax_year", "ntee_major"] if same_sector else ["tax_year"]
    for key, group in frame.groupby(keys):
        year = key[0] if isinstance(key, tuple) else key
        if group["ein"].nunique() < 2:
            continue
        values = group[PEER_FEATURES].to_numpy(dtype=float)
        center = np.median(values, axis=0)
        spread = np.median(np.abs(values - center), axis=0) * 1.4826
        std = values.std(axis=0)
        spread = np.where(spread > 1e-9, spread, np.where(std > 1e-9, std, 1.0))
        scaled = (values - center) / spread
        k = min(neighbors, group["ein"].nunique() - 1)
        query = min(len(group), k + 1 + int(group["ein"].duplicated().sum()))
        index = NearestNeighbors(n_neighbors=query).fit(scaled)
        distances, candidates = index.kneighbors(scaled)
        eins = group["ein"].to_numpy()
        filing_ids = group["filing_id"].to_numpy()
        for i in range(len(group)):
            rank = 0
            for distance, j in zip(distances[i], candidates[i]):
                if eins[j] == eins[i] or rank >= k:
                    continue
                rank += 1
                metadata = {
                    "derived": True,
                    "method": f"k-nearest neighbours on robust-scaled financial profile (k={neighbors})",
                    "features": PEER_FEATURES,
                    "same_sector_only": same_sector,
                    "distance": round(float(distance), 6),
                    "rank": rank,
                    "disclaimer": _DISCLAIMER,
                }
                rows.append(
                    {
                        "relation_id": _edge_id("peer", filing_ids[i], filing_ids[j]),
                        "source_filing_id": filing_ids[i],
                        "source_ein": eins[i],
                        "target_id": f"org:{eins[j]}",
                        "target_ein": eins[j],
                        "target_name_hash": "",
                        "target_kind": "organization",
                        "tax_year": int(year),
                        "relation_type": "derived_peer_similarity",
                        "amount": 0.0,
                        "title": "analytical financial peer",
                        "metadata_json": json.dumps(metadata),
                    }
                )
    return pd.DataFrame(rows, columns=RELATION_COLUMNS)
