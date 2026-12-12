from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from form990_xai.review import build_review_queue, write_review_bundle
from form990_xai.schema import FILING_COLUMNS, RELATION_COLUMNS, validate_filings
from form990_xai.weak_supervision import LABELING_FUNCTIONS, apply_review_signals, noisy_or
from form990_xai.xml_parser import UnsafeXMLError, parse_return_bytes

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"


def test_doctype_and_entities_are_rejected() -> None:
    payload = b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaa">]><Return>&a;</Return>'
    with pytest.raises(UnsafeXMLError):
        parse_return_bytes(payload)


def test_review_html_escapes_untrusted_text_and_drops_unsafe_links(tmp_path: Path) -> None:
    filings = validate_filings(
        pd.DataFrame(
            [
                {
                    "filing_id": "x-1",
                    "ein": "123456789",
                    "tax_year": 2024,
                    "organization_name": "<script>alert('x')</script>",
                    "source_url": "javascript:alert(1)",
                },
                {
                    "filing_id": "x-2",
                    "ein": "987654321",
                    "tax_year": 2024,
                    "organization_name": "Safe Org",
                    "source_url": "https://example.org/filing",
                },
            ]
        )
    )
    anomaly = pd.DataFrame(
        {"filing_id": ["x-1", "x-2"], "anomaly_percentile": [0.9, 0.1], "anomaly_reasons_json": ["[]", "[]"]}
    )
    queue = build_review_queue(filings, anomaly_scores=anomaly)
    paths = write_review_bundle(queue, tmp_path)
    html = Path(paths["html"]).read_text()
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "javascript:alert" not in html
    assert 'href="https://example.org/filing"' in html


def test_noisy_or_matches_closed_form() -> None:
    confidence = np.array([lf.confidence for lf in LABELING_FUNCTIONS])
    votes = np.full((1, len(LABELING_FUNCTIONS)), -1)
    votes[0, [0, 4]] = 1
    expected = 1 - 0.95 * (1 - confidence[0]) * (1 - confidence[4])
    assert noisy_or(votes, confidence)[0] == pytest.approx(expected)


def test_weak_signals_explain_their_votes() -> None:
    frame = pd.DataFrame(
        [
            {
                "filing_id": "a",
                "ein": "1",
                "tax_year": 2024,
                "total_revenue": 100.0,
                "total_expenses": 90.0,
                "material_diversion": 1,
                "narrative": "An excess benefit transaction was identified.",
            }
        ]
    )
    result = apply_review_signals(frame)
    signals = result.labels.loc[0, "active_signals"].split(",")
    assert {"material_diversion_disclosed", "narrative_red_flag"} <= set(signals)
    items = json.loads(result.labels.loc[0, "signal_explanations_json"])
    assert all("family" in item and "threshold" in item for item in items)


def test_json_schemas_match_table_contracts() -> None:
    filings_schema = json.loads((SCHEMAS / "filings.schema.json").read_text())
    relations_schema = json.loads((SCHEMAS / "relations.schema.json").read_text())
    assert set(filings_schema["properties"]) - {"label"} == set(FILING_COLUMNS)
    assert set(relations_schema["properties"]) == set(RELATION_COLUMNS)
    assert set(filings_schema["required"]) == {"filing_id", "ein", "tax_year"}
