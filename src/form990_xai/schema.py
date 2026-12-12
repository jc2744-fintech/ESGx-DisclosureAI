"""Table contracts for normalized filings and relations.

Every loader in the package funnels data through :func:`validate_filings` and
:func:`validate_relations`, so downstream code can rely on stable column names,
nine-digit string EINs, float numerics, and ``{0, 1, NaN}`` indicators.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd

IDENTIFIER_COLUMNS = ["filing_id", "ein", "tax_year"]

METADATA_TEXT_COLUMNS = [
    "organization_name",
    "filing_type",
    "tax_period_begin",
    "tax_period_end",
    "return_timestamp",
    "state",
    "country",
    "website",
    "source_file",
    "source_url",
    "source_sha256",
    "xml_schema_version",
    "parser_version",
]

NARRATIVE_COLUMNS = ["ntee_code", "mission", "narrative"]

MONEY_COLUMNS = [
    "total_revenue",
    "total_expenses",
    "program_service_expenses",
    "fundraising_expenses",
    "management_expenses",
    "total_assets",
    "total_liabilities",
    "net_assets",
    "contributions",
    "program_service_revenue",
    "investment_income",
    "grants_paid",
    "officer_compensation",
    "other_salaries",
    "related_party_transactions",
]

COUNT_COLUMNS = [
    "voting_members",
    "independent_voting_members",
    "employees_count",
    "volunteers_count",
]

GOVERNANCE_INDICATORS = [
    "conflict_policy",
    "whistleblower_policy",
    "document_retention_policy",
    "material_diversion",
    "financial_statements_audited",
    "audit_committee_oversight",
    "family_or_business_relationships",
]

INDICATOR_COLUMNS = ["amended_return", *GOVERNANCE_INDICATORS]

#: Canonical column order of a normalized filings table (matches ``data/real_sample``).
FILING_COLUMNS = [
    "filing_id",
    "ein",
    "tax_year",
    "organization_name",
    "filing_type",
    "tax_period_begin",
    "tax_period_end",
    "return_timestamp",
    "amended_return",
    "state",
    "country",
    "website",
    "source_file",
    "source_url",
    "source_sha256",
    "xml_schema_version",
    "parser_version",
    *MONEY_COLUMNS,
    *COUNT_COLUMNS,
    *GOVERNANCE_INDICATORS,
    *NARRATIVE_COLUMNS,
]

TEXT_COLUMNS = [*METADATA_TEXT_COLUMNS, *NARRATIVE_COLUMNS]
NUMERIC_COLUMNS = [*MONEY_COLUMNS, *COUNT_COLUMNS]

RELATION_COLUMNS = [
    "relation_id",
    "source_filing_id",
    "source_ein",
    "target_id",
    "target_ein",
    "target_name_hash",
    "target_kind",
    "tax_year",
    "relation_type",
    "amount",
    "title",
    "metadata_json",
]

OFFICER_COLUMNS = [
    "filing_id",
    "ein",
    "tax_year",
    "person_id",
    "title",
    "average_hours_per_week",
    "reportable_compensation",
    "related_org_compensation",
    "other_compensation",
    "is_officer",
    "is_trustee_or_director",
    "is_key_employee",
    "is_highest_compensated",
]

#: Relation types extracted from filings (as opposed to ``derived_*`` analytical edges).
DISCLOSED_RELATION_TYPES = {
    "officer",
    "related_tax_exempt_organization",
    "related_taxable_partnership",
    "related_taxable_corporation",
    "related_disregarded_entity",
    "interested_person_transaction",
    "interested_person_loan",
    "interested_person_grant",
    "service_provider",
}

_TRUE_STRINGS = {"1", "x", "true", "t", "yes", "y"}
_FALSE_STRINGS = {"0", "false", "f", "no", "n"}
_FORM_TYPES = {"990": "990", "990EZ": "990EZ", "990PF": "990PF", "990T": "990T", "990N": "990N"}


def is_derived_relation(relation_type: str) -> bool:
    """Analytical edges created by code are always prefixed with ``derived_``."""
    return str(relation_type).startswith("derived_")


def normalize_ein(value: Any) -> str:
    """Return a nine-digit EIN string (``"01-2345678"`` -> ``"012345678"``).

    Missing values return ``""``; values with more than nine digits raise ``ValueError``.
    """
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        if float(value).is_integer():
            value = int(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return ""
    text = re.sub(r"\.0+$", "", text)
    digits = re.sub(r"\D", "", text)
    if not digits:
        return ""
    if len(digits) > 9:
        raise ValueError(f"invalid EIN {value!r}: more than nine digits")
    return digits.zfill(9)


def coerce_indicator(value: Any) -> float:
    """Map Form 990 checkbox encodings (``X``, ``true``, ``1`` ...) to ``1.0``/``0.0``/``NaN``."""
    if value is None:
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return np.nan
        return 1.0 if number == 1 else 0.0 if number == 0 else np.nan
    text = str(value).strip().lower()
    if text in _TRUE_STRINGS:
        return 1.0
    if text in _FALSE_STRINGS:
        return 0.0
    return np.nan


def normalize_form_type(value: Any) -> str:
    text = clean_text(value).upper().replace("-", "").replace(" ", "")
    if not text:
        return ""
    text = text.removeprefix("FORM")
    return _FORM_TYPES.get(text, text)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        if float(value).is_integer():
            return str(int(value))
    if value is pd.NA or value is pd.NaT:
        return ""
    return str(value).strip()


def validate_filings(
    frame: pd.DataFrame,
    *,
    require_label: bool = False,
    label_column: str = "label",
) -> pd.DataFrame:
    """Validate and normalize a filings table.

    * required columns: ``filing_id``, ``ein``, ``tax_year``;
    * optional canonical columns are added when absent;
    * ``filing_id`` must be unique;
    * when ``require_label`` is true the label must be binary and contain both classes.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("filings must be a pandas DataFrame")
    missing = [column for column in IDENTIFIER_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"filings table is missing required columns: {missing}")

    out = frame.copy()
    out["filing_id"] = out["filing_id"].map(clean_text)
    if (out["filing_id"] == "").any():
        raise ValueError("filing_id must be present for every row")
    duplicated = out["filing_id"].duplicated(keep=False)
    if duplicated.any():
        examples = sorted(out.loc[duplicated, "filing_id"].unique())[:5]
        raise ValueError(f"filing_id must be unique; duplicates include {examples}")

    out["ein"] = out["ein"].map(normalize_ein)
    if (out["ein"] == "").any():
        raise ValueError("ein must be present for every row")

    years = pd.to_numeric(out["tax_year"], errors="coerce")
    if years.isna().any():
        raise ValueError("tax_year must be numeric for every row")
    if not years.between(1990, 2100).all():
        raise ValueError("tax_year must be between 1990 and 2100")
    out["tax_year"] = years.astype(int)

    for column in TEXT_COLUMNS:
        out[column] = out[column].map(clean_text) if column in out.columns else ""
    out["filing_type"] = out["filing_type"].map(normalize_form_type)
    out["state"] = out["state"].str.upper()
    out["country"] = out["country"].str.upper()
    out["ntee_code"] = out["ntee_code"].str.upper()

    for column in NUMERIC_COLUMNS:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype(float)
        else:
            out[column] = np.nan
    for column in INDICATOR_COLUMNS:
        if column in out.columns:
            out[column] = out[column].map(coerce_indicator).astype(float)
        else:
            out[column] = np.nan

    extras = [column for column in out.columns if column not in FILING_COLUMNS]
    if label_column in out.columns:
        labels = pd.to_numeric(out[label_column], errors="coerce")
        out[label_column] = labels
    if require_label:
        if label_column not in out.columns:
            raise ValueError(f"training requires a {label_column!r} column")
        labels = out[label_column]
        if labels.isna().any():
            raise ValueError("training labels must be present for every row")
        if not labels.isin([0, 1]).all():
            raise ValueError("training labels must be binary (0/1)")
        if labels.nunique() < 2:
            raise ValueError("training requires both label classes (0 and 1)")
        out[label_column] = labels.astype(int)

    ordered = [*FILING_COLUMNS, *[c for c in extras if c == label_column], *[c for c in extras if c != label_column]]
    return out[ordered].reset_index(drop=True)


def _relation_id(row: pd.Series) -> str:
    material = "|".join(
        clean_text(row.get(column, ""))
        for column in (
            "source_filing_id",
            "source_ein",
            "target_id",
            "target_ein",
            "relation_type",
            "tax_year",
            "title",
        )
    )
    return "rel:" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def empty_relations() -> pd.DataFrame:
    frame = pd.DataFrame({column: pd.Series(dtype=object) for column in RELATION_COLUMNS})
    frame["tax_year"] = pd.Series(dtype="Int64")
    frame["amount"] = pd.Series(dtype=float)
    return frame


def validate_relations(frame: pd.DataFrame | None) -> pd.DataFrame:
    """Validate and normalize an edge table. ``None`` or an empty table is allowed."""
    if frame is None:
        return empty_relations()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("relations must be a pandas DataFrame or None")
    if frame.empty:
        return empty_relations()
    missing = [column for column in ("source_ein", "relation_type") if column not in frame.columns]
    if missing:
        raise ValueError(f"relations table is missing required columns: {missing}")

    out = frame.copy()
    for column in RELATION_COLUMNS:
        if column not in out.columns:
            out[column] = np.nan if column in {"amount", "tax_year"} else ""
    for column in (
        "relation_id",
        "source_filing_id",
        "target_id",
        "target_name_hash",
        "target_kind",
        "title",
        "metadata_json",
    ):
        out[column] = out[column].map(clean_text)
    out["source_ein"] = out["source_ein"].map(normalize_ein)
    if (out["source_ein"] == "").any():
        raise ValueError("source_ein must be present for every relation")
    out["target_ein"] = out["target_ein"].map(normalize_ein)
    out["relation_type"] = out["relation_type"].map(clean_text).str.lower()
    if (out["relation_type"] == "").any():
        raise ValueError("relation_type must be present for every relation")
    out["tax_year"] = pd.to_numeric(out["tax_year"], errors="coerce").astype("Int64")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce").fillna(0.0).astype(float)
    out["metadata_json"] = out["metadata_json"].where(out["metadata_json"] != "", "{}")
    for value in out["metadata_json"].unique()[:1000]:
        try:
            json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"metadata_json must contain JSON objects: {error}") from error
    missing_ids = out["relation_id"] == ""
    if missing_ids.any():
        out.loc[missing_ids, "relation_id"] = out.loc[missing_ids].apply(_relation_id, axis=1)
    extras = [column for column in out.columns if column not in RELATION_COLUMNS]
    return out[[*RELATION_COLUMNS, *extras]].reset_index(drop=True)


def validate_officers(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or (isinstance(frame, pd.DataFrame) and frame.empty):
        return pd.DataFrame({column: pd.Series(dtype=object) for column in OFFICER_COLUMNS})
    out = frame.copy()
    for column in OFFICER_COLUMNS:
        if column not in out.columns:
            out[column] = np.nan
    out["ein"] = out["ein"].map(normalize_ein)
    return out[OFFICER_COLUMNS + [c for c in out.columns if c not in OFFICER_COLUMNS]].reset_index(drop=True)
