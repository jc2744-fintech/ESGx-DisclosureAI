"""Data-quality audits: duplicates, accounting reconciliation, missingness, history gaps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import (
    COUNT_COLUMNS,
    GOVERNANCE_INDICATORS,
    MONEY_COLUMNS,
    validate_filings,
    validate_relations,
)
from .utils import write_json

#: Fields that cannot be negative on a valid Form 990 (revenue can, via investment losses).
NON_NEGATIVE_FIELDS = [
    "total_expenses",
    "program_service_expenses",
    "fundraising_expenses",
    "management_expenses",
    "total_assets",
    "total_liabilities",
    "officer_compensation",
    "other_salaries",
    "grants_paid",
    *COUNT_COLUMNS,
]


@dataclass
class QualityAudit:
    summary: dict[str, Any]
    issues: pd.DataFrame

    def write(self, output_dir: str | Path) -> dict[str, str]:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        summary_path = write_json(directory / "quality_summary.json", self.summary)
        issues_path = directory / "quality_issues.csv"
        self.issues.to_csv(issues_path, index=False)
        return {"summary": str(summary_path), "issues": str(issues_path)}


def _tolerance(reference: pd.Series, relative: float = 0.005, absolute: float = 1_000.0) -> pd.Series:
    return np.maximum(absolute, relative * reference.abs())


def audit_filings(filings: pd.DataFrame, relations: pd.DataFrame | None = None) -> QualityAudit:
    """Run deterministic quality checks. Issues are *data* problems, not risk signals."""
    frame = validate_filings(filings)
    issues: list[dict[str, Any]] = []

    def add(mask: pd.Series, issue_type: str, severity: str, detail: str) -> None:
        for _, row in frame.loc[mask, ["filing_id", "ein", "tax_year"]].iterrows():
            issues.append(
                {
                    "filing_id": row["filing_id"],
                    "ein": row["ein"],
                    "tax_year": int(row["tax_year"]),
                    "issue_type": issue_type,
                    "severity": severity,
                    "detail": detail,
                }
            )

    duplicate_years = frame.duplicated(["ein", "tax_year"], keep=False)
    add(
        duplicate_years,
        "duplicate_organization_year",
        "warning",
        "more than one return for the same EIN and tax year (amendment or duplicate)",
    )

    balance_gap = (frame["total_assets"] - frame["total_liabilities"] - frame["net_assets"]).abs()
    balance_known = frame[["total_assets", "total_liabilities", "net_assets"]].notna().all(axis=1)
    add(
        balance_known & (balance_gap > _tolerance(frame["total_assets"])),
        "balance_sheet_mismatch",
        "error",
        "total assets minus total liabilities does not equal net assets",
    )

    components = frame[["program_service_expenses", "management_expenses", "fundraising_expenses"]]
    component_known = components.notna().all(axis=1) & frame["total_expenses"].notna()
    expense_gap = (components.sum(axis=1) - frame["total_expenses"]).abs()
    add(
        component_known & (expense_gap > _tolerance(frame["total_expenses"])),
        "functional_expense_mismatch",
        "error",
        "program + management + fundraising expenses do not equal total expenses",
    )

    for column in NON_NEGATIVE_FIELDS:
        add(frame[column] < 0, "negative_value", "error", f"{column} is negative")

    add(
        frame["independent_voting_members"] > frame["voting_members"],
        "board_count_inconsistent",
        "error",
        "independent voting members exceed voting members",
    )

    begin = pd.to_datetime(frame["tax_period_begin"], errors="coerce")
    end = pd.to_datetime(frame["tax_period_end"], errors="coerce")
    add(
        begin.notna() & end.notna() & (begin >= end),
        "tax_period_invalid",
        "error",
        "tax period begin is not before tax period end",
    )
    add(
        begin.notna() & end.notna() & ((end - begin).dt.days > 400),
        "tax_period_long",
        "warning",
        "tax period longer than 13 months",
    )

    add(
        frame["total_revenue"].isna() | frame["total_expenses"].isna(),
        "core_financials_missing",
        "warning",
        "total revenue or total expenses missing",
    )

    gap_rows = []
    for ein, years in frame.groupby("ein")["tax_year"]:
        observed = sorted(set(int(year) for year in years))
        missing_years = sorted(set(range(observed[0], observed[-1] + 1)) - set(observed))
        if missing_years:
            gap_rows.append({"ein": ein, "missing_years": missing_years})
            issues.append(
                {
                    "filing_id": "",
                    "ein": ein,
                    "tax_year": int(missing_years[0]),
                    "issue_type": "history_gap",
                    "severity": "warning",
                    "detail": f"no filing for tax years {missing_years}",
                }
            )

    edges = validate_relations(relations)
    orphan_edges = 0
    if not edges.empty:
        known = set(frame["filing_id"])
        has_source = edges["source_filing_id"] != ""
        orphan_edges = int((has_source & ~edges["source_filing_id"].isin(known)).sum())

    issue_frame = pd.DataFrame(issues, columns=["filing_id", "ein", "tax_year", "issue_type", "severity", "detail"])
    numeric_fields = [*MONEY_COLUMNS, *COUNT_COLUMNS, *GOVERNANCE_INDICATORS]
    summary = {
        "rows_received": len(frame),
        "organizations": int(frame["ein"].nunique()),
        "tax_years": sorted(int(year) for year in frame["tax_year"].unique()),
        "issue_count": len(issue_frame),
        "error_count": int((issue_frame["severity"] == "error").sum()),
        "warning_count": int((issue_frame["severity"] == "warning").sum()),
        "issues_by_type": {str(k): int(v) for k, v in issue_frame["issue_type"].value_counts().items()},
        "duplicate_organization_years": int(duplicate_years.sum()),
        "organizations_with_history_gaps": len(gap_rows),
        "numeric_field_coverage": {column: round(float(frame[column].notna().mean()), 4) for column in numeric_fields},
        "narrative_coverage": round(float((frame["narrative"] != "").mean()), 4),
        "relations_received": len(edges),
        "orphan_relations": orphan_edges,
    }
    return QualityAudit(summary=summary, issues=issue_frame)


def resolve_amendments(filings: pd.DataFrame) -> pd.DataFrame:
    """Keep one return per (EIN, tax year): prefer amended returns, then the latest timestamp."""
    frame = validate_filings(filings)
    ranked = frame.assign(
        _amended=frame["amended_return"].fillna(0),
        _timestamp=pd.to_datetime(frame["return_timestamp"], errors="coerce", utc=True),
    ).sort_values(["ein", "tax_year", "_amended", "_timestamp", "filing_id"], na_position="first")
    resolved = ranked.drop_duplicates(["ein", "tax_year"], keep="last")
    return resolved.drop(columns=["_amended", "_timestamp"]).sort_values(["ein", "tax_year"]).reset_index(drop=True)
