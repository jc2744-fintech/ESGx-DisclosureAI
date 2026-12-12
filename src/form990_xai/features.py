"""Feature engineering: structured ratios, leakage-safe temporal features, and graph features.

Design rules
------------
* Every feature is a named, documented, finite number (no NaN reaches a model).
* Missing source facts are replaced by a documented *neutral value* and surfaced through
  explicit missingness indicators, so "unknown" never masquerades as "risky".
* Temporal features only look backwards (current and earlier tax years of the same EIN).
* Graph features are computed only from the relations table supplied. Disclosed edges
  (officers, Schedule R, Schedule L) and analytical ``derived_*`` edges are kept apart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import GOVERNANCE_INDICATORS, is_derived_relation, validate_filings, validate_relations
from .utils import safe_divide, signed_log1p

STRUCTURED_FEATURES = [
    "log_total_revenue",
    "log_total_assets",
    "log_employees",
    "program_expense_ratio",
    "management_expense_ratio",
    "fundraising_expense_ratio",
    "fundraising_efficiency",
    "officer_compensation_ratio",
    "salary_ratio",
    "related_party_ratio",
    "surplus_margin",
    "leverage_ratio",
    "contribution_dependence",
    "program_revenue_share",
    "investment_income_share",
    "grants_paid_ratio",
    "reconciliation_gap",
    "no_conflict_policy",
    "no_whistleblower_policy",
    "no_document_retention_policy",
    "material_diversion",
    "not_audited",
    "no_audit_committee",
    "family_business_relationships",
    "independent_board_share",
    "governance_gap_score",
    "governance_missing_share",
    "functional_expenses_missing",
    "amended_return",
]

TEMPORAL_FEATURES = [
    "history_depth",
    "years_since_previous",
    "revenue_change",
    "expense_change",
    "asset_change",
    "liability_change",
    "program_ratio_change",
    "surplus_margin_change",
    "leverage_change",
    "officer_comp_ratio_change",
    "deficit_run",
    "revenue_volatility",
    "revenue_zscore_vs_history",
]

GRAPH_FEATURES = [
    "officer_count",
    "related_org_count",
    "interested_person_txn_count",
    "interested_person_amount_ratio",
    "shared_officer_orgs",
    "officer_max_board_seats",
    "disclosed_neighbor_count",
    "neighbor_governance_gap_mean",
    "analytical_peer_count",
    "peer_program_ratio_gap",
    "peer_surplus_margin_gap",
]

STRUCTURED_TEMPORAL_FEATURES = STRUCTURED_FEATURES + TEMPORAL_FEATURES
ALL_NUMERIC_FEATURES = STRUCTURED_TEMPORAL_FEATURES + GRAPH_FEATURES
TEXT_COLUMN = "model_text"
NARRATIVE_COLUMN = "narrative_text"

#: Composite features kept for rules/anomaly/reporting but excluded from linear branches
#: (they are exact sums of other inputs and would only induce coefficient sign flips).
LINEAR_MODEL_EXCLUDED = {"governance_gap_score"}
ID_COLUMNS = ["filing_id", "ein", "tax_year", "organization_name", "ntee_major", "state", "source_url"]

#: Neutral fill values for ratios whose inputs are missing (documented in docs/methodology.md).
NEUTRAL_VALUES = {
    "program_expense_ratio": 0.75,
    "management_expense_ratio": 0.15,
    "fundraising_expense_ratio": 0.05,
    "fundraising_efficiency": 0.10,
    "officer_compensation_ratio": 0.03,
    "salary_ratio": 0.35,
    "related_party_ratio": 0.0,
    "surplus_margin": 0.0,
    "leverage_ratio": 0.35,
    "contribution_dependence": 0.5,
    "program_revenue_share": 0.3,
    "investment_income_share": 0.02,
    "grants_paid_ratio": 0.0,
    "reconciliation_gap": 0.0,
    "independent_board_share": 1.0,
}

#: Explanation families used to group reasons (and to score explanation hit-rate in TaxGuard-Bench).
FEATURE_FAMILIES = {
    "log_total_revenue": "size",
    "log_total_assets": "size",
    "log_employees": "size",
    "program_expense_ratio": "spending_efficiency",
    "management_expense_ratio": "spending_efficiency",
    "fundraising_expense_ratio": "spending_efficiency",
    "fundraising_efficiency": "spending_efficiency",
    "grants_paid_ratio": "spending_efficiency",
    "program_ratio_change": "spending_efficiency",
    "officer_compensation_ratio": "insider_benefit",
    "salary_ratio": "insider_benefit",
    "related_party_ratio": "insider_benefit",
    "officer_comp_ratio_change": "insider_benefit",
    "interested_person_txn_count": "insider_benefit",
    "interested_person_amount_ratio": "insider_benefit",
    "surplus_margin": "financial_distress",
    "leverage_ratio": "financial_distress",
    "deficit_run": "financial_distress",
    "surplus_margin_change": "financial_distress",
    "leverage_change": "financial_distress",
    "liability_change": "financial_distress",
    "contribution_dependence": "revenue_pattern",
    "program_revenue_share": "revenue_pattern",
    "investment_income_share": "revenue_pattern",
    "revenue_change": "revenue_pattern",
    "expense_change": "revenue_pattern",
    "asset_change": "revenue_pattern",
    "revenue_volatility": "revenue_pattern",
    "revenue_zscore_vs_history": "revenue_pattern",
    "no_conflict_policy": "governance",
    "no_whistleblower_policy": "governance",
    "no_document_retention_policy": "governance",
    "material_diversion": "governance",
    "not_audited": "governance",
    "no_audit_committee": "governance",
    "family_business_relationships": "governance",
    "independent_board_share": "governance",
    "governance_gap_score": "governance",
    "reconciliation_gap": "data_quality",
    "governance_missing_share": "data_quality",
    "functional_expenses_missing": "data_quality",
    "amended_return": "data_quality",
    "history_depth": "data_quality",
    "years_since_previous": "data_quality",
    "officer_count": "network",
    "related_org_count": "network",
    "shared_officer_orgs": "network",
    "officer_max_board_seats": "network",
    "disclosed_neighbor_count": "network",
    "neighbor_governance_gap_mean": "network",
    "analytical_peer_count": "peer_context",
    "peer_program_ratio_gap": "peer_context",
    "peer_surplus_margin_gap": "peer_context",
}

FEATURE_DESCRIPTIONS = {
    "log_total_revenue": "signed log of total revenue",
    "log_total_assets": "signed log of end-of-year total assets",
    "log_employees": "log of reported employee count",
    "program_expense_ratio": "share of total expenses spent on program services",
    "management_expense_ratio": "share of total expenses spent on management and general",
    "fundraising_expense_ratio": "share of total expenses spent on fundraising",
    "fundraising_efficiency": "fundraising expense per dollar of contributions",
    "officer_compensation_ratio": "officer/director compensation as a share of total expenses",
    "salary_ratio": "all salaries as a share of total expenses",
    "related_party_ratio": "reported interested-person transactions as a share of expenses",
    "surplus_margin": "(revenue - expenses) / revenue",
    "leverage_ratio": "total liabilities / total assets",
    "contribution_dependence": "contributions and grants as a share of revenue",
    "program_revenue_share": "program-service revenue as a share of revenue",
    "investment_income_share": "investment income as a share of revenue",
    "grants_paid_ratio": "grants paid as a share of expenses",
    "reconciliation_gap": "|assets - liabilities - net assets| relative to assets",
    "no_conflict_policy": "no written conflict-of-interest policy reported",
    "no_whistleblower_policy": "no whistleblower policy reported",
    "no_document_retention_policy": "no document retention policy reported",
    "material_diversion": "material diversion or misuse of assets disclosed",
    "not_audited": "financial statements not audited",
    "no_audit_committee": "no audit committee oversight reported",
    "family_business_relationships": "family or business relationships among officers/directors",
    "independent_board_share": "independent voting members / voting members",
    "governance_gap_score": "count of governance safeguards reported as absent",
    "governance_missing_share": "share of governance fields not reported",
    "functional_expenses_missing": "functional expense breakdown not available",
    "amended_return": "return is an amendment",
    "history_depth": "number of earlier filings available for this EIN",
    "years_since_previous": "years since the previous available filing",
    "revenue_change": "log change in revenue versus previous filing",
    "expense_change": "log change in expenses versus previous filing",
    "asset_change": "log change in assets versus previous filing",
    "liability_change": "log change in liabilities versus previous filing",
    "program_ratio_change": "change in program expense ratio versus previous filing",
    "surplus_margin_change": "change in surplus margin versus previous filing",
    "leverage_change": "change in leverage ratio versus previous filing",
    "officer_comp_ratio_change": "change in officer compensation ratio versus previous filing",
    "deficit_run": "consecutive filings with an operating deficit (including this one)",
    "revenue_volatility": "std. dev. of recent log revenue changes",
    "revenue_zscore_vs_history": "revenue relative to the organization's own history",
    "officer_count": "officers/directors listed (Part VII)",
    "related_org_count": "related organizations disclosed (Schedule R)",
    "interested_person_txn_count": "interested-person transactions disclosed (Schedule L)",
    "interested_person_amount_ratio": "Schedule L amounts as a share of expenses",
    "shared_officer_orgs": "other organizations sharing at least one officer this year",
    "officer_max_board_seats": "largest number of boards held by one of this filing's officers",
    "disclosed_neighbor_count": "organizations linked by disclosed relationships",
    "neighbor_governance_gap_mean": "mean governance-gap score of disclosed neighbors",
    "analytical_peer_count": "analytical peers (derived similarity edges)",
    "peer_program_ratio_gap": "program ratio minus analytical-peer mean",
    "peer_surplus_margin_gap": "surplus margin minus analytical-peer mean",
}


def _clip(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip(values, low, high)


def _ratio(frame: pd.DataFrame, numerator: str, denominator: str, low: float = 0.0, high: float = 5.0) -> np.ndarray:
    return _clip(safe_divide(frame[numerator], frame[denominator]), low, high)


def _structured(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    revenue = frame["total_revenue"]
    expenses = frame["total_expenses"]
    out["log_total_revenue"] = np.nan_to_num(signed_log1p(revenue))
    out["log_total_assets"] = np.nan_to_num(signed_log1p(frame["total_assets"]))
    out["log_employees"] = np.nan_to_num(np.log1p(frame["employees_count"].clip(lower=0)))

    out["program_expense_ratio"] = _ratio(frame, "program_service_expenses", "total_expenses", 0, 1.5)
    out["management_expense_ratio"] = _ratio(frame, "management_expenses", "total_expenses", 0, 1.5)
    out["fundraising_expense_ratio"] = _ratio(frame, "fundraising_expenses", "total_expenses", 0, 1.5)
    out["fundraising_efficiency"] = _ratio(frame, "fundraising_expenses", "contributions", 0, 5)
    out["officer_compensation_ratio"] = _ratio(frame, "officer_compensation", "total_expenses", 0, 1.5)
    salaries = frame[["officer_compensation", "other_salaries"]].sum(axis=1, min_count=1)
    out["salary_ratio"] = _clip(safe_divide(salaries, expenses), 0, 1.5)
    out["related_party_ratio"] = _ratio(frame, "related_party_transactions", "total_expenses", 0, 5)
    margin = safe_divide(revenue - expenses, revenue.abs())
    out["surplus_margin"] = _clip(margin, -5, 1)
    out["leverage_ratio"] = _ratio(frame, "total_liabilities", "total_assets", 0, 5)
    out["contribution_dependence"] = _ratio(frame, "contributions", "total_revenue", 0, 1.5)
    out["program_revenue_share"] = _ratio(frame, "program_service_revenue", "total_revenue", 0, 1.5)
    out["investment_income_share"] = _ratio(frame, "investment_income", "total_revenue", -2, 2)
    out["grants_paid_ratio"] = _ratio(frame, "grants_paid", "total_expenses", 0, 1.5)
    balance_gap = (frame["total_assets"] - frame["total_liabilities"] - frame["net_assets"]).abs()
    out["reconciliation_gap"] = _clip(safe_divide(balance_gap, frame["total_assets"].abs().clip(lower=1)), 0, 5)

    for column, neutral in NEUTRAL_VALUES.items():
        if column in out.columns:
            out[column] = out[column].fillna(neutral)

    def absent(column: str) -> pd.Series:
        return (frame[column] == 0).astype(float)

    out["no_conflict_policy"] = absent("conflict_policy")
    out["no_whistleblower_policy"] = absent("whistleblower_policy")
    out["no_document_retention_policy"] = absent("document_retention_policy")
    out["material_diversion"] = (frame["material_diversion"] == 1).astype(float)
    out["not_audited"] = absent("financial_statements_audited")
    out["no_audit_committee"] = absent("audit_committee_oversight")
    out["family_business_relationships"] = (frame["family_or_business_relationships"] == 1).astype(float)
    independent = safe_divide(frame["independent_voting_members"], frame["voting_members"])
    out["independent_board_share"] = np.nan_to_num(
        _clip(independent, 0, 1), nan=NEUTRAL_VALUES["independent_board_share"]
    )
    gap_columns = [
        "no_conflict_policy",
        "no_whistleblower_policy",
        "no_document_retention_policy",
        "material_diversion",
        "not_audited",
        "no_audit_committee",
        "family_business_relationships",
    ]
    low_independence = (independent < 0.5).astype(float)
    out["governance_gap_score"] = out[gap_columns].sum(axis=1) + np.nan_to_num(low_independence)
    out["governance_missing_share"] = frame[GOVERNANCE_INDICATORS].isna().mean(axis=1)
    components = frame[["program_service_expenses", "management_expenses", "fundraising_expenses"]]
    out["functional_expenses_missing"] = components.isna().any(axis=1).astype(float)
    out["amended_return"] = (frame["amended_return"] == 1).astype(float)
    return out


def _temporal(frame: pd.DataFrame, structured: pd.DataFrame) -> pd.DataFrame:
    work = pd.DataFrame(
        {
            "ein": frame["ein"],
            "tax_year": frame["tax_year"],
            "filing_id": frame["filing_id"],
            "log_rev": structured["log_total_revenue"],
            "log_exp": np.nan_to_num(signed_log1p(frame["total_expenses"])),
            "log_assets": structured["log_total_assets"],
            "log_liab": np.nan_to_num(signed_log1p(frame["total_liabilities"])),
            "program_ratio": structured["program_expense_ratio"],
            "margin": structured["surplus_margin"],
            "leverage": structured["leverage_ratio"],
            "officer_ratio": structured["officer_compensation_ratio"],
        },
        index=frame.index,
    ).sort_values(["ein", "tax_year", "filing_id"])
    groups = work.groupby("ein", sort=False)
    out = pd.DataFrame(index=work.index)
    out["history_depth"] = groups.cumcount().astype(float)
    previous_year = groups["tax_year"].shift(1)
    out["years_since_previous"] = (work["tax_year"] - previous_year).fillna(0).astype(float)
    for source, target in [
        ("log_rev", "revenue_change"),
        ("log_exp", "expense_change"),
        ("log_assets", "asset_change"),
        ("log_liab", "liability_change"),
        ("program_ratio", "program_ratio_change"),
        ("margin", "surplus_margin_change"),
        ("leverage", "leverage_change"),
        ("officer_ratio", "officer_comp_ratio_change"),
    ]:
        out[target] = (work[source] - groups[source].shift(1)).fillna(0.0)

    deficit = (work["margin"] < 0).astype(int)
    breaks = (deficit == 0).astype(int).groupby(work["ein"]).cumsum()
    out["deficit_run"] = deficit.groupby([work["ein"], breaks]).cumsum().astype(float)

    revenue_change = out["revenue_change"].where(out["history_depth"] > 0)
    out["revenue_volatility"] = (
        revenue_change.groupby(work["ein"]).rolling(3, min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0)
    )
    shifted = groups["log_rev"].shift(1)
    count = shifted.notna().astype(float).groupby(work["ein"]).cumsum()
    total = shifted.fillna(0.0).groupby(work["ein"]).cumsum()
    total_sq = (shifted.fillna(0.0) ** 2).groupby(work["ein"]).cumsum()
    prior_mean = total / count.where(count > 0)
    variance = (total_sq - count * prior_mean**2) / (count - 1).where(count > 1)
    prior_std = np.sqrt(variance.clip(lower=0.0))
    zscore = (work["log_rev"] - prior_mean) / (prior_std.fillna(0.0) + 0.25)
    out["revenue_zscore_vs_history"] = zscore.where(out["history_depth"] >= 2, 0.0).clip(-10, 10).fillna(0.0)
    return out.reindex(frame.index)


def _attach_filing_ids(edges: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Resolve each edge to a source filing via ``source_filing_id`` or ``(source_ein, tax_year)``."""
    known = set(frame["filing_id"])
    by_org_year = dict(zip(zip(frame["ein"], frame["tax_year"]), frame["filing_id"]))
    resolved = edges["source_filing_id"].where(edges["source_filing_id"].isin(known), "")
    missing = resolved == ""
    if missing.any():
        fallback = [
            by_org_year.get((ein, int(year)) if pd.notna(year) else None, "")
            for ein, year in zip(edges.loc[missing, "source_ein"], edges.loc[missing, "tax_year"])
        ]
        resolved.loc[missing] = fallback
    out = edges.assign(filing_id=resolved)
    out = out.loc[out["filing_id"] != ""].copy()
    year_by_filing = dict(zip(frame["filing_id"], frame["tax_year"]))
    out["year"] = out["filing_id"].map(year_by_filing).astype(int)
    out["ein"] = out["filing_id"].map(dict(zip(frame["filing_id"], frame["ein"])))
    return out


def _graph(frame: pd.DataFrame, structured: pd.DataFrame, relations: pd.DataFrame | None) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=frame.index, columns=GRAPH_FEATURES)
    edges = validate_relations(relations)
    if edges.empty:
        return out
    edges = _attach_filing_ids(edges, frame)
    if edges.empty:
        return out
    position = pd.Series(frame.index, index=frame["filing_id"])
    derived = edges["relation_type"].map(is_derived_relation)
    disclosed = edges.loc[~derived]
    analytical = edges.loc[derived]

    def assign_counts(mask: pd.Series, column: str) -> None:
        counts = disclosed.loc[mask].groupby("filing_id").size()
        out.loc[position[counts.index].to_numpy(), column] = counts.to_numpy(dtype=float)

    officers = disclosed.loc[(disclosed["relation_type"] == "officer") & (disclosed["target_id"] != "")]
    assign_counts(disclosed["relation_type"] == "officer", "officer_count")
    assign_counts(disclosed["relation_type"].str.startswith("related_"), "related_org_count")
    interested = disclosed["relation_type"].str.startswith("interested_person")
    assign_counts(interested, "interested_person_txn_count")
    if interested.any():
        amounts = disclosed.loc[interested].groupby("filing_id")["amount"].sum()
        expenses = frame.set_index("filing_id").loc[amounts.index, "total_expenses"].to_numpy(dtype=float)
        ratio = np.nan_to_num(_clip(safe_divide(amounts.to_numpy(dtype=float), expenses), 0, 5))
        out.loc[position[amounts.index].to_numpy(), "interested_person_amount_ratio"] = ratio

    neighbor_pairs: list[pd.DataFrame] = []
    if not officers.empty:
        seats = officers.groupby(["year", "target_id"])["ein"].nunique().rename("seats")
        with_seats = officers.join(seats, on=["year", "target_id"])
        max_seats = with_seats.groupby("filing_id")["seats"].max()
        out.loc[position[max_seats.index].to_numpy(), "officer_max_board_seats"] = max_seats.to_numpy(dtype=float)
        pairs = officers[["filing_id", "ein", "year", "target_id"]].merge(
            officers[["ein", "year", "target_id"]].rename(columns={"ein": "neighbor_ein"}), on=["year", "target_id"]
        )
        pairs = pairs.loc[pairs["ein"] != pairs["neighbor_ein"], ["filing_id", "year", "neighbor_ein"]]
        shared = pairs.groupby("filing_id")["neighbor_ein"].nunique()
        out.loc[position[shared.index].to_numpy(), "shared_officer_orgs"] = shared.to_numpy(dtype=float)
        neighbor_pairs.append(pairs)

    org_links = disclosed.loc[
        (disclosed["target_ein"] != "") & (disclosed["target_ein"] != disclosed["ein"]),
        ["filing_id", "year", "target_ein"],
    ].rename(columns={"target_ein": "neighbor_ein"})
    if not org_links.empty:
        neighbor_pairs.append(org_links)

    lookup = pd.DataFrame(
        {
            "ein": frame["ein"].to_numpy(),
            "year": frame["tax_year"].to_numpy(),
            "governance_gap": structured["governance_gap_score"].to_numpy(),
            "program_ratio": structured["program_expense_ratio"].to_numpy(),
            "margin": structured["surplus_margin"].to_numpy(),
        }
    ).drop_duplicates(["ein", "year"])

    if neighbor_pairs:
        neighbors = pd.concat(neighbor_pairs, ignore_index=True).drop_duplicates()
        neighbor_counts = neighbors.groupby("filing_id")["neighbor_ein"].nunique()
        out.loc[position[neighbor_counts.index].to_numpy(), "disclosed_neighbor_count"] = neighbor_counts.to_numpy(
            dtype=float
        )
        joined = neighbors.merge(lookup, left_on=["neighbor_ein", "year"], right_on=["ein", "year"], how="inner")
        if not joined.empty:
            mean_gap = joined.groupby("filing_id")["governance_gap"].mean()
            out.loc[position[mean_gap.index].to_numpy(), "neighbor_governance_gap_mean"] = mean_gap.to_numpy(
                dtype=float
            )

    peers = analytical.loc[(analytical["target_ein"] != "") & (analytical["target_ein"] != analytical["ein"])]
    if not peers.empty:
        peers = peers[["filing_id", "year", "target_ein"]].drop_duplicates()
        counts = peers.groupby("filing_id").size()
        out.loc[position[counts.index].to_numpy(), "analytical_peer_count"] = counts.to_numpy(dtype=float)
        joined = peers.merge(lookup, left_on=["target_ein", "year"], right_on=["ein", "year"], how="inner")
        if not joined.empty:
            peer_means = joined.groupby("filing_id")[["program_ratio", "margin"]].mean()
            rows = position[peer_means.index].to_numpy()
            out.loc[rows, "peer_program_ratio_gap"] = (
                structured.loc[rows, "program_expense_ratio"].to_numpy() - peer_means["program_ratio"].to_numpy()
            )
            out.loc[rows, "peer_surplus_margin_gap"] = (
                structured.loc[rows, "surplus_margin"].to_numpy() - peer_means["margin"].to_numpy()
            )
    return out.fillna(0.0)


def build_text(frame: pd.DataFrame) -> pd.Series:
    """Narrative text used by the text branch (organization names are deliberately excluded)."""
    mission = frame["mission"].fillna("").astype(str)
    narrative = frame["narrative"].fillna("").astype(str)
    return (mission + ". " + narrative).str.strip(" .")


def build_model_frame(filings: pd.DataFrame, relations: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return identifiers, all numeric features, model text, and the label (when present)."""
    frame = validate_filings(filings)
    structured = _structured(frame)
    temporal = _temporal(frame, structured)
    graph = _graph(frame, structured, relations)
    ids = pd.DataFrame(
        {
            "filing_id": frame["filing_id"],
            "ein": frame["ein"],
            "tax_year": frame["tax_year"],
            "organization_name": frame["organization_name"],
            "ntee_major": frame["ntee_code"].str[:1].replace("", "?"),
            "state": frame["state"],
            "source_url": frame["source_url"],
        }
    )
    model_frame = pd.concat([ids, structured, temporal, graph], axis=1)
    model_frame[ALL_NUMERIC_FEATURES] = (
        model_frame[ALL_NUMERIC_FEATURES].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    model_frame[TEXT_COLUMN] = build_text(frame)
    model_frame[NARRATIVE_COLUMN] = frame["narrative"].fillna("").astype(str)
    if "label" in frame.columns:
        model_frame["label"] = frame["label"]
    return model_frame


def feature_matrix(model_frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model_frame[features].to_numpy(dtype=float)
