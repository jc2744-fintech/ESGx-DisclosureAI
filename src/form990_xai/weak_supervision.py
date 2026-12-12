"""Auditable weak supervision: 11 labeling functions plus a transparent label model.

Each labeling function (LF) votes ``1`` (worth a human look), ``0`` (no concern on this
dimension) or abstains (``-1``). Votes, thresholds, descriptions and estimated LF
precision are kept, so every weak label can be traced back to concrete rules. Weak
labels are *hypotheses for annotation*, never ground truth.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import INTERPRETATION
from .features import TEXT_COLUMN, build_model_frame

POSITIVE, NEGATIVE, ABSTAIN = 1, 0, -1

NARRATIVE_CUES = [
    r"excess benefit",
    r"disqualified person",
    r"loan(?:s)? to (?:a |an )?(?:former |current )?(?:officer|director|trustee|key employee)",
    r"(?:owned|controlled) by (?:a |an )?(?:board member|officer|director|trustee)",
    r"for-profit entity controlled",
    r"attorney general (?:inquiry|investigation)",
    r"without (?:supporting )?documentation",
    r"personal expenses",
    r"(?:holds|has) an (?:ownership )?interest",
    r"section 4958",
    r"diver(?:sion|ted)",
    r"without donor release",
    r"not (?:provided|reviewed)[^.]{0,40}(?:governing body|board)",
]
_CUE_PATTERN = re.compile("|".join(f"(?:{cue})" for cue in NARRATIVE_CUES), re.IGNORECASE)


@dataclass(frozen=True)
class LabelingFunction:
    name: str
    description: str
    feature: str
    threshold: str
    confidence: float
    apply: Callable[[pd.DataFrame], np.ndarray] = field(repr=False, compare=False)


def _vote(positive: Any, negative: Any | None = None, eligible: Any | None = None) -> np.ndarray:
    positive = np.asarray(positive, dtype=bool)
    votes = np.full(positive.shape, ABSTAIN, dtype=int)
    if negative is not None:
        votes[np.asarray(negative, dtype=bool)] = NEGATIVE
    votes[positive] = POSITIVE
    if eligible is not None:
        votes[~np.asarray(eligible, dtype=bool)] = ABSTAIN
    return votes


def _functional_known(frame: pd.DataFrame) -> np.ndarray:
    return frame["functional_expenses_missing"].to_numpy() == 0


LABELING_FUNCTIONS: list[LabelingFunction] = [
    LabelingFunction(
        "low_program_spending",
        "Program services consume under half of total expenses.",
        "program_expense_ratio",
        "< 0.50 votes review; >= 0.75 votes no-concern",
        0.5,
        lambda f: _vote(f["program_expense_ratio"] < 0.50, f["program_expense_ratio"] >= 0.75, _functional_known(f)),
    ),
    LabelingFunction(
        "management_overhead",
        "Management and general expenses exceed 35% of total expenses.",
        "management_expense_ratio",
        "> 0.35 votes review; < 0.20 votes no-concern",
        0.4,
        lambda f: _vote(
            f["management_expense_ratio"] > 0.35, f["management_expense_ratio"] < 0.20, _functional_known(f)
        ),
    ),
    LabelingFunction(
        "fundraising_inefficiency",
        "More than $0.35 of fundraising expense per $1 of contributions.",
        "fundraising_efficiency",
        "> 0.35 votes review; < 0.15 votes no-concern",
        0.25,
        lambda f: _vote(
            f["fundraising_efficiency"] > 0.35,
            f["fundraising_efficiency"] < 0.15,
            _functional_known(f) & (f["contribution_dependence"].to_numpy() > 0.05),
        ),
    ),
    LabelingFunction(
        "governance_gaps",
        "Three or more governance safeguards reported as absent.",
        "governance_gap_score",
        ">= 3 votes review; 0 with complete fields votes no-concern",
        0.4,
        lambda f: _vote(
            f["governance_gap_score"] >= 3, (f["governance_gap_score"] == 0) & (f["governance_missing_share"] == 0)
        ),
    ),
    LabelingFunction(
        "material_diversion_disclosed",
        "The filing discloses a material diversion or misuse of assets (Part VI, line 5).",
        "material_diversion",
        "== 1 votes review",
        0.9,
        lambda f: _vote(f["material_diversion"] == 1),
    ),
    LabelingFunction(
        "insider_compensation",
        "Officer and director compensation exceeds 10% of total expenses.",
        "officer_compensation_ratio",
        "> 0.10 votes review",
        0.5,
        lambda f: _vote(f["officer_compensation_ratio"] > 0.10),
    ),
    LabelingFunction(
        "related_party_concentration",
        "Interested-person transactions exceed 5% of total expenses.",
        "related_party_ratio | interested_person_amount_ratio",
        "> 0.05 votes review",
        0.5,
        lambda f: _vote(np.maximum(f["related_party_ratio"], f["interested_person_amount_ratio"]) > 0.05),
    ),
    LabelingFunction(
        "sustained_deficits",
        "Three or more consecutive operating deficits.",
        "deficit_run",
        ">= 3 votes review; 0 with >= 2 prior filings votes no-concern",
        0.3,
        lambda f: _vote(f["deficit_run"] >= 3, (f["deficit_run"] == 0) & (f["history_depth"] >= 2)),
    ),
    LabelingFunction(
        "revenue_shock",
        "Revenue moved by more than 2.5x versus the previous filing.",
        "revenue_change",
        "|log change| > ln(2.5) votes review; < 0.2 votes no-concern",
        0.3,
        lambda f: _vote(
            f["revenue_change"].abs() > np.log(2.5), f["revenue_change"].abs() < 0.2, f["history_depth"].to_numpy() >= 1
        ),
    ),
    LabelingFunction(
        "board_interlock_hub",
        "An officer sits on four or more boards in the supplied relations data.",
        "officer_max_board_seats",
        ">= 4 votes review",
        0.2,
        lambda f: _vote(f["officer_max_board_seats"] >= 4),
    ),
    LabelingFunction(
        "narrative_red_flag",
        "Narrative mentions insider transactions, diversion, inquiries or undocumented expenses.",
        TEXT_COLUMN,
        "regex cue match votes review",
        0.7,
        lambda f: _vote(f[TEXT_COLUMN].fillna("").str.contains(_CUE_PATTERN).to_numpy()),
    ),
]


#: Explanation family of each labeling function (matches ``features.FEATURE_FAMILIES``).
LF_FAMILIES = {
    "low_program_spending": "spending_efficiency",
    "management_overhead": "spending_efficiency",
    "fundraising_inefficiency": "spending_efficiency",
    "governance_gaps": "governance",
    "material_diversion_disclosed": "governance",
    "insider_compensation": "insider_benefit",
    "related_party_concentration": "insider_benefit",
    "sustained_deficits": "financial_distress",
    "revenue_shock": "revenue_pattern",
    "board_interlock_hub": "network",
    "narrative_red_flag": "text",
}


@dataclass
class WeakSupervisionResult:
    labels: pd.DataFrame
    votes: pd.DataFrame
    report: dict[str, Any]


def apply_labeling_functions(model_frame: pd.DataFrame) -> pd.DataFrame:
    votes = {lf.name: lf.apply(model_frame).astype(int) for lf in LABELING_FUNCTIONS}
    return pd.DataFrame(votes, index=model_frame.index)


def noisy_or(matrix: np.ndarray, confidence: np.ndarray, base_rate: float = 0.05) -> np.ndarray:
    """P(review) = 1 - (1 - base) * prod_j (1 - c_j) over LFs voting *review*.

    ``c_j`` is the declared prior precision of each LF. "No-concern" votes are recorded and
    reported (they mark conflicts), but they do not lower the probability: a record can be
    unremarkable on one dimension and still warrant review on another.
    """
    fired = matrix == POSITIVE
    return 1.0 - (1.0 - base_rate) * np.prod(np.where(fired, 1.0 - confidence, 1.0), axis=1)


def dawid_skene(
    matrix: np.ndarray,
    confidence: np.ndarray,
    *,
    prior_strength: float = 20.0,
    iterations: int = 200,
    tolerance: float = 1e-7,
) -> tuple[np.ndarray, dict[str, Any]]:
    """One-sided, prior-anchored (MAP) Dawid-Skene EM.

    Each LF's true- and false-positive rates are re-estimated from the data, with
    ``prior_strength`` pseudo-votes anchored at the declared confidence. Conditional
    independence between LFs is assumed; when several LFs detect the *same* mechanism the
    estimates become optimistic for that cluster, which is why ``noisy_or`` is the default.
    """
    fired = (matrix == POSITIVE).astype(float)
    n, m = fired.shape
    posterior = noisy_or(matrix, confidence)
    coverage = np.maximum(fired.mean(axis=0), 1e-3)
    iterations_run, converged, prior = 0, False, float(posterior.mean()) if n else 0.0
    for step in range(1, iterations + 1):
        iterations_run = step
        prior = float(np.clip(posterior.mean(), 0.01, 0.5))
        tp = ((posterior[:, None] * fired).sum(0) + prior_strength * confidence) / (
            posterior.sum() + prior_strength * confidence / coverage
        )
        fp = (((1 - posterior)[:, None] * fired).sum(0) + prior_strength * (1 - confidence)) / (
            (1 - posterior).sum() + prior_strength * (1 - confidence) / coverage
        )
        tp = np.clip(tp, 1e-4, 1 - 1e-4)
        fp = np.clip(np.minimum(fp, tp), 1e-5, 1 - 1e-4)
        log_pos = np.log(prior) + (fired * np.log(tp) + (1 - fired) * np.log(1 - tp)).sum(1)
        log_neg = np.log(1 - prior) + (fired * np.log(fp) + (1 - fired) * np.log(1 - fp)).sum(1)
        updated = 1.0 / (1.0 + np.exp(np.clip(log_neg - log_pos, -50, 50)))
        delta = float(np.abs(updated - posterior).max()) if n else 0.0
        posterior = updated
        if delta < tolerance:
            converged = True
            break
    precision = [float(posterior[fired[:, j] == 1].mean()) if fired[:, j].any() else None for j in range(m)]
    return posterior, {
        "method": "dawid_skene",
        "iterations": iterations_run,
        "converged": converged,
        "class_prior": prior,
        "estimated_precision": precision,
    }


def apply_review_signals(
    filings: pd.DataFrame,
    relations: pd.DataFrame | None = None,
    *,
    label_model: str = "noisy_or",
    model_frame: pd.DataFrame | None = None,
) -> WeakSupervisionResult:
    """Apply all labeling functions and aggregate their votes into weak review probabilities."""
    frame = model_frame if model_frame is not None else build_model_frame(filings, relations)
    votes = apply_labeling_functions(frame)
    matrix = votes.to_numpy()
    confidence = np.array([lf.confidence for lf in LABELING_FUNCTIONS])
    if label_model == "noisy_or":
        probability = noisy_or(matrix, confidence)
        fired = matrix == POSITIVE
        model_info = {
            "method": "noisy_or",
            "base_rate": 0.05,
            "estimated_precision": [lf.confidence for lf in LABELING_FUNCTIONS],
            "note": "estimated_precision equals the declared confidence for noisy_or",
            "rows_with_any_review_vote": int(fired.any(axis=1).sum()),
        }
    elif label_model == "dawid_skene":
        probability, model_info = dawid_skene(matrix, confidence)
    else:
        raise ValueError("label_model must be 'noisy_or' or 'dawid_skene'")

    positive = (matrix == POSITIVE).sum(axis=1)
    negative = (matrix == NEGATIVE).sum(axis=1)
    abstain = (matrix == ABSTAIN).sum(axis=1)
    weak_label = np.where(positive + negative == 0, ABSTAIN, (probability >= 0.5).astype(int))
    explanations = []
    precision = model_info["estimated_precision"]
    feature_values = [
        frame[lf.feature].to_numpy(dtype=float) if lf.feature in frame.columns and lf.feature != TEXT_COLUMN else None
        for lf in LABELING_FUNCTIONS
    ]
    for row_index in range(len(frame)):
        items = []
        for j, lf in enumerate(LABELING_FUNCTIONS):
            vote = int(matrix[row_index, j])
            if vote == ABSTAIN:
                continue
            values = feature_values[j]
            items.append(
                {
                    "signal": lf.name,
                    "family": LF_FAMILIES[lf.name],
                    "vote": "review" if vote == POSITIVE else "no_concern",
                    "value": None if values is None else round(float(values[row_index]), 6),
                    "threshold": lf.threshold,
                    "description": lf.description,
                    "confidence": lf.confidence,
                    "estimated_precision": precision[j],
                }
            )
        items.sort(key=lambda item: (item["vote"] != "review", -item["confidence"]))
        explanations.append(json.dumps(items, default=float))

    names = np.array([lf.name for lf in LABELING_FUNCTIONS])
    labels = pd.DataFrame(
        {
            "filing_id": frame["filing_id"].to_numpy(),
            "ein": frame["ein"].to_numpy(),
            "tax_year": frame["tax_year"].to_numpy(),
            "weak_probability": probability,
            "weak_label": weak_label,
            "positive_votes": positive,
            "negative_votes": negative,
            "abstentions": abstain,
            "conflict": (positive > 0) & (negative > 0),
            "active_signals": [",".join(names[matrix[i] == POSITIVE]) for i in range(len(frame))],
            "signal_explanations_json": explanations,
        }
    )
    votes_out = votes.copy()
    votes_out.insert(0, "filing_id", frame["filing_id"].to_numpy())

    lf_report = []
    for j, lf in enumerate(LABELING_FUNCTIONS):
        column = matrix[:, j]
        voted = column != ABSTAIN
        others = np.delete(matrix, j, axis=1)
        disagree = voted & (
            ((column == POSITIVE) & (others == NEGATIVE).any(axis=1))
            | ((column == NEGATIVE) & (others == POSITIVE).any(axis=1))
        )
        entry: dict[str, Any] = {
            "name": lf.name,
            "description": lf.description,
            "feature": lf.feature,
            "threshold": lf.threshold,
            "confidence": lf.confidence,
            "coverage": float(voted.mean()) if len(column) else 0.0,
            "positive_votes": int((column == POSITIVE).sum()),
            "negative_votes": int((column == NEGATIVE).sum()),
            "overlaps": int((voted & ((others != ABSTAIN).any(axis=1))).sum()),
            "conflicts": int(disagree.sum()),
            "estimated_precision": precision[j],
        }
        if "label" in frame.columns and frame["label"].notna().any():
            gold = frame["label"].to_numpy()
            mask = voted & ~pd.isna(gold)
            entry["empirical_accuracy"] = float((column[mask] == gold[mask]).mean()) if mask.any() else None
            positive_mask = (column == POSITIVE) & ~pd.isna(gold)
            entry["empirical_precision"] = float(gold[positive_mask].mean()) if positive_mask.any() else None
        lf_report.append(entry)

    report = {
        "labeling_functions": len(LABELING_FUNCTIONS),
        "rows": len(frame),
        "coverage": float((abstain < len(LABELING_FUNCTIONS)).mean()) if len(frame) else 0.0,
        "weak_positive_rate": float((weak_label == POSITIVE).mean()) if len(frame) else 0.0,
        "conflict_rate": float(labels["conflict"].mean()) if len(frame) else 0.0,
        "label_model": {k: v for k, v in model_info.items() if k != "estimated_precision"},
        "functions": lf_report,
        "interpretation": "weak labels are hypotheses for annotation; " + INTERPRETATION,
    }
    return WeakSupervisionResult(labels=labels, votes=votes_out, report=report)
