"""Synthetic Form 990 cohorts with *planted, typed* review mechanisms.

The generator exists for two reasons:

1. Tests and CI need labeled data that can be shared freely.
2. TaxGuard-Bench needs ground truth about *why* a record is positive, so explanation
   quality (does the top reason point at the planted mechanism?) can be measured.

Everything here is fictional. EINs start with ``00`` (a prefix the IRS never assigns),
source URLs use the ``synthetic://`` scheme, and organization names are random word
combinations. Accounting identities hold exactly (net assets = assets - liabilities;
functional expenses sum to total expenses), so the data-quality audit reports no issues.

Risk mechanisms are cross-modal on purpose: some are visible in financial ratios, some
only over time, some only in narrative text, and some only in the officer graph. Benign
"decoys" (capital campaigns, start-ups, bond-financed hospitals, microloan programs...)
mimic individual cues so that no single rule or modality solves the task.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .entities import hashed_entity_id
from .schema import FILING_COLUMNS, RELATION_COLUMNS

SYNTHETIC_SALT = "taxguard-synthetic-cohort-salt"
GENERATOR_VERSION = "taxguard-synth-1.0"

MECHANISMS = (
    "overhead_inflation",
    "governance_breakdown",
    "insider_benefit",
    "financial_distress",
    "revenue_anomaly",
    "narrative_disclosure",
    "network_exposure",
)

#: Which explanation families legitimately "explain" each planted mechanism.
MECHANISM_FAMILIES: dict[str, set[str]] = {
    "overhead_inflation": {"spending_efficiency", "peer_context"},
    "governance_breakdown": {"governance"},
    "insider_benefit": {"insider_benefit"},
    "financial_distress": {"financial_distress"},
    "revenue_anomaly": {"revenue_pattern", "spending_efficiency"},
    "narrative_disclosure": {"text"},
    "network_exposure": {"network", "governance"},
}

DECOYS = (
    "capital_campaign",
    "startup_overhead",
    "bond_financed",
    "benign_text",
    "small_board",
    "community_interlock",
    "planned_deficit",
)

_SECTORS: dict[str, dict[str, Any]] = {
    "A": {
        "weight": 0.13,
        "log_rev": 13.6,
        "program": 0.78,
        "contrib": 0.55,
        "prog_rev": 0.30,
        "grants": 0.03,
        "assets": 1.4,
        "leverage": 0.20,
        "salary": 0.40,
        "label": "arts and culture",
    },
    "B": {
        "weight": 0.17,
        "log_rev": 15.2,
        "program": 0.81,
        "contrib": 0.30,
        "prog_rev": 0.58,
        "grants": 0.06,
        "assets": 2.2,
        "leverage": 0.30,
        "salary": 0.55,
        "label": "education",
    },
    "C": {
        "weight": 0.10,
        "log_rev": 13.9,
        "program": 0.80,
        "contrib": 0.62,
        "prog_rev": 0.18,
        "grants": 0.05,
        "assets": 1.3,
        "leverage": 0.15,
        "salary": 0.42,
        "label": "environment",
    },
    "E": {
        "weight": 0.18,
        "log_rev": 16.4,
        "program": 0.86,
        "contrib": 0.10,
        "prog_rev": 0.82,
        "grants": 0.02,
        "assets": 1.5,
        "leverage": 0.42,
        "salary": 0.52,
        "label": "health",
    },
    "P": {
        "weight": 0.27,
        "log_rev": 14.4,
        "program": 0.83,
        "contrib": 0.52,
        "prog_rev": 0.30,
        "grants": 0.05,
        "assets": 1.0,
        "leverage": 0.25,
        "salary": 0.48,
        "label": "human services",
    },
    "T": {
        "weight": 0.15,
        "log_rev": 14.8,
        "program": 0.86,
        "contrib": 0.72,
        "prog_rev": 0.04,
        "grants": 0.62,
        "assets": 4.0,
        "leverage": 0.08,
        "salary": 0.15,
        "label": "philanthropy",
    },
}

_STATES = ["WA", "OR", "CA", "TX", "NY", "IL", "MA", "GA", "OH", "CO", "MN", "PA", "NC", "AZ", "MI"]
_PLACES = [
    "Cedar",
    "Harbor",
    "Prairie",
    "Summit",
    "Willow",
    "Granite",
    "Riverbend",
    "Lakeside",
    "Northgate",
    "Maple",
    "Juniper",
    "Coastal",
    "Highland",
    "Sunrise",
    "Ironwood",
    "Bluewater",
    "Aspen",
    "Redstone",
]
_FOCUS = {
    "A": ["Arts Alliance", "Theater Collective", "Music Society", "Heritage Museum", "Film Guild"],
    "B": ["Learning Institute", "Academy", "Scholars Fund", "Literacy Project", "Science Center"],
    "C": ["Watershed Council", "Land Trust", "Conservation Fund", "Wildlife Network", "Green Corps"],
    "E": ["Community Health", "Medical Center", "Clinic Network", "Care Partners", "Research Hospital"],
    "P": ["Family Services", "Food Bank", "Housing Coalition", "Youth Partners", "Senior Network"],
    "T": ["Community Foundation", "Giving Fund", "Philanthropy Partners", "Charitable Trust", "Impact Fund"],
}
_MISSIONS = {
    "A": "Expand access to the {focus} for {place} residents through performances, exhibitions and education",
    "B": "Provide high quality {focus} programs that prepare {place} students for lifelong success",
    "C": "Protect and restore natural habitats of the {place} region through science-based stewardship",
    "E": "Improve the health of {place} communities by delivering compassionate patient care and research",
    "P": "Support {place} families with food, housing, and pathways to economic stability",
    "T": "Strengthen the {place} region by connecting donors with high impact community grants",
}
_PROGRAM_SENTENCES = {
    "A": [
        "Presented {n} public performances attended by community members.",
        "Provided arts education workshops to {n} students in partner schools.",
        "Commissioned {n} new works by regional artists.",
    ],
    "B": [
        "Enrolled {n} students across degree and certificate programs.",
        "Awarded {n} need-based scholarships.",
        "Operated tutoring programs serving {n} learners.",
    ],
    "C": [
        "Restored {n} acres of wetland habitat.",
        "Engaged {n} volunteers in watershed monitoring.",
        "Planted {n} native trees in urban neighborhoods.",
    ],
    "E": [
        "Provided {n} patient visits including uncompensated care.",
        "Offered preventive screenings to {n} residents at community clinics.",
        "Enrolled {n} participants in clinical research studies.",
    ],
    "P": [
        "Delivered {n} meals to seniors and families experiencing food insecurity.",
        "Provided emergency shelter for {n} individuals.",
        "Offered job training to {n} adults.",
    ],
    "T": [
        "Awarded {n} grants to community nonprofits.",
        "Managed donor-advised funds supporting {n} charitable organizations.",
        "Provided capacity-building support to {n} grantees.",
    ],
}
_BENIGN_GOVERNANCE = [
    "The board reviewed the Form 990 before it was filed.",
    "The organization monitors its written conflict of interest policy annually.",
    "Executive compensation was approved by the board using comparability data.",
    "Financial statements were audited by an independent accountant.",
    "Board committees met quarterly to review program outcomes.",
]
_RED_FLAGS = [
    "The organization made a loan to a former officer that remains outstanding.",
    "An excess benefit transaction involving a disqualified person was identified during the year.",
    "Management services are provided by a company owned by a board member's family.",
    "Funds were transferred to an affiliated for-profit entity controlled by an officer.",
    "A state attorney general inquiry regarding the use of restricted donations is ongoing.",
    "Certain expenses of officers were reimbursed without supporting documentation.",
    "Payments were made to a consulting firm in which the executive director holds an interest.",
    "The organization paid personal expenses of a key employee.",
    "Restricted donor funds were used for general operating purposes without donor release.",
    "Excise taxes under section 4958 may apply to compensation paid to a key employee.",
]
_GOVERNANCE_TEXT = [
    "The Form 990 was not provided to the governing body before filing.",
    "The organization does not have a written conflict of interest policy.",
    "Minutes of board meetings were not contemporaneously documented.",
]
_DECOY_TEXT = [
    "Operated a microloan program providing small business loans to {n} entrepreneurs.",
    "Supported scientific investigation of regional water quality through laboratory grants.",
    "Coordinated with a related supporting organization to manage endowment assets.",
    "Transferred funds to an affiliated foundation as part of a board-approved restructuring.",
    "Offered student loan counseling to {n} families.",
    "Received a one-time government grant to expand services after a regional emergency.",
    "Reimbursed volunteer travel expenses under a documented accountable plan.",
]
_CAMPAIGN_TEXT = "Completed a capital campaign that included a one-time bequest for a new facility."
_TITLES = [
    "President",
    "Treasurer",
    "Secretary",
    "Director",
    "Chair",
    "Vice Chair",
    "Executive Director",
    "Chief Financial Officer",
    "Trustee",
]


@dataclass
class SyntheticCohort:
    filings: pd.DataFrame
    relations: pd.DataFrame
    truth: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Org:
    index: int
    ein: str
    name: str
    sector: str
    state: str
    place: str
    focus: str
    fiscal_month: int
    years: list[int]
    log_rev: float
    growth: float
    program: float
    fundraising: float
    contrib: float
    prog_rev: float
    invest: float
    grants: float
    asset_mult: float
    leverage: float
    salary: float
    officer_ratio: float
    margin: float
    board: int
    independent_share: float
    policies: dict[str, float]
    mechanisms: dict[str, dict[str, Any]] = field(default_factory=dict)
    decoy: str | None = None
    officers: list[int] = field(default_factory=list)
    hubs: list[int] = field(default_factory=list)
    related: list[int] = field(default_factory=list)


def _fiscal_period(year: int, month: int) -> tuple[str, str]:
    end = dt.date(year, month, 28) + dt.timedelta(days=4)
    end = end - dt.timedelta(days=end.day)
    begin = (end.replace(year=end.year - 1) + dt.timedelta(days=1)) if month != 12 else dt.date(year, 1, 1)
    return begin.isoformat(), end.isoformat()


class _Generator:
    def __init__(
        self,
        organizations: int,
        years: tuple[int, ...],
        random_state: int,
        risky_share: float,
        label_noise: float,
        decoy_share: float,
        intensity_range: tuple[float, float],
        entry_exit_rate: float = 0.0,
    ) -> None:
        if organizations < 2:
            raise ValueError("organizations must be at least 2")
        if len(years) < 1:
            raise ValueError("years must contain at least one tax year")
        self.n = organizations
        self.years = tuple(sorted(int(year) for year in years))
        self.rng = np.random.default_rng(random_state)
        self.random_state = random_state
        self.risky_share = risky_share
        self.label_noise = label_noise
        self.decoy_share = decoy_share
        self.intensity_range = intensity_range
        self.entry_exit_rate = entry_exit_rate
        self._person_cache: dict[int, str] = {}
        self._next_person = 0

    # ------------------------------------------------------------------ helpers
    def person_id(self, key: int) -> str:
        if key not in self._person_cache:
            self._person_cache[key] = hashed_entity_id(
                f"synthetic person {self.random_state} {key}", "person", SYNTHETIC_SALT
            )
        return self._person_cache[key]

    def new_person(self) -> int:
        self._next_person += 1
        return self._next_person

    def beta_around(self, mean: float, concentration: float = 40.0) -> float:
        mean = float(np.clip(mean, 0.01, 0.99))
        return float(self.rng.beta(mean * concentration, (1 - mean) * concentration))

    # ------------------------------------------------------------------ cohort
    def build_orgs(self) -> list[_Org]:
        rng = self.rng
        sectors = list(_SECTORS)
        weights = np.array([_SECTORS[s]["weight"] for s in sectors])
        weights = weights / weights.sum()
        eins = rng.choice(9_999_999, size=self.n, replace=False) + 1
        orgs: list[_Org] = []
        for index in range(self.n):
            sector = str(rng.choice(sectors, p=weights))
            profile = _SECTORS[sector]
            enters_late, exits_early = rng.random() < self.entry_exit_rate, rng.random() < self.entry_exit_rate / 4
            start = int(rng.integers(0, len(self.years))) if enters_late else 0
            stop = int(rng.integers(start + 1, len(self.years) + 1)) if exits_early else len(self.years)
            log_rev = float(np.clip(rng.normal(profile["log_rev"], 1.0), np.log(8e4), np.log(4e9)))
            contrib = self.beta_around(profile["contrib"], 12)
            prog_rev = self.beta_around(profile["prog_rev"], 12) * (1 - contrib)
            invest = self.beta_around(0.03, 30) * (1 - contrib - prog_rev)
            revenue = float(np.exp(log_rev))
            place = str(rng.choice(_PLACES))
            focus = str(rng.choice(_FOCUS[sector]))
            policies_present = 0.95 if revenue > 1e6 else 0.85
            orgs.append(
                _Org(
                    index=index,
                    ein=f"00{int(eins[index]):07d}",
                    name=f"{place} {focus}",
                    sector=sector,
                    state=str(rng.choice(_STATES)),
                    place=place,
                    focus=focus.lower(),
                    fiscal_month=int(rng.choice([6, 9, 12], p=[0.35, 0.15, 0.5])),
                    years=list(self.years[start:stop]),
                    log_rev=log_rev,
                    growth=float(rng.normal(0.03, 0.04)),
                    program=float(np.clip(profile["program"] + rng.normal(0, 0.04), 0.62, 0.94)),
                    fundraising=float(np.clip(0.02 + 0.10 * contrib + rng.normal(0, 0.015), 0.0, 0.2)),
                    contrib=contrib,
                    prog_rev=prog_rev,
                    invest=invest,
                    grants=float(np.clip(profile["grants"] + rng.normal(0, 0.02), 0.0, 0.85)),
                    asset_mult=float(profile["assets"] * np.exp(rng.normal(0, 0.35))),
                    leverage=float(np.clip(self.beta_around(profile["leverage"], 15), 0.01, 0.85)),
                    salary=float(np.clip(profile["salary"] + rng.normal(0, 0.05), 0.05, 0.75)),
                    officer_ratio=float(np.clip(rng.normal(0.035, 0.012) * (1e6 / revenue) ** 0.22, 0.002, 0.09)),
                    margin=float(rng.normal(0.035, 0.035)),
                    board=int(rng.integers(5, 22)),
                    independent_share=float(np.clip(rng.normal(0.86, 0.08), 0.55, 1.0)),
                    policies={
                        "conflict_policy": float(rng.random() < policies_present),
                        "whistleblower_policy": float(rng.random() < policies_present - 0.05),
                        "document_retention_policy": float(rng.random() < policies_present - 0.03),
                        "financial_statements_audited": float(revenue > 7.5e5 or rng.random() < 0.5),
                        "audit_committee_oversight": float(rng.random() < (0.85 if revenue > 7.5e5 else 0.45)),
                        "family_or_business_relationships": float(rng.random() < 0.07),
                    },
                )
            )
        for org in orgs:
            org.officers = [self.new_person() for _ in range(int(rng.integers(5, 12)))]
        self._assign_mechanisms(orgs)
        self._assign_relationships(orgs)
        return orgs

    def _assign_mechanisms(self, orgs: list[_Org]) -> None:
        rng = self.rng
        n_risky = max(2, int(round(self.risky_share * len(orgs))))
        risky = rng.choice(len(orgs), size=min(n_risky, len(orgs) - 1), replace=False)
        low, high = self.intensity_range
        for position, index in enumerate(risky):
            org = orgs[int(index)]
            count = 1 if rng.random() < 0.7 else 2
            chosen = rng.choice(len(MECHANISMS), size=count, replace=False)
            if position < len(MECHANISMS):  # guarantee every mechanism appears at least once
                chosen[0] = position
            for mechanism_index in sorted(set(int(c) for c in chosen)):
                mechanism = MECHANISMS[mechanism_index]
                onset_position = 0 if rng.random() < 0.45 else int(rng.integers(0, len(org.years)))
                active: list[int] = []
                for year in org.years[onset_position:]:
                    active.append(year)
                    if rng.random() >= 0.88:  # mechanism stops; the organization is clean afterwards
                        break
                org.mechanisms[mechanism] = {
                    "intensity": float(rng.uniform(low, high)),
                    "active_years": active,
                    "red_flags": list(rng.choice(len(_RED_FLAGS), size=2, replace=False)),
                }
        benign = [org for org in orgs if not org.mechanisms]
        for org in benign:
            if rng.random() < self.decoy_share:
                org.decoy = str(rng.choice(DECOYS))

    def _assign_relationships(self, orgs: list[_Org]) -> None:
        rng = self.rng
        # Community leaders: benign interlocks, mostly 2-3 boards, occasionally 4.
        leaders = max(1, len(orgs) // 25)
        for _ in range(leaders):
            seats = int(rng.choice([2, 2, 3, 3, 4]))
            members = rng.choice(len(orgs), size=min(seats, len(orgs)), replace=False)
            person = self.new_person()
            for member in members:
                orgs[int(member)].officers.append(person)
        for org in orgs:
            if org.decoy == "community_interlock":
                person = self.new_person()
                partners = rng.choice(len(orgs), size=min(3, len(orgs)), replace=False)
                org.officers.append(person)
                for partner in partners:
                    if int(partner) != org.index:
                        orgs[int(partner)].officers.append(person)
        # Network-exposure rings: a few hub persons sit on every board of the ring.
        exposed = [org for org in orgs if "network_exposure" in org.mechanisms]
        rng.shuffle(exposed)
        ring_size = 4
        for start in range(0, len(exposed), ring_size):
            ring = exposed[start : start + ring_size]
            if len(ring) < 2 and len(orgs) > 3:  # pair a lone org with a benign shell partner
                partner = orgs[int(rng.integers(0, len(orgs)))]
                if partner is not ring[0]:
                    ring = [*ring, partner]
            hubs = [self.new_person() for _ in range(int(rng.integers(1, 3)))]
            extra = [org for org in orgs if not org.mechanisms and rng.random() < 2.0 / max(len(orgs), 1)][:2]
            for member in [*ring, *extra]:
                member.hubs.extend(hubs)
        # Schedule R related-organization systems (benign; common in health and education).
        for org in orgs:
            if rng.random() < (0.25 if org.sector in {"E", "B"} else 0.08):
                partners = rng.choice(len(orgs), size=int(rng.integers(1, 3)), replace=False)
                org.related = [int(p) for p in partners if int(p) != org.index]

    # ------------------------------------------------------------------ rows
    def build(self) -> SyntheticCohort:
        orgs = self.build_orgs()
        filings: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        truth: list[dict[str, Any]] = []
        for org in orgs:
            self._org_rows(org, orgs, filings, relations, truth)
        filing_frame = pd.DataFrame(filings)
        for column in FILING_COLUMNS:
            if column not in filing_frame:
                filing_frame[column] = np.nan
        truth_frame = pd.DataFrame(truth)
        filing_frame = filing_frame[[*FILING_COLUMNS]].assign(label=truth_frame["label"].to_numpy())
        relation_frame = pd.DataFrame(relations, columns=RELATION_COLUMNS)
        metadata = {
            "generator_version": GENERATOR_VERSION,
            "random_state": self.random_state,
            "organizations": self.n,
            "years": list(self.years),
            "risky_share": self.risky_share,
            "label_noise": self.label_noise,
            "decoy_share": self.decoy_share,
            "entry_exit_rate": self.entry_exit_rate,
            "positive_rate": float(truth_frame["label"].mean()) if len(truth_frame) else 0.0,
            "mechanism_counts": {m: int(truth_frame["mechanisms"].str.contains(m).sum()) for m in MECHANISMS},
        }
        return SyntheticCohort(filing_frame, relation_frame, truth_frame, metadata)

    def _org_rows(self, org: _Org, orgs: list[_Org], filings: list, relations: list, truth: list) -> None:
        rng = self.rng
        log_rev = org.log_rev
        leverage = org.leverage
        officers = list(org.officers)
        policies = dict(org.policies)
        previous_spike = False
        for position, year in enumerate(org.years):
            active = {m: spec for m, spec in org.mechanisms.items() if year in spec["active_years"]}
            log_rev += org.growth + rng.normal(0, 0.07)
            revenue_factor = 1.0
            program = org.program + rng.normal(0, 0.012)
            fundraising = org.fundraising + rng.normal(0, 0.004)
            margin = org.margin + rng.normal(0, 0.02)
            contrib = org.contrib
            officer_ratio = org.officer_ratio * float(np.exp(rng.normal(0, 0.08)))
            year_policies = dict(policies)
            independent_share = org.independent_share
            material_diversion = 0.0
            related_party = 0.0
            asset_mult = org.asset_mult
            sentences: list[str] = []

            # ----- benign decoys
            if org.decoy == "capital_campaign" and position == min(2, len(org.years) - 1):
                revenue_factor *= float(rng.uniform(1.8, 3.2))
                contrib = min(0.92, contrib + 0.35)
                asset_mult *= 1.4
                sentences.append(_CAMPAIGN_TEXT)
            if org.decoy == "startup_overhead" and position < 2:
                program -= float(rng.uniform(0.15, 0.28))
                fundraising += float(rng.uniform(0.04, 0.10))
            if org.decoy == "bond_financed":
                leverage = max(leverage, float(rng.uniform(0.68, 0.9)))
            if org.decoy == "small_board":
                year_policies["whistleblower_policy"] = 0.0
                year_policies["audit_committee_oversight"] = 0.0
            if org.decoy == "planned_deficit" and position in (1, 2):
                margin = -float(rng.uniform(0.05, 0.18))
            if org.decoy == "benign_text":
                sentences.extend(str(rng.choice(_DECOY_TEXT)).format(n=int(rng.integers(20, 900))) for _ in range(2))

            # ----- planted mechanisms
            for mechanism, spec in active.items():
                s = spec["intensity"]
                if mechanism == "overhead_inflation":
                    program -= float(rng.uniform(0.12, 0.30)) * s
                    fundraising += float(rng.uniform(0.0, 0.06)) * s
                elif mechanism == "governance_breakdown":
                    for key in ("conflict_policy", "whistleblower_policy", "document_retention_policy"):
                        if rng.random() < 0.55 * s:
                            year_policies[key] = 0.0
                    if rng.random() < 0.4 * s:
                        year_policies["financial_statements_audited"] = 0.0
                    if rng.random() < 0.6 * s:
                        year_policies["audit_committee_oversight"] = 0.0
                    if rng.random() < 0.6 * s:
                        year_policies["family_or_business_relationships"] = 1.0
                    independent_share = float(rng.uniform(0.2, 0.55))
                    material_diversion = float(rng.random() < 0.22 * s)
                    if rng.random() < 0.35:
                        sentences.append(str(rng.choice(_GOVERNANCE_TEXT)))
                elif mechanism == "insider_benefit":
                    officer_ratio += float(rng.uniform(0.05, 0.16)) * s
                    related_party = float(rng.uniform(0.025, 0.10)) * s
                elif mechanism == "financial_distress":
                    margin = -float(rng.uniform(0.07, 0.22)) * s
                    leverage = min(1.6, leverage + 0.14 * s)
                elif mechanism == "revenue_anomaly":
                    if not previous_spike:
                        revenue_factor *= float(rng.uniform(2.0, 4.0)) ** s
                        contrib = min(0.95, contrib + 0.4)
                        program -= 0.12 * s
                        previous_spike = True
                    else:
                        revenue_factor *= float(rng.uniform(0.3, 0.55))
                        margin = -float(rng.uniform(0.1, 0.3))
                        previous_spike = False
                elif mechanism == "narrative_disclosure":
                    picks = spec["red_flags"][: 1 + int(rng.random() < 0.5 * s)]
                    sentences.extend(_RED_FLAGS[int(i)] for i in picks)
                elif mechanism == "network_exposure":
                    independent_share = min(independent_share, float(rng.uniform(0.35, 0.7)))
                    if rng.random() < 0.3 * s:
                        year_policies["family_or_business_relationships"] = 1.0

            # ----- financial statement assembly (identities hold exactly)
            revenue = round(float(np.exp(log_rev)) * revenue_factor)
            margin = float(np.clip(margin, -0.6, 0.35))
            expenses = max(1_000, round(revenue * (1.0 - margin)))
            program = float(np.clip(program, 0.2, 0.95))
            fundraising = float(np.clip(fundraising, 0.0, 0.3))
            if program + fundraising > 0.97:
                fundraising = 0.97 - program
            program_expenses = round(expenses * program)
            fundraising_expenses = round(expenses * fundraising)
            management_expenses = expenses - program_expenses - fundraising_expenses
            officer_comp = round(expenses * float(np.clip(officer_ratio, 0.001, 0.4)))
            other_salaries = max(0, round(expenses * org.salary) - officer_comp)
            grants_paid = min(program_expenses, round(expenses * org.grants))
            contributions = round(revenue * contrib)
            program_revenue = round(revenue * org.prog_rev * (1 - contrib) / max(1 - org.contrib, 1e-6))
            investment = round(revenue * org.invest)
            if contributions + program_revenue + investment > revenue:
                program_revenue = max(0, revenue - contributions - investment)
            assets = max(10_000, round(revenue * asset_mult * float(np.exp(rng.normal(0, 0.05)))))
            liabilities = round(assets * float(np.clip(leverage + rng.normal(0, 0.01), 0.0, 1.8)))
            voting = org.board
            independent = int(round(voting * float(np.clip(independent_share, 0.0, 1.0))))
            employees = max(0, int(round(revenue / float(rng.uniform(70_000, 130_000)))))
            begin, end = _fiscal_period(year, org.fiscal_month)
            filing_id = f"{org.ein}-{year}"

            # ----- officers (Part VII) with turnover; hubs and interlocks persist
            if position > 0:
                officers = [p for p in officers if rng.random() < 0.88 or p not in org.officers[:5]]
                while len(officers) < 5:
                    officers.append(self.new_person())
            show_hubs = "network_exposure" in active or (org.hubs and "network_exposure" not in org.mechanisms)
            roster = list(dict.fromkeys([*officers, *(org.hubs if show_hubs else [])]))
            compensated = roster[: max(1, min(3, len(roster)))]
            for rank, person in enumerate(roster):
                amount = round(officer_comp / len(compensated)) if person in compensated else 0
                relations.append(
                    {
                        "relation_id": f"rel:{filing_id}:officer:{rank}",
                        "source_filing_id": filing_id,
                        "source_ein": org.ein,
                        "target_id": self.person_id(person),
                        "target_ein": "",
                        "target_name_hash": "",
                        "target_kind": "person",
                        "tax_year": year,
                        "relation_type": "officer",
                        "amount": float(amount),
                        "title": _TITLES[rank % len(_TITLES)],
                        "metadata_json": "{}",
                    }
                )
            for rank, partner in enumerate(org.related):
                target = orgs[partner]
                relations.append(
                    {
                        "relation_id": f"rel:{filing_id}:related:{rank}",
                        "source_filing_id": filing_id,
                        "source_ein": org.ein,
                        "target_id": f"org:{target.ein}",
                        "target_ein": target.ein,
                        "target_name_hash": "",
                        "target_kind": "organization",
                        "tax_year": year,
                        "relation_type": "related_tax_exempt_organization",
                        "amount": 0.0,
                        "title": "Schedule R related organization",
                        "metadata_json": json.dumps({"schedule": "R"}),
                    }
                )
            related_amount = round(expenses * related_party)
            if related_amount == 0 and rng.random() < 0.04:
                related_amount = round(expenses * float(rng.uniform(0.001, 0.008)))
            if related_amount > 0:
                parts = int(rng.integers(1, 4))
                for part in range(parts):
                    relations.append(
                        {
                            "relation_id": f"rel:{filing_id}:schedule-l:{part}",
                            "source_filing_id": filing_id,
                            "source_ein": org.ein,
                            "target_id": self.person_id(roster[part % len(roster)]),
                            "target_ein": "",
                            "target_name_hash": "",
                            "target_kind": "person",
                            "tax_year": year,
                            "relation_type": "interested_person_transaction",
                            "amount": float(round(related_amount / parts)),
                            "title": "Schedule L business transaction",
                            "metadata_json": json.dumps({"schedule": "L"}),
                        }
                    )

            # ----- narrative
            template = _PROGRAM_SENTENCES[org.sector]
            narrative = [str(rng.choice(template)).format(n=int(rng.integers(40, 25_000)))]
            if rng.random() < 0.6:
                narrative.append(str(rng.choice(_BENIGN_GOVERNANCE)))
            narrative.extend(sentences)
            rng.shuffle(narrative)
            mission = _MISSIONS[org.sector].format(focus=org.focus, place=org.place)

            filings.append(
                {
                    "filing_id": filing_id,
                    "ein": org.ein,
                    "tax_year": year,
                    "organization_name": org.name,
                    "filing_type": "990",
                    "tax_period_begin": begin,
                    "tax_period_end": end,
                    "return_timestamp": "",
                    "amended_return": 0.0,
                    "state": org.state,
                    "country": "US",
                    "website": "",
                    "source_file": "synthetic",
                    "source_url": f"synthetic://taxguard-bench/{org.ein}/{year}",
                    "source_sha256": "",
                    "xml_schema_version": "",
                    "parser_version": GENERATOR_VERSION,
                    "total_revenue": float(revenue),
                    "total_expenses": float(expenses),
                    "program_service_expenses": float(program_expenses),
                    "fundraising_expenses": float(fundraising_expenses),
                    "management_expenses": float(management_expenses),
                    "total_assets": float(assets),
                    "total_liabilities": float(liabilities),
                    "net_assets": float(assets - liabilities),
                    "contributions": float(contributions),
                    "program_service_revenue": float(program_revenue),
                    "investment_income": float(investment),
                    "grants_paid": float(grants_paid),
                    "officer_compensation": float(officer_comp),
                    "other_salaries": float(other_salaries),
                    "related_party_transactions": float(related_amount),
                    "voting_members": float(voting),
                    "independent_voting_members": float(independent),
                    "employees_count": float(employees),
                    "volunteers_count": float(int(rng.integers(0, 400))),
                    "conflict_policy": year_policies["conflict_policy"],
                    "whistleblower_policy": year_policies["whistleblower_policy"],
                    "document_retention_policy": year_policies["document_retention_policy"],
                    "material_diversion": material_diversion,
                    "financial_statements_audited": year_policies["financial_statements_audited"],
                    "audit_committee_oversight": year_policies["audit_committee_oversight"],
                    "family_or_business_relationships": year_policies["family_or_business_relationships"],
                    "ntee_code": f"{org.sector}{int(rng.integers(20, 99))}",
                    "mission": mission,
                    "narrative": " ".join(narrative),
                }
            )
            clean_label = int(bool(active))
            noisy = clean_label if rng.random() >= self.label_noise else 1 - clean_label
            truth.append(
                {
                    "filing_id": filing_id,
                    "ein": org.ein,
                    "tax_year": year,
                    "label": int(noisy),
                    "clean_label": clean_label,
                    "mechanisms": "|".join(sorted(active)),
                    "mechanism_count": len(active),
                    "max_intensity": max((spec["intensity"] for spec in active.values()), default=0.0),
                    "decoy": org.decoy or "",
                }
            )


def generate_synthetic_benchmark(
    organizations: int = 1000,
    years: tuple[int, ...] | list[int] = (2019, 2020, 2021, 2022, 2023, 2024),
    random_state: int = 0,
    *,
    risky_share: float = 0.2,
    label_noise: float = 0.03,
    decoy_share: float = 0.3,
    intensity_range: tuple[float, float] = (0.5, 1.4),
    entry_exit_rate: float = 0.2,
) -> SyntheticCohort:
    """Generate a labeled cohort plus per-row ground truth (mechanisms, decoys, clean labels).

    ``entry_exit_rate`` is the share of organizations that start filing after the first
    year (a quarter as many stop early), producing an unbalanced panel.
    """
    return _Generator(
        organizations,
        tuple(years),
        random_state,
        risky_share,
        label_noise,
        decoy_share,
        intensity_range,
        entry_exit_rate,
    ).build()


def generate_synthetic_dataset(
    organizations: int = 200,
    years: tuple[int, ...] | list[int] = (2021, 2022, 2023, 2024),
    random_state: int = 42,
    **kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(filings_with_label, relations)`` for tests, demos and experiments.

    Defaults to a balanced panel (every organization files every year).
    """
    kwargs.setdefault("entry_exit_rate", 0.0)
    cohort = generate_synthetic_benchmark(organizations, years, random_state, **kwargs)
    return cohort.filings, cohort.relations
