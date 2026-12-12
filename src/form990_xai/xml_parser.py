"""Version-tolerant parser for IRS e-file Form 990 / 990-EZ / 990-PF XML returns.

* Namespace-agnostic: element names are matched by local name.
* Schema-tolerant: every canonical field lists aliases spanning the 2009-2025 schemas.
* Safe: DOCTYPE/ENTITY declarations are rejected (IRS returns never contain them), archive
  members are streamed with size limits and path checks, and one bad return never aborts a run.
* Private by design: person names are replaced with keyed HMAC pseudonyms before they leave
  the parser; only titles, role flags and amounts are kept.
"""

from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from . import PARSER_VERSION
from .entities import hashed_entity_id, name_fingerprint
from .schema import (
    FILING_COLUMNS,
    OFFICER_COLUMNS,
    RELATION_COLUMNS,
    coerce_indicator,
    normalize_ein,
    normalize_form_type,
    validate_filings,
)
from .utils import sha256_bytes

DEFAULT_MAX_MEMBER_BYTES = 64 * 1024 * 1024
_FORBIDDEN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_OBJECT_ID_FILENAME = re.compile(r"^(\d{9,})(?:_public)?$")

FORM_ELEMENTS = ("IRS990", "IRS990EZ", "IRS990PF")

#: canonical field -> aliases (local names or slash paths under the main form element).
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "total_revenue": (
        "CYTotalRevenueAmt",
        "TotalRevenueCurrentYear",
        "TotalRevenueAmt",
        "TotalRevenue",
        "AnalysisOfRevenueAndExpenses/TotalRevAndExpnssAmt",
    ),
    "total_expenses": (
        "CYTotalExpensesAmt",
        "TotalExpensesCurrentYear",
        "TotalExpensesAmt",
        "TotalExpenses",
        "AnalysisOfRevenueAndExpenses/TotalExpensesRevAndExpnssAmt",
    ),
    "program_service_expenses": (
        "TotalFunctionalExpensesGrp/ProgramServicesAmt",
        "TotalFunctionalExpenses/ProgramServices",
        "TotalProgramServiceExpensesAmt",
        "TotalProgramServiceExpense",
    ),
    "management_expenses": (
        "TotalFunctionalExpensesGrp/ManagementAndGeneralAmt",
        "TotalFunctionalExpenses/ManagementAndGeneral",
    ),
    "fundraising_expenses": (
        "TotalFunctionalExpensesGrp/FundraisingAmt",
        "TotalFunctionalExpenses/Fundraising",
        "CYTotalFundraisingExpenseAmt",
    ),
    "total_assets": (
        "TotalAssetsEOYAmt",
        "TotalAssetsGrp/EOYAmt",
        "Form990TotalAssetsGrp/EOYAmt",
        "TotalAssetsEndOfYear",
        "TotalAssetsEOYFMVAmt",
    ),
    "total_liabilities": (
        "TotalLiabilitiesEOYAmt",
        "TotalLiabilitiesGrp/EOYAmt",
        "SumOfTotalLiabilitiesGrp/EOYAmt",
        "TotalLiabilitiesEndOfYear",
    ),
    "net_assets": (
        "NetAssetsOrFundBalancesEOYAmt",
        "NetAssetsOrFundBalancesGrp/EOYAmt",
        "NetAssetsOrFundBalancesEndOfYear",
        "TotNetAstOrFundBalancesEOYAmt",
    ),
    "contributions": (
        "CYContributionsGrantsAmt",
        "ContributionsGrantsCurrentYear",
        "ContributionsGiftsGrantsEtcAmt",
        "AnalysisOfRevenueAndExpenses/ContriRcvdRevAndExpnssAmt",
    ),
    "program_service_revenue": ("CYProgramServiceRevenueAmt", "ProgramServiceRevenueCY", "ProgramServiceRevenueAmt"),
    "investment_income": ("CYInvestmentIncomeAmt", "InvestmentIncomeCurrentYear", "InvestmentIncomeAmt"),
    "grants_paid": (
        "CYGrantsAndSimilarPaidAmt",
        "GrantsAndSimilarAmntsCY",
        "GrantsAndSimilarAmountsPaidAmt",
        "AnalysisOfRevenueAndExpenses/ContriPaidRevAndExpnssAmt",
    ),
    "officer_compensation": (
        "CompCurrentOfcrDirectorsGrp/TotalAmt",
        "CompCurrentOfficersDirectors/Total",
        "AnalysisOfRevenueAndExpenses/CompOfcrDirTrstRevAndExpnssAmt",
    ),
    "other_salaries": ("OtherSalariesAndWagesGrp/TotalAmt", "OtherSalariesAndWages/Total"),
    "voting_members": (
        "VotingMembersGoverningBodyCnt",
        "NbrVotingMembersGoverningBody",
        "GoverningBodyVotingMembersCnt",
    ),
    "independent_voting_members": ("VotingMembersIndependentCnt", "NbrIndependentVotingMembers"),
    "employees_count": ("TotalEmployeeCnt", "TotalNbrEmployees"),
    "volunteers_count": ("TotalVolunteersCnt", "TotalNbrVolunteers"),
    "conflict_policy": ("ConflictOfInterestPolicyInd", "ConflictOfInterestPolicy"),
    "whistleblower_policy": ("WhistleblowerPolicyInd", "WhistleblowerPolicy"),
    "document_retention_policy": ("DocumentRetentionPolicyInd", "DocumentRetentionPolicy"),
    "material_diversion": ("MaterialDiversionOrMisuseInd", "MaterialDiversionOrMisuse"),
    "financial_statements_audited": ("FSAuditedInd", "FinancialStatementsAudited"),
    "audit_committee_oversight": ("AuditCommitteeInd", "AuditCommittee"),
    "family_or_business_relationships": ("FamilyOrBusinessRlnInd", "FamilyOrBusinessRelationship"),
    "amended_return": ("AmendedReturnInd", "AmendedReturn"),
    "website": ("WebsiteAddressTxt", "WebSite", "WebsiteAddress"),
    "mission": (
        "MissionDesc",
        "ActivityOrMissionDesc",
        "PrimaryExemptPurposeTxt",
        "Mission",
        "ActivityOrMissionDescription",
    ),
}
NUMERIC_FIELDS = {
    "total_revenue",
    "total_expenses",
    "program_service_expenses",
    "management_expenses",
    "fundraising_expenses",
    "total_assets",
    "total_liabilities",
    "net_assets",
    "contributions",
    "program_service_revenue",
    "investment_income",
    "grants_paid",
    "officer_compensation",
    "other_salaries",
    "voting_members",
    "independent_voting_members",
    "employees_count",
    "volunteers_count",
}
INDICATOR_FIELDS = {
    "conflict_policy",
    "whistleblower_policy",
    "document_retention_policy",
    "material_diversion",
    "financial_statements_audited",
    "audit_committee_oversight",
    "family_or_business_relationships",
    "amended_return",
}
NARRATIVE_TAGS = (
    "ActivityOrMissionDesc",
    "DescriptionProgramSrvcAccomTxt",
    "DescriptionOfProgramServiceAccom",
    "ExplanationTxt",
    "ExplnTxt",
    "Explanation",
    "PrimaryExemptPurposeTxt",
)
OFFICER_GROUPS = (
    "Form990PartVIISectionAGrp",
    "Form990PartVIISectionA",
    "OfficerDirectorTrusteeEmplGrp",
    "OfficerDirectorTrusteeKeyEmpl",
    "OfficerDirTrstKeyEmplGrp",
)
RELATED_ORG_GROUPS = {
    "IdRelatedTaxExemptOrgGrp": "related_tax_exempt_organization",
    "IdRelatedOrgTxblPartnershipGrp": "related_taxable_partnership",
    "IdRelatedOrgTxblCorpTrGrp": "related_taxable_corporation",
    "IdDisregardedEntitiesGrp": "related_disregarded_entity",
}
INTERESTED_PERSON_GROUPS = {
    "BusTrInvolveInterestedPrsnGrp": ("interested_person_transaction", ("TransactionAmt",)),
    "LoansBtwnOrgInterestedPrsnGrp": ("interested_person_loan", ("BalanceDueAmt", "OriginalPrincipalAmt", "LoanAmt")),
    "GrntAsstBnftInterestedPrsnGrp": ("interested_person_grant", ("CashGrantAmt", "GrantAmt")),
}
MAX_NARRATIVE_CHARS = 4000


class UnsafeXMLError(ValueError):
    """Raised for XML that declares a DOCTYPE or ENTITY (never present in IRS returns)."""


@dataclass
class ParsedReturn:
    filing: dict[str, Any]
    officers: list[dict[str, Any]] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedBundle:
    filings: pd.DataFrame
    officers: pd.DataFrame
    relations: pd.DataFrame
    report: dict[str, Any]


# ----------------------------------------------------------------------------- XML helpers
def _strip_namespaces(root: ET.Element) -> ET.Element:
    for element in root.iter():
        if isinstance(element.tag, str) and "}" in element.tag:
            element.tag = element.tag.rsplit("}", 1)[1]
        if element.attrib:
            element.attrib = {key.rsplit("}", 1)[-1]: value for key, value in element.attrib.items()}
    return root


def _load_root(payload: bytes) -> ET.Element:
    if _FORBIDDEN.search(payload):
        raise UnsafeXMLError("DOCTYPE/ENTITY declarations are not allowed in Form 990 XML")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        raise ValueError(f"malformed XML: {error}") from error
    return _strip_namespaces(root)


def _text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _first(element: ET.Element | None, *paths: str) -> ET.Element | None:
    if element is None:
        return None
    for path in paths:
        found = element.find(f".//{path}")
        if found is not None:
            return found
    return None


def _number(value: str) -> float | None:
    text = value.replace(",", "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _person_name(group: ET.Element) -> str:
    name = _text(_first(group, "PersonNm", "NamePerson", "PersonName"))
    if name:
        return name
    business = _first(group, "BusinessName", "NameBusiness", "BusinessNameLine1Txt", "BusinessNameLine1")
    return _text(business)


def _object_id(root: ET.Element, source_name: str | None) -> str:
    explicit = root.attrib.get("objectId") or root.attrib.get("ObjectId")
    if explicit:
        return explicit
    if source_name:
        stem = Path(source_name).name.rsplit(".", 1)[0]
        match = _OBJECT_ID_FILENAME.match(stem)
        if match:
            return match.group(1)
    return ""


# ----------------------------------------------------------------------------- parsing
def parse_return_bytes(
    payload: bytes,
    *,
    entity_salt: str | None = None,
    source_name: str | None = None,
    extract_entities: bool = True,
) -> ParsedReturn:
    """Parse one return. Person-level output requires ``entity_salt`` (see ``entities.py``)."""
    root = _load_root(payload)
    if root.tag != "Return":
        raise ValueError(f"unexpected root element <{root.tag}>; expected <Return>")
    header = root.find("ReturnHeader")
    data = root.find("ReturnData")
    if header is None or data is None:
        raise ValueError("return is missing ReturnHeader or ReturnData")
    form = next((data.find(name) for name in FORM_ELEMENTS if data.find(name) is not None), None)
    if form is None:
        raise ValueError("return does not contain an IRS990, IRS990EZ or IRS990PF document")
    warnings: list[str] = []

    ein = normalize_ein(_text(_first(header, "Filer/EIN", "EIN")))
    if not ein:
        raise ValueError("filer EIN missing")
    year_text = _text(_first(header, "TaxYr", "TaxYear"))
    period_end = _text(_first(header, "TaxPeriodEndDt", "TaxPeriodEndDate"))
    period_begin = _text(_first(header, "TaxPeriodBeginDt", "TaxPeriodBeginDate"))
    if year_text.isdigit():
        tax_year = int(year_text)
    elif period_begin[:4].isdigit():
        tax_year = int(period_begin[:4])
        warnings.append("TaxYr missing; derived from TaxPeriodBeginDt")
    else:
        raise ValueError("tax year missing")
    filing_type = normalize_form_type(_text(_first(header, "ReturnTypeCd", "ReturnType"))) or form.tag.removeprefix(
        "IRS"
    )
    object_id = _object_id(root, source_name)
    filing_id = object_id or f"{ein}-{tax_year}-{filing_type}"

    filing: dict[str, Any] = {column: None for column in FILING_COLUMNS}
    filing.update(
        {
            "filing_id": filing_id,
            "ein": ein,
            "tax_year": tax_year,
            "organization_name": _text(
                _first(
                    header,
                    "Filer/BusinessName/BusinessNameLine1Txt",
                    "Filer/BusinessName/BusinessNameLine1",
                    "Filer/Name/BusinessNameLine1",
                )
            ),
            "filing_type": filing_type,
            "tax_period_begin": period_begin,
            "tax_period_end": period_end,
            "return_timestamp": _text(_first(header, "ReturnTs", "Timestamp")),
            "state": _text(_first(header, "Filer/USAddress/StateAbbreviationCd", "Filer/USAddress/State")),
            "country": _text(_first(header, "Filer/ForeignAddress/CountryCd")) or "US",
            "source_file": source_name or "",
            "source_url": "",
            "source_sha256": sha256_bytes(payload),
            "xml_schema_version": root.attrib.get("returnVersion", ""),
            "parser_version": PARSER_VERSION,
        }
    )
    for canonical, aliases in FIELD_ALIASES.items():
        element = _first(form, *aliases)
        if element is None:
            continue
        value = _text(element)
        if canonical in NUMERIC_FIELDS:
            filing[canonical] = _number(value)
        elif canonical in INDICATOR_FIELDS:
            filing[canonical] = coerce_indicator(value)
        else:
            filing[canonical] = value
    if filing.get("program_service_expenses") is None:
        program = form.find("ProgramServicesAmt")  # Part I summary line (direct child only)
        if program is not None:
            filing["program_service_expenses"] = _number(_text(program))

    narrative_parts: list[str] = []
    for document in data:
        for tag in NARRATIVE_TAGS:
            for element in document.iter(tag):
                text = _text(element)
                if text and text not in narrative_parts:
                    narrative_parts.append(text)
    filing["narrative"] = " ".join(narrative_parts)[:MAX_NARRATIVE_CHARS]

    officers: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    related_amount = 0.0
    schedule_l_seen = False
    if extract_entities:
        if not entity_salt:
            raise ValueError("entity_salt is required to extract officers and relations")
        for group_tag in OFFICER_GROUPS:
            for group in form.iter(group_tag):
                name = _person_name(group)
                if not name:
                    warnings.append(f"{group_tag} without a name skipped")
                    continue
                person_id = hashed_entity_id(name, "person", entity_salt)
                title = _text(_first(group, "TitleTxt", "Title"))
                comp = (
                    _number(
                        _text(
                            _first(
                                group, "ReportableCompFromOrgAmt", "ReportableCompFromOrganization", "CompensationAmt"
                            )
                        )
                    )
                    or 0.0
                )
                officers.append(
                    {
                        "filing_id": filing_id,
                        "ein": ein,
                        "tax_year": tax_year,
                        "person_id": person_id,
                        "title": title,
                        "average_hours_per_week": _number(
                            _text(_first(group, "AverageHoursPerWeekRt", "AverageHoursPerWeek"))
                        ),
                        "reportable_compensation": comp,
                        "related_org_compensation": _number(_text(_first(group, "ReportableCompFromRltdOrgAmt"))),
                        "other_compensation": _number(_text(_first(group, "OtherCompensationAmt"))),
                        "is_officer": coerce_indicator(_text(_first(group, "OfficerInd", "Officer"))),
                        "is_trustee_or_director": coerce_indicator(
                            _text(_first(group, "IndividualTrusteeOrDirectorInd", "IndividualTrusteeOrDirector"))
                        ),
                        "is_key_employee": coerce_indicator(_text(_first(group, "KeyEmployeeInd", "KeyEmployee"))),
                        "is_highest_compensated": coerce_indicator(
                            _text(_first(group, "HighestCompensatedEmployeeInd", "HighestCompensatedEmployee"))
                        ),
                    }
                )
                relations.append(
                    _relation(
                        filing_id,
                        ein,
                        tax_year,
                        "officer",
                        target_id=person_id,
                        target_kind="person",
                        amount=comp,
                        title=title,
                    )
                )
        for document in data:
            for group_tag, relation_type in RELATED_ORG_GROUPS.items():
                for group in document.iter(group_tag):
                    name = _text(
                        _first(
                            group,
                            "DisregardedEntityName",
                            "RelatedOrganizationName",
                            "BusinessName",
                            "BusinessNameLine1Txt",
                        )
                    )
                    target_ein = normalize_ein(_text(_first(group, "EIN")))
                    if not name and not target_ein:
                        continue
                    target_id = (
                        f"org:{target_ein}" if target_ein else hashed_entity_id(name, "organization", entity_salt)
                    )
                    relations.append(
                        _relation(
                            filing_id,
                            ein,
                            tax_year,
                            relation_type,
                            target_id=target_id,
                            target_ein=target_ein,
                            target_kind="organization",
                            target_name_hash=name_fingerprint(name),
                            title=_text(_first(group, "PrimaryActivitiesTxt", "PrimaryActivities")),
                        )
                    )
            for group_tag, (relation_type, amount_tags) in INTERESTED_PERSON_GROUPS.items():
                for group in document.iter(group_tag):
                    schedule_l_seen = True
                    name = _person_name(group)
                    amount = _number(_text(_first(group, *amount_tags))) or 0.0
                    related_amount += amount
                    target_id = hashed_entity_id(name, "person", entity_salt) if name else ""
                    relations.append(
                        _relation(
                            filing_id,
                            ein,
                            tax_year,
                            relation_type,
                            target_id=target_id,
                            target_kind="person",
                            amount=amount,
                            title=_text(
                                _first(group, "RelationshipDescriptionTxt", "TransactionDesc", "PurposeOfLoanTxt")
                            ),
                        )
                    )
    if schedule_l_seen:
        filing["related_party_transactions"] = related_amount
    return ParsedReturn(filing=filing, officers=officers, relations=relations, warnings=warnings)


def _relation(
    filing_id: str,
    ein: str,
    tax_year: int,
    relation_type: str,
    *,
    target_id: str = "",
    target_ein: str = "",
    target_name_hash: str = "",
    target_kind: str = "",
    amount: float = 0.0,
    title: str = "",
) -> dict[str, Any]:
    material = f"{filing_id}|{relation_type}|{target_id}|{target_ein}|{title}|{amount}"
    return {
        "relation_id": "rel:" + sha256_bytes(material.encode("utf-8"))[:24],
        "source_filing_id": filing_id,
        "source_ein": ein,
        "target_id": target_id,
        "target_ein": target_ein,
        "target_name_hash": target_name_hash,
        "target_kind": target_kind,
        "tax_year": tax_year,
        "relation_type": relation_type,
        "amount": float(amount),
        "title": title,
        "metadata_json": '{"derived": false, "source": "filing"}',
    }


def parse_return_xml(path: str | os.PathLike[str], *, entity_salt: str | None = None) -> ParsedReturn:
    payload = Path(path).read_bytes()
    return parse_return_bytes(
        payload, entity_salt=entity_salt, source_name=Path(path).name, extract_entities=entity_salt is not None
    )


def parse_filing_xml(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse only the filing-level record (no people, so no salt needed)."""
    payload = Path(path).read_bytes()
    return parse_return_bytes(payload, source_name=Path(path).name, extract_entities=False).filing


def _bundle(results: Iterable[ParsedReturn]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    filings, officers, relations = [], [], []
    for result in results:
        filings.append(result.filing)
        officers.extend(result.officers)
        relations.extend(result.relations)
    filing_frame = pd.DataFrame(filings, columns=FILING_COLUMNS)
    if len(filing_frame):
        filing_frame = validate_filings(filing_frame)
    return (
        filing_frame,
        pd.DataFrame(officers, columns=OFFICER_COLUMNS),
        pd.DataFrame(relations, columns=RELATION_COLUMNS),
    )


def parse_xml_directory(
    directory: str | os.PathLike[str],
    *,
    entity_salt: str | None = None,
    pattern: str = "*.xml",
    return_bundle: bool = False,
) -> pd.DataFrame | ParsedBundle:
    """Parse every XML file under ``directory`` (recursively). Failures are reported, not raised."""
    started = time.perf_counter()
    results: list[ParsedReturn] = []
    errors: list[str] = []
    paths = sorted(Path(directory).rglob(pattern))
    for path in paths:
        try:
            results.append(parse_return_xml(path, entity_salt=entity_salt))
        except (ValueError, OSError) as error:
            errors.append(f"{path.name}: {error}")
    filings, officers, relations = _bundle(results)
    if not return_bundle:
        return filings
    report = {
        "source": str(directory),
        "files_seen": len(paths),
        "parsed_returns": len(results),
        "failed_returns": len(errors),
        "errors": errors[:200],
        "parser_version": PARSER_VERSION,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    return ParsedBundle(filings, officers, relations, report)


def _member_is_unsafe(info: zipfile.ZipInfo) -> bool:
    name = info.filename.replace("\\", "/")
    parts = [part for part in name.split("/") if part]
    is_symlink = (info.external_attr >> 16) & 0o170000 == 0o120000
    return name.startswith("/") or ":" in name.split("/")[0] or ".." in parts or is_symlink


def _read_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    with archive.open(info) as handle:
        payload = handle.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"oversized archive member {info.filename}: exceeds {limit} bytes after decompression")
    return payload


def parse_xml_archive(
    archive_path: str | os.PathLike[str],
    *,
    entity_salt: str | None = None,
    max_member_bytes: int = DEFAULT_MAX_MEMBER_BYTES,
    max_members: int | None = None,
) -> ParsedBundle:
    """Stream-parse an IRS TEOS ZIP without extracting it to disk."""
    started = time.perf_counter()
    path = Path(archive_path)
    results: list[ParsedReturn] = []
    errors: list[str] = []
    seen = xml_members = 0
    form_types: Counter[str] = Counter()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            seen += 1
            if not info.filename.lower().endswith(".xml"):
                continue
            xml_members += 1
            if max_members is not None and xml_members > max_members:
                break
            try:
                if _member_is_unsafe(info):
                    raise ValueError(f"unsafe archive member {info.filename!r}")
                if info.file_size > max_member_bytes:
                    raise ValueError(f"oversized archive member {info.filename}: {info.file_size} bytes")
                payload = _read_member(archive, info, max_member_bytes)
                result = parse_return_bytes(
                    payload,
                    entity_salt=entity_salt,
                    source_name=info.filename,
                    extract_entities=entity_salt is not None,
                )
                results.append(result)
                form_types[result.filing["filing_type"]] += 1
            except (ValueError, zipfile.BadZipFile, OSError) as error:
                errors.append(
                    str(error) if str(error).startswith(("unsafe", "oversized")) else f"{info.filename}: {error}"
                )
    filings, officers, relations = _bundle(results)
    report = {
        "archive": path.name,
        "archive_bytes": path.stat().st_size,
        "members_seen": seen,
        "xml_members": xml_members,
        "parsed_returns": len(results),
        "failed_returns": len(errors),
        "errors": errors[:200],
        "form_types": dict(form_types),
        "parser_version": PARSER_VERSION,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    return ParsedBundle(filings, officers, relations, report)


def parse_xml_bytes_iter(payloads: Iterable[tuple[str, bytes]], *, entity_salt: str | None = None) -> ParsedBundle:
    """Parse ``(name, bytes)`` pairs - handy for custom storage backends and benchmarks."""
    started = time.perf_counter()
    results, errors = [], []
    for name, payload in payloads:
        try:
            results.append(
                parse_return_bytes(
                    payload, entity_salt=entity_salt, source_name=name, extract_entities=entity_salt is not None
                )
            )
        except ValueError as error:
            errors.append(f"{name}: {error}")
    filings, officers, relations = _bundle(results)
    report = {
        "parsed_returns": len(results),
        "failed_returns": len(errors),
        "errors": errors[:200],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    return ParsedBundle(filings, officers, relations, report)


def render_filing_xml(filing: dict[str, Any], officers: Iterable[dict[str, Any]] = ()) -> bytes:
    """Render a normalized filing back into minimal IRS-style XML (used by tests and benchmarks)."""

    def esc(value: Any) -> str:
        return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def amount(key: str, tag: str) -> str:
        value = filing.get(key)
        return "" if value is None or pd.isna(value) else f"<{tag}>{int(round(float(value)))}</{tag}>"

    def indicator(key: str, tag: str) -> str:
        value = filing.get(key)
        return "" if value is None or pd.isna(value) else f"<{tag}>{'true' if float(value) == 1 else 'false'}</{tag}>"

    officer_xml = "".join(
        f"<Form990PartVIISectionAGrp><PersonNm>{esc(o['name'])}</PersonNm>"
        f"<TitleTxt>{esc(o.get('title', ''))}</TitleTxt>"
        f"<ReportableCompFromOrgAmt>{int(o.get('amount', 0))}</ReportableCompFromOrgAmt><OfficerInd>X</OfficerInd>"
        f"</Form990PartVIISectionAGrp>"
        for o in officers
    )
    body = "".join(
        [
            amount("voting_members", "VotingMembersGoverningBodyCnt"),
            amount("independent_voting_members", "VotingMembersIndependentCnt"),
            amount("employees_count", "TotalEmployeeCnt"),
            amount("contributions", "CYContributionsGrantsAmt"),
            amount("program_service_revenue", "CYProgramServiceRevenueAmt"),
            amount("investment_income", "CYInvestmentIncomeAmt"),
            amount("total_revenue", "CYTotalRevenueAmt"),
            amount("grants_paid", "CYGrantsAndSimilarPaidAmt"),
            amount("total_expenses", "CYTotalExpensesAmt"),
            amount("total_assets", "TotalAssetsEOYAmt"),
            amount("total_liabilities", "TotalLiabilitiesEOYAmt"),
            amount("net_assets", "NetAssetsOrFundBalancesEOYAmt"),
            indicator("family_or_business_relationships", "FamilyOrBusinessRlnInd"),
            indicator("material_diversion", "MaterialDiversionOrMisuseInd"),
            indicator("conflict_policy", "ConflictOfInterestPolicyInd"),
            indicator("whistleblower_policy", "WhistleblowerPolicyInd"),
            indicator("document_retention_policy", "DocumentRetentionPolicyInd"),
            indicator("financial_statements_audited", "FSAuditedInd"),
            indicator("audit_committee_oversight", "AuditCommitteeInd"),
            f"<MissionDesc>{esc(filing.get('mission') or '')}</MissionDesc>",
            officer_xml,
            f"<ProgSrvcAccomActyOtherGrp><DescriptionProgramSrvcAccomTxt>{esc(filing.get('narrative') or '')}"
            "</DescriptionProgramSrvcAccomTxt></ProgSrvcAccomActyOtherGrp>",
            "<CompCurrentOfcrDirectorsGrp>"
            + amount("officer_compensation", "TotalAmt")
            + "</CompCurrentOfcrDirectorsGrp>",
            "<OtherSalariesAndWagesGrp>" + amount("other_salaries", "TotalAmt") + "</OtherSalariesAndWagesGrp>",
            "<TotalFunctionalExpensesGrp>"
            + amount("total_expenses", "TotalAmt")
            + amount("program_service_expenses", "ProgramServicesAmt")
            + amount("management_expenses", "ManagementAndGeneralAmt")
            + amount("fundraising_expenses", "FundraisingAmt")
            + "</TotalFunctionalExpensesGrp>",
        ]
    )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?><Return xmlns="http://www.irs.gov/efile" returnVersion="2023v4.0">'
        "<ReturnHeader>"
        f"<TaxPeriodEndDt>{esc(filing.get('tax_period_end') or '')}</TaxPeriodEndDt><ReturnTypeCd>990</ReturnTypeCd>"
        f"<TaxPeriodBeginDt>{esc(filing.get('tax_period_begin') or '')}</TaxPeriodBeginDt>"
        f"<Filer><EIN>{esc(filing['ein'])}</EIN><BusinessName>"
        f"<BusinessNameLine1Txt>{esc(filing.get('organization_name') or '')}"
        f"</BusinessNameLine1Txt></BusinessName><USAddress><StateAbbreviationCd>{esc(filing.get('state') or '')}"
        "</StateAbbreviationCd></USAddress></Filer>"
        f"<TaxYr>{int(filing['tax_year'])}</TaxYr></ReturnHeader>"
        f'<ReturnData documentCnt="1"><IRS990>{body}</IRS990></ReturnData></Return>'
    )
    return xml.encode("utf-8")


def iter_archive_payloads(archive_path: str | os.PathLike[str]) -> Iterable[tuple[str, bytes]]:
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.filename.lower().endswith(".xml") and not _member_is_unsafe(info):
                yield info.filename, _read_member(archive, info, DEFAULT_MAX_MEMBER_BYTES)
