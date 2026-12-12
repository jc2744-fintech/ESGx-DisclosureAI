"""Cached, hashed access to the ProPublica Nonprofit Explorer API v2 (no key required).

Raw JSON responses are cached on disk *before* normalization, and every fetch records URL,
retrieval time, SHA-256, byte count and cache path, so normalized tables can always be
traced back to the exact bytes received.
"""

from __future__ import annotations

import calendar
import json
import os
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from . import __version__
from .schema import FILING_COLUMNS, normalize_ein, validate_filings
from .utils import atomic_write_bytes, sha256_bytes, utc_now_iso, write_json

PROPUBLICA_ORG_URL = "https://projects.propublica.org/nonprofits/api/v2/organizations/{ein}.json"
PROPUBLICA_PAGE_URL = "https://projects.propublica.org/nonprofits/organizations/{ein}"
USER_AGENT = f"taxguard-xai/{__version__} (research)"
DEFAULT_MAX_BYTES = 20 * 1024 * 1024

#: ProPublica ``filings_with_data`` field -> canonical filings column.
PROPUBLICA_FIELD_MAP = {
    "totrevenue": "total_revenue",
    "totfuncexpns": "total_expenses",
    "totassetsend": "total_assets",
    "totliabend": "total_liabilities",
    "totnetassetend": "net_assets",
    "netassetsend": "net_assets",
    "totcntrbgfts": "contributions",
    "totprgmrevnue": "program_service_revenue",
    "invstmntinc": "investment_income",
    "compnsatncurrofcr": "officer_compensation",
    "othrsalwages": "other_salaries",
}
_FORM_CODES = {0: "990", 1: "990EZ", 2: "990PF"}


@dataclass(frozen=True)
class FetchMetadata:
    url: str
    retrieved_at: str
    sha256: str
    bytes: int
    cache_path: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fetch_json(
    url: str,
    *,
    cache_path: str | os.PathLike[str] | None = None,
    refresh: bool = False,
    timeout: float = 30.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[Any, FetchMetadata]:
    """GET a JSON document with a size limit, caching the raw bytes when ``cache_path`` is set."""
    if urlparse(url).scheme not in {"https", "http"}:
        raise ValueError(f"only http(s) URLs are supported: {url}")
    cache = Path(cache_path) if cache_path else None
    if cache is not None and cache.exists() and not refresh:
        payload = cache.read_bytes()
        return json.loads(payload), FetchMetadata(
            url, utc_now_iso(), sha256_bytes(payload), len(payload), str(cache), "cache_hit"
        )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        declared = int(response.headers.get("Content-Length") or 0)
        if declared > max_bytes:
            raise ValueError(f"declared size {declared} exceeds {max_bytes} bytes")
        payload = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError(f"response exceeded {max_bytes} bytes")
    document = json.loads(payload)
    if cache is not None:
        atomic_write_bytes(cache, payload)
    return document, FetchMetadata(
        url, utc_now_iso(), sha256_bytes(payload), len(payload), str(cache) if cache else "", "downloaded"
    )


def _period_end(tax_prd: Any) -> str:
    text = str(tax_prd or "").strip()
    if len(text) != 6 or not text.isdigit():
        return ""
    year, month = int(text[:4]), int(text[4:])
    if not 1 <= month <= 12:
        return ""
    return f"{year:04d}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"


def propublica_payload_to_filings(payload: dict[str, Any]) -> pd.DataFrame:
    """Normalize one organization response into canonical filings rows (one per tax year)."""
    organization = payload.get("organization") or {}
    ein = normalize_ein(organization.get("ein"))
    rows: list[dict[str, Any]] = []
    for item in payload.get("filings_with_data") or []:
        item_ein = normalize_ein(item.get("ein")) or ein
        year = item.get("tax_prd_yr")
        if year in (None, ""):
            continue
        row: dict[str, Any] = {column: None for column in FILING_COLUMNS}
        form_code = item.get("formtype")
        row.update(
            {
                "filing_id": f"{item_ein}-{int(year)}",
                "ein": item_ein,
                "tax_year": int(year),
                "organization_name": organization.get("name") or "",
                "filing_type": _FORM_CODES.get(int(form_code), str(form_code)) if form_code is not None else "",
                "tax_period_end": _period_end(item.get("tax_prd")),
                "state": organization.get("state") or "",
                "country": "US",
                "source_url": PROPUBLICA_PAGE_URL.format(ein=item_ein),
                "source_file": item.get("pdf_url") or "",
                "parser_version": f"propublica-v2-{__version__}",
                "ntee_code": organization.get("ntee_code") or "",
                "_tax_prd": str(item.get("tax_prd") or ""),
            }
        )
        for source, target in PROPUBLICA_FIELD_MAP.items():
            if source in item and item[source] is not None and row.get(target) is None:
                row[target] = item[source]
        rows.append(row)
    frame = pd.DataFrame(rows, columns=[*FILING_COLUMNS, "_tax_prd"])
    frame = frame.sort_values(["filing_id", "_tax_prd"]).drop_duplicates("filing_id", keep="last")
    return validate_filings(frame.drop(columns="_tax_prd"))


def fetch_propublica_organizations(
    eins: list[str],
    output_dir: str | os.PathLike[str],
    *,
    refresh: bool = False,
    pause_seconds: float = 1.0,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Fetch, cache and normalize several organizations; write ``filings.csv`` and a manifest."""
    directory = Path(output_dir)
    raw = directory / "raw" / "propublica"
    raw.mkdir(parents=True, exist_ok=True)
    frames, fetches, errors = [], [], []
    for position, value in enumerate(eins):
        ein = normalize_ein(value)
        url = PROPUBLICA_ORG_URL.format(ein=ein)
        status = "error"
        try:
            payload, metadata = fetch_json(url, cache_path=raw / f"{ein}.json", refresh=refresh, timeout=timeout)
            frames.append(propublica_payload_to_filings(payload))
            fetches.append(metadata.to_dict())
            status = metadata.status
        except (OSError, ValueError) as error:
            errors.append({"ein": ein, "url": url, "error": str(error)})
        if status != "cache_hit" and pause_seconds > 0 and position < len(eins) - 1:
            time.sleep(pause_seconds)  # be polite to the public API
    filings = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FILING_COLUMNS)
    filings_path = directory / "filings.csv"
    filings.to_csv(filings_path, index=False)
    manifest = {
        "source": "ProPublica Nonprofit Explorer API v2",
        "created_at": utc_now_iso(),
        "organizations_requested": len(eins),
        "rows": len(filings),
        "fetches": fetches,
        "errors": errors,
        "filings_path": str(filings_path),
        "note": "Verify values against the original IRS filing before consequential use.",
    }
    write_json(directory / "fetch_manifest.json", manifest)
    return manifest
