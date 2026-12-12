from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from form990_xai import irs_download
from form990_xai.irs_download import archive_url, discover_archives, download_archive
from form990_xai.public_data import fetch_json, fetch_propublica_organizations
from form990_xai.synthetic import generate_synthetic_dataset
from form990_xai.weak_supervision import apply_review_signals


class StreamingResponse:
    def __init__(self, payload: bytes, declared: int | None = None) -> None:
        self._buffer = io.BytesIO(payload)
        self.headers = {"Content-Length": str(len(payload) if declared is None else declared)}

    def __enter__(self) -> StreamingResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)


def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        handle.writestr("202512345678901234_public.xml", "<Return/>")
    return buffer.getvalue()


def test_download_archive_streams_hashes_and_verifies(tmp_path: Path) -> None:
    payload = _zip_bytes()
    url = archive_url(2026, "01A")
    with patch("urllib.request.urlopen", return_value=StreamingResponse(payload)):
        manifest = download_archive(url, tmp_path, expected_sha256=hashlib.sha256(payload).hexdigest())
    target = Path(manifest["path"])
    assert target.read_bytes() == payload
    assert manifest["sha256"] == hashlib.sha256(payload).hexdigest()
    assert json.loads((tmp_path / f"{target.name}.download.json").read_text())["bytes"] == len(payload)


def test_download_archive_enforces_limits_and_cleans_up(tmp_path: Path) -> None:
    url = archive_url(2026, "02A")
    with (
        patch("urllib.request.urlopen", return_value=StreamingResponse(_zip_bytes(), declared=0)),
        pytest.raises(ValueError, match="exceeded"),
    ):
        download_archive(url, tmp_path, max_bytes=10)
    assert not list(tmp_path.glob("*.part"))
    with (
        patch("urllib.request.urlopen", return_value=StreamingResponse(b"not a zip")),
        pytest.raises(zipfile.BadZipFile),
    ):
        download_archive(url, tmp_path)
    with (
        patch("urllib.request.urlopen", return_value=StreamingResponse(_zip_bytes())),
        pytest.raises(ValueError, match="checksum mismatch"),
    ):
        download_archive(url, tmp_path, expected_sha256="0" * 64)


def test_download_rejects_non_irs_and_plain_http(tmp_path: Path) -> None:
    for url in ("https://example.com/2026_TEOS_XML_01A.zip", "http://apps.irs.gov/pub/x.zip"):
        with pytest.raises(ValueError, match="refusing"):
            download_archive(url, tmp_path)


def test_discover_archives_parses_the_official_page() -> None:
    html = '<a href="/pub/epostcard/990/xml/2026/2026_TEOS_XML_03A.zip">x</a>'
    with patch.object(irs_download, "_fetch_text", return_value=html.replace("/pub", "https://apps.irs.gov/pub")):
        catalog = discover_archives(2026)
    assert [item.period for item in catalog] == ["03A"]


def test_fetch_json_rejects_file_urls(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        fetch_json(f"file://{tmp_path}/secret.json")


def test_fetch_propublica_organizations_writes_manifest(tmp_path: Path) -> None:
    payload = {
        "organization": {"ein": 123456789, "name": "Example", "state": "WA", "ntee_code": "B20"},
        "filings_with_data": [
            {
                "ein": 123456789,
                "tax_prd": 202306,
                "tax_prd_yr": 2023,
                "formtype": 2,
                "totrevenue": 50,
                "totfuncexpns": 40,
            }
        ],
    }
    body = json.dumps(payload).encode()
    with patch("urllib.request.urlopen", side_effect=lambda *a, **k: StreamingResponse(body)):
        manifest = fetch_propublica_organizations(["12-3456789", "98-7654321"], tmp_path, pause_seconds=0)
    assert manifest["rows"] == 2 and not manifest["errors"]
    assert (tmp_path / "raw" / "propublica" / "123456789.json").exists()
    rows = (tmp_path / "filings.csv").read_text()
    assert "990PF" in rows and "2023-06-30" in rows


def test_dawid_skene_label_model_runs_and_reports() -> None:
    filings, relations = generate_synthetic_dataset(60, (2022, 2023), 3)
    result = apply_review_signals(filings, relations, label_model="dawid_skene")
    assert result.report["label_model"]["method"] == "dawid_skene"
    assert result.labels["weak_probability"].between(0, 1).all()
    with pytest.raises(ValueError):
        apply_review_signals(filings, relations, label_model="majority")
