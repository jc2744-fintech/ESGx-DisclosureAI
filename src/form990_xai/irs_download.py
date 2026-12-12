"""Discovery, bounded download, and safe extraction of official IRS TEOS Form 990 XML archives.

Only HTTPS URLs on ``apps.irs.gov`` / ``www.irs.gov`` are accepted. Downloads stream to a
``.part`` file under a byte ceiling, are hashed while streaming, ZIP-verified, and recorded
in an adjacent JSON manifest. Extraction rejects absolute paths, ``..`` traversal, symlinks,
and enforces an uncompressed-size ceiling that does not trust ZIP headers.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from . import __version__
from .utils import utc_now_iso, write_json

IRS_DOWNLOAD_PAGE = "https://www.irs.gov/charities-non-profits/form-990-series-downloads"
ARCHIVE_HOST = "apps.irs.gov"
ALLOWED_HOSTS = {"apps.irs.gov", "www.irs.gov"}
USER_AGENT = f"taxguard-xai/{__version__} (research; +https://github.com/taxguard-xai)"
DEFAULT_MAX_DOWNLOAD_BYTES = 8 * 1024**3
DEFAULT_MAX_UNCOMPRESSED_BYTES = 40 * 1024**3
_HREF = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


@dataclass(frozen=True)
class ArchiveRef:
    year: int
    period: str
    url: str
    filename: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def archive_url(year: int, period: str) -> str:
    return f"https://{ARCHIVE_HOST}/pub/epostcard/990/xml/{year}/{year}_TEOS_XML_{period}.zip"


def index_csv_url(year: int) -> str:
    return f"https://{ARCHIVE_HOST}/pub/epostcard/990/xml/{year}/index_{year}.csv"


def _check_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"refusing non-IRS or non-HTTPS URL: {url}")


def discover_archive_urls_from_html(html: str, year: int, base_url: str = IRS_DOWNLOAD_PAGE) -> list[ArchiveRef]:
    """Extract official ``{year}_TEOS_XML_{period}.zip`` links hosted on apps.irs.gov."""
    pattern = re.compile(rf"^/pub/epostcard/990/xml/{year}/{year}_TEOS_XML_([0-9]{{2}}[A-Z]?)\.zip$", re.IGNORECASE)
    found: dict[str, ArchiveRef] = {}
    for href in _HREF.findall(html):
        url = urljoin(base_url, href.strip())
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != ARCHIVE_HOST:
            continue
        match = pattern.match(parsed.path)
        if not match:
            continue
        period = match.group(1).upper()
        found[period] = ArchiveRef(year=year, period=period, url=url, filename=Path(parsed.path).name)
    return [found[key] for key in sorted(found)]


def _fetch_text(url: str, *, timeout: float = 30.0, max_bytes: int = 5 * 1024**2) -> str:
    _check_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError(f"response from {url} exceeded {max_bytes} bytes")
    return payload.decode("utf-8", errors="replace")


def discover_archives(year: int, *, timeout: float = 30.0) -> list[ArchiveRef]:
    """Fetch the official IRS download page and list the archives published for ``year``."""
    return discover_archive_urls_from_html(_fetch_text(IRS_DOWNLOAD_PAGE, timeout=timeout), year)


def download_archive(
    url: str,
    output_dir: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    expected_sha256: str | None = None,
    timeout: float = 60.0,
    verify_zip: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream ``url`` to ``output_dir`` with a byte ceiling; return the download manifest."""
    _check_url(url)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / Path(urlparse(url).path).name
    manifest_path = target.with_name(target.name + ".download.json")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} already exists; pass overwrite=True to replace it")
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    written = 0
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, "wb") as handle:
            declared = int(response.headers.get("Content-Length") or 0)
            if declared and declared > max_bytes:
                raise ValueError(f"declared size {declared} exceeds limit {max_bytes}")
            while chunk := response.read(1 << 20):
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(f"download exceeded limit of {max_bytes} bytes")
                digest.update(chunk)
                handle.write(chunk)
        sha256 = digest.hexdigest()
        if expected_sha256 and sha256 != expected_sha256.lower():
            raise ValueError(f"checksum mismatch: expected {expected_sha256}, got {sha256}")
        if verify_zip:
            with zipfile.ZipFile(partial) as archive:
                bad = archive.testzip()
                if bad is not None:
                    raise ValueError(f"corrupt ZIP member {bad}")
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    manifest = {
        "url": url,
        "path": str(target),
        "bytes": written,
        "sha256": sha256,
        "retrieved_at": utc_now_iso(),
        "verified_zip": verify_zip,
        "package_version": __version__,
    }
    write_json(manifest_path, manifest)
    return manifest


def safe_extract_zip(
    archive_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    max_members: int = 2_000_000,
    max_ratio: float = 200.0,
) -> list[Path]:
    """Extract a ZIP defensively (traversal, symlinks, zip bombs). Returns extracted paths."""
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        if len(members) > max_members:
            raise ValueError(f"archive has {len(members)} members; limit is {max_members}")
        declared_total = 0
        for info in members:
            name = info.filename.replace("\\", "/")
            parts = [part for part in name.split("/") if part]
            target = (destination / Path(*parts)).resolve() if parts else destination
            is_symlink = (info.external_attr >> 16) & 0o170000 == 0o120000
            if (
                name.startswith("/")
                or ".." in parts
                or ":" in (parts[0] if parts else "")
                or is_symlink
                or destination not in target.parents
            ):
                raise ValueError(f"unsafe archive member {info.filename!r}")
            if info.compress_size and info.file_size / max(info.compress_size, 1) > max_ratio:
                raise ValueError(f"suspicious compression ratio for {info.filename!r}")
            declared_total += info.file_size
        if declared_total > max_uncompressed_bytes:
            raise ValueError(
                f"archive exceeds the uncompressed-size limit ({declared_total} > {max_uncompressed_bytes})"
            )
        actual_total = 0
        for info in members:
            parts = [part for part in info.filename.replace("\\", "/").split("/") if part]
            target = destination / Path(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, open(target, "wb") as sink:
                while chunk := source.read(1 << 20):
                    actual_total += len(chunk)
                    if actual_total > max_uncompressed_bytes:
                        sink.close()
                        target.unlink(missing_ok=True)
                        raise ValueError("archive exceeded the uncompressed-size limit during extraction")
                    sink.write(chunk)
            extracted.append(target)
    return extracted


def copy_with_limit(source: str | os.PathLike[str], target: str | os.PathLike[str], limit: int) -> int:
    """Copy a local file while enforcing a byte ceiling (used for local mirrors)."""
    size = Path(source).stat().st_size
    if size > limit:
        raise ValueError(f"{source} is {size} bytes; limit is {limit}")
    shutil.copyfile(source, target)
    return size
