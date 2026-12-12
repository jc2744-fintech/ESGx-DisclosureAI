"""Dataset fingerprints, run manifests, and artifact integrity checks."""

from __future__ import annotations

import hashlib
import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .utils import read_json, sha256_file, utc_now_iso, write_json


def dataframe_fingerprint(frame: pd.DataFrame | None) -> str:
    """SHA-256 fingerprint that is independent of row order and column order."""
    if frame is None:
        frame = pd.DataFrame()
    ordered = frame.reindex(sorted(frame.columns, key=str), axis=1)
    digest = hashlib.sha256()
    digest.update(("|".join(map(str, ordered.columns))).encode("utf-8"))
    digest.update(f"rows={len(ordered)}".encode())
    if len(ordered):
        canonical = ordered.astype(str)
        row_hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(dtype=np.uint64)
        digest.update(np.sort(row_hashes).tobytes())
    return digest.hexdigest()


@dataclass
class DatasetManifest:
    dataset_name: str
    created_at: str
    package_version: str
    parser_version: str
    rows: dict[str, int]
    fingerprints: dict[str, str]
    tax_years: list[int] = field(default_factory=list)
    organizations: int = 0
    sources: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        return write_json(path, self.to_dict())


def build_dataset_manifest(
    *,
    dataset_name: str,
    filings: pd.DataFrame,
    relations: pd.DataFrame | None = None,
    officers: pd.DataFrame | None = None,
    parser_version: str = "",
    sources: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> DatasetManifest:
    tables = {"filings": filings, "relations": relations, "officers": officers}
    years = sorted({int(year) for year in filings["tax_year"].dropna().unique()}) if "tax_year" in filings else []
    return DatasetManifest(
        dataset_name=dataset_name,
        created_at=utc_now_iso(),
        package_version=__version__,
        parser_version=parser_version,
        rows={name: 0 if table is None else len(table) for name, table in tables.items()},
        fingerprints={name: dataframe_fingerprint(table) for name, table in tables.items()},
        tax_years=years,
        organizations=int(filings["ein"].nunique()) if "ein" in filings else 0,
        sources=list(sources or []),
        extra=dict(extra or {}),
    )


def environment_snapshot() -> dict[str, str]:
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "form990_xai": __version__,
    }


def artifact_manifest_path(path: str | Path) -> Path:
    target = Path(path)
    return target.with_name(target.name + ".manifest.json")


def write_artifact_manifest(path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    """Write ``<artifact>.manifest.json`` containing a SHA-256 checksum of the artifact."""
    target = Path(path)
    manifest = {
        "artifact": target.name,
        "sha256": sha256_file(target),
        "bytes": target.stat().st_size,
        "created_at": utc_now_iso(),
        "package_version": __version__,
        "metadata": metadata or {},
    }
    return write_json(artifact_manifest_path(target), manifest)


def verify_artifact_manifest(path: str | Path) -> dict[str, Any]:
    """Verify an artifact against its adjacent manifest; raise ``ValueError`` on mismatch."""
    target = Path(path)
    manifest_path = artifact_manifest_path(target)
    if not manifest_path.exists():
        raise ValueError(f"missing integrity manifest {manifest_path.name}; refusing to load {target.name}")
    manifest = read_json(manifest_path)
    actual = sha256_file(target)
    if actual != manifest.get("sha256"):
        raise ValueError(f"checksum mismatch for {target.name}: expected {manifest.get('sha256')}, found {actual}")
    return manifest
