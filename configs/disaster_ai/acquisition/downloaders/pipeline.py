"""Automated dataset acquisition pipeline with size-approval gate, archive extraction, and provenance logging."""

from __future__ import annotations

import hashlib
import json
import tarfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from disaster_ai.acquisition.source_registry.catalog import (
    VERIFIED_SOURCE_CATALOG,
    DatasetCatalogEntry,
)

APPROVAL_THRESHOLD_MB = 50.0


class DownloadApprovalRequiredError(RuntimeError):
    """Raised when a dataset exceeds the local threshold and lacks explicit approval."""

    def __init__(self, dataset_id: str, estimated_size_mb: float, message: str) -> None:
        self.dataset_id = dataset_id
        self.estimated_size_mb = estimated_size_mb
        super().__init__(message)


class DatasetAcquisitionPipeline:
    """Discover, validate accessibility, download, extract, checksum, and log datasets."""

    def __init__(
        self,
        raw_dir: Path = Path("disaster_ai/datasets/raw"),
        logs_dir: Path = Path("disaster_ai/acquisition/acquisition_logs"),
    ) -> None:
        self.raw_dir = raw_dir
        self.logs_dir = logs_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def history_file(self) -> Path:
        return self.logs_dir / "acquisition_history.jsonl"

    def estimate_storage_requirements(self, dataset_ids: list[str]) -> dict[str, Any]:
        """Estimate disk & compute requirements before downloading datasets."""
        items = []
        total_download_mb = 0.0
        for did in dataset_ids:
            entry = VERIFIED_SOURCE_CATALOG.get(did)
            if entry is None:
                raise KeyError(f"Unknown dataset_id: {did}")
            total_download_mb += entry.estimated_size_mb
            items.append(
                {
                    "dataset_id": entry.dataset_id,
                    "scope_tier": entry.scope_tier,
                    "estimated_size_mb": entry.estimated_size_mb,
                    "requires_approval": entry.estimated_size_mb > APPROVAL_THRESHOLD_MB
                    or entry.requires_approval,
                }
            )
        return {
            "datasets": items,
            "estimated_download_mb": round(total_download_mb, 2),
            "estimated_extracted_plus_processed_mb": round(total_download_mb * 2.2, 2),
            "approval_threshold_mb": APPROVAL_THRESHOLD_MB,
        }

    def check_url_accessibility(self, url: str, timeout: float = 15.0) -> dict[str, Any]:
        """Verify HTTP accessibility and remote Content-Length without downloading payload."""
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.head(url)
            if resp.status_code == 405:
                resp = client.get(url, headers={"Range": "bytes=0-0"})
            content_len = resp.headers.get("content-length")
            size_mb = round(int(content_len) / (1024 * 1024), 3) if content_len and content_len.isdigit() else None
            return {
                "url": url,
                "accessible": 200 <= resp.status_code < 400,
                "http_status": resp.status_code,
                "content_length_mb": size_mb,
                "content_type": resp.headers.get("content-type"),
            }

    def _safe_extract_zip(self, archive_path: Path, dest_dir: Path) -> list[str]:
        extracted: list[str] = []
        dest_resolved = dest_dir.resolve()
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (dest_resolved / member.filename).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise ValueError(f"Unsafe zip path detected: {member.filename}")
            zf.extractall(dest_resolved)
            extracted = zf.namelist()
        return extracted

    def _safe_extract_tar(self, archive_path: Path, dest_dir: Path) -> list[str]:
        extracted: list[str] = []
        dest_resolved = dest_dir.resolve()
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                target = (dest_resolved / member.name).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise ValueError(f"Unsafe tar path detected: {member.name}")
            tf.extractall(dest_resolved)
            extracted = [m.name for m in tf.getmembers()]
        return extracted

    def acquire_http_dataset(
        self,
        dataset_id: str,
        filename: str | None = None,
        approved: bool = False,
        timeout: float = 30.0,
    ) -> DatasetCatalogEntry:
        """Download, checksum, extract (if archive), validate, and log a catalogued dataset."""
        entry = VERIFIED_SOURCE_CATALOG.get(dataset_id)
        if entry is None:
            raise KeyError(f"Dataset '{dataset_id}' not found in registry.")
        if entry.download_status == "CREDENTIALS_REQUIRED":
            raise PermissionError(
                f"Dataset '{dataset_id}' requires external credentials ({entry.notes})."
            )
        if (entry.estimated_size_mb > APPROVAL_THRESHOLD_MB or entry.requires_approval) and not approved:
            raise DownloadApprovalRequiredError(
                dataset_id=dataset_id,
                estimated_size_mb=entry.estimated_size_mb,
                message=(
                    f"Dataset '{dataset_id}' is estimated at {entry.estimated_size_mb} MB "
                    f"(above {APPROVAL_THRESHOLD_MB} MB threshold). Explicit approval required."
                ),
            )

        dataset_dir = self.raw_dir / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        resolved_name = filename or Path(entry.official_url.split("?")[0]).name or f"{dataset_id}.dat"
        out_path = dataset_dir / resolved_name

        sha256 = hashlib.sha256()
        total_bytes = 0
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            with client.stream("GET", entry.official_url) as resp:
                resp.raise_for_status()
                with out_path.open("wb") as handle:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        handle.write(chunk)
                        sha256.update(chunk)
                        total_bytes += len(chunk)

        if total_bytes == 0:
            out_path.unlink(missing_ok=True)
            raise ValueError(f"Downloaded empty payload for '{dataset_id}'.")

        extracted_files: list[str] = []
        suffix = out_path.suffix.lower()
        if suffix == ".zip":
            extracted_files = self._safe_extract_zip(out_path, dataset_dir / "extracted")
        elif suffix in {".gz", ".tgz", ".tar"} or out_path.name.endswith(".tar.gz"):
            extracted_files = self._safe_extract_tar(out_path, dataset_dir / "extracted")

        updated = entry.model_copy(
            update={
                "download_date": datetime.now(UTC).isoformat(),
                "download_status": "EXTRACTED" if extracted_files else "VALIDATED",
                "local_path": str(out_path),
                "sha256": sha256.hexdigest(),
                "estimated_size_mb": round(total_bytes / (1024 * 1024), 4),
            }
        )
        self._append_history(updated, extracted_count=len(extracted_files))
        return updated

    def acquire_overpass_geojson(
        self,
        dataset_id: str,
        overpass_query: str,
        output_filename: str = "chennai_osm.json",
        timeout: float = 45.0,
    ) -> DatasetCatalogEntry:
        """Fetch real OpenStreetMap geospatial data via Overpass API and validate JSON."""
        entry = VERIFIED_SOURCE_CATALOG.get(dataset_id)
        if entry is None:
            raise KeyError(f"Dataset '{dataset_id}' not found in registry.")

        dataset_dir = self.raw_dir / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        out_path = dataset_dir / output_filename

        endpoints = [
            entry.official_url,
            "https://lz4.overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter",
        ]
        last_exc: Exception | None = None
        payload = None
        with httpx.Client(
            timeout=timeout,
            headers={
                "User-Agent": "DISASTER-X-Chennai-Research/0.1",
                "Accept": "application/json",
            },
        ) as client:
            for url in endpoints:
                try:
                    resp = client.post(url, data={"data": overpass_query})
                    resp.raise_for_status()
                    payload = resp.json()
                    break
                except Exception as exc:
                    last_exc = exc
        if payload is None:
            raise RuntimeError(f"All Overpass endpoints failed: {last_exc}")

        elements = payload.get("elements", [])
        raw_bytes = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        out_path.write_bytes(raw_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()

        updated = entry.model_copy(
            update={
                "download_date": datetime.now(UTC).isoformat(),
                "download_status": "VALIDATED",
                "local_path": str(out_path),
                "sha256": digest,
                "estimated_size_mb": round(len(raw_bytes) / (1024 * 1024), 4),
                "notes": f"{entry.notes} Retrieved {len(elements)} OSM elements.",
            }
        )
        self._append_history(updated, extra={"osm_elements": len(elements)})
        return updated

    def _append_history(
        self,
        entry: DatasetCatalogEntry,
        extracted_count: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        record = {
            **entry.model_dump(),
            "extracted_files": extracted_count,
            **(extra or {}),
        }
        with self.history_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    def read_history(self) -> list[dict[str, Any]]:
        """Return recorded acquisition history entries."""
        if not self.history_file.exists():
            return []
        records = []
        with self.history_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
