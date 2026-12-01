"""Data cleaning, deduplication, normalization, augmentation, and leakage-free splitting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from sklearn.model_selection import GroupShuffleSplit


class SampleRecord(BaseModel):
    """Cleaned image sample with location/event group key to prevent split leakage."""

    sample_id: str
    raw_path: str
    processed_path: str | None = None
    event_id: str
    location_id: str
    label: str
    width: int
    height: int
    sha256: str
    dhash: str


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute perceptual difference hash (dHash) to detect near-duplicate imagery."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def validate_and_clean_images(
    records: list[dict[str, str]],
    allowed_labels: set[str],
) -> dict[str, Any]:
    """Verify image readability, validate labels, and drop corrupted or duplicate files."""
    valid_records: list[SampleRecord] = []
    seen_sha: set[str] = set()
    seen_dhash: set[str] = set()
    rejected: list[dict[str, str]] = []

    for idx, item in enumerate(records):
        path = Path(item.get("path", ""))
        label = str(item.get("label", "")).strip()
        event_id = str(item.get("event_id", "")).strip()
        location_id = str(item.get("location_id", "")).strip()

        if not label or label not in allowed_labels:
            rejected.append({"path": str(path), "reason": f"invalid_or_missing_label:{label}"})
            continue
        if not event_id or not location_id:
            rejected.append({"path": str(path), "reason": "missing_event_or_location_id"})
            continue
        if not path.is_file():
            rejected.append({"path": str(path), "reason": "file_not_found"})
            continue

        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha in seen_sha:
            rejected.append({"path": str(path), "reason": "exact_duplicate_sha256"})
            continue

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img_loaded:
                width, height = img_loaded.size
                dhash = compute_dhash(img_loaded)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            rejected.append({"path": str(path), "reason": f"corrupted_image:{type(exc).__name__}"})
            continue

        if dhash in seen_dhash:
            rejected.append({"path": str(path), "reason": "near_duplicate_dhash"})
            continue

        seen_sha.add(sha)
        seen_dhash.add(dhash)
        valid_records.append(
            SampleRecord(
                sample_id=f"sample_{idx:06d}",
                raw_path=str(path),
                event_id=event_id,
                location_id=location_id,
                label=label,
                width=width,
                height=height,
                sha256=sha,
                dhash=dhash,
            )
        )

    return {
        "input_count": len(records),
        "valid_count": len(valid_records),
        "rejected_count": len(rejected),
        "valid_records": valid_records,
        "rejected": rejected,
    }


def preprocess_and_save_image(
    src_path: Path,
    dest_path: Path,
    target_size: tuple[int, int] = (256, 256),
    augment_flip: bool = False,
) -> np.ndarray:
    """Resize, normalize to [0, 1], optionally flip, and save cleaned copy separate from raw."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        rgb = img.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
        if augment_flip:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgb.save(dest_path)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return arr


def leakage_free_group_split(
    records: list[SampleRecord],
    output_root: Path = Path("disaster_ai/datasets"),
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, list[SampleRecord]]:
    """Split samples by (event_id, location_id) group so related scenes never leak across splits."""
    if len(records) < 3:
        raise ValueError("At least 3 distinct sample records are required for train/val/test split.")

    groups = np.array([f"{r.event_id}::{r.location_id}" for r in records])
    unique_groups = len(set(groups))
    if unique_groups < 3:
        raise ValueError(
            "At least 3 distinct (event_id, location_id) groups are required to prevent split leakage."
        )

    indices = np.arange(len(records))
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(indices, groups=groups))

    rel_val = val_size / max(1.0 - test_size, 1e-6)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state)
    tv_sub_idx, val_sub_idx = next(gss_val.split(train_val_idx, groups=groups[train_val_idx]))
    train_idx = train_val_idx[tv_sub_idx]
    val_idx = train_val_idx[val_sub_idx]

    splits = {
        "training": [records[i] for i in train_idx],
        "validation": [records[i] for i in val_idx],
        "testing": [records[i] for i in test_idx],
    }

    for split_name, items in splits.items():
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = split_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps([item.model_dump() for item in items], indent=2),
            encoding="utf-8",
        )
    return splits
