"""Shared checkpointing, versioning, and ModelNotTrainedError guard."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is requested for a model without a real trained checkpoint."""

    def __init__(self, model_name: str, checkpoint_dir: Path) -> None:
        self.model_name = model_name
        self.checkpoint_dir = checkpoint_dir
        super().__init__(
            f"Model '{model_name}' has no trained checkpoint in '{checkpoint_dir}'. "
            "Train and evaluate the model on an approved dataset before running inference."
        )


class ModelArtifactManager:
    """Manage versioned model checkpoints and training manifests."""

    def __init__(self, checkpoints_root: Path = Path("disaster_ai/training/checkpoints")) -> None:
        self.checkpoints_root = checkpoints_root
        self.checkpoints_root.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model_name: str,
        version: str,
        estimator: Any,
        metadata: dict[str, Any],
    ) -> dict[str, str]:
        model_dir = self.checkpoints_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = model_dir / f"{model_name}_{version}.joblib"
        manifest_path = model_dir / "latest.json"

        joblib.dump(estimator, artifact_path)
        sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

        manifest = {
            "model_name": model_name,
            "version": version,
            "artifact_path": str(artifact_path),
            "sha256": sha256,
            "saved_at": datetime.now(UTC).isoformat(),
            **metadata,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {"artifact_path": str(artifact_path), "manifest_path": str(manifest_path), "sha256": sha256}

    def load_latest(self, model_name: str) -> tuple[Any, dict[str, Any]]:
        manifest_path = self.checkpoints_root / model_name / "latest.json"
        if not manifest_path.is_file():
            raise ModelNotTrainedError(model_name, self.checkpoints_root / model_name)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifact_path = Path(manifest["artifact_path"])
        if not artifact_path.is_file():
            raise ModelNotTrainedError(model_name, self.checkpoints_root / model_name)
        return joblib.load(artifact_path), manifest
