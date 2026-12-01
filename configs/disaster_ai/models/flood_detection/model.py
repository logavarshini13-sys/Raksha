"""DISASTER-X Model 1: Flood Detection Segmentation Model (SAR + Optical Baseline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from disaster_ai.evaluation.metrics.evaluator import (
    compute_segmentation_metrics,
    save_evaluation_artifacts,
)
from disaster_ai.models.base import ModelArtifactManager


class FloodDetectionModel:
    """Pixel-level flood extent segmentation using SAR backscatter & optical water features."""

    MODEL_NAME = "flood_detection"

    def __init__(self, artifact_manager: ModelArtifactManager | None = None) -> None:
        self.artifacts = artifact_manager or ModelArtifactManager()

    @staticmethod
    def extract_pixel_features(image_stack: np.ndarray) -> np.ndarray:
        """Convert (H, W, C) raster into per-pixel feature matrix (H*W, F) including local context."""
        if image_stack.ndim == 2:
            image_stack = image_stack[:, :, None]
        h, w, c = image_stack.shape
        arr = image_stack.astype(np.float32)

        features = [arr.reshape(-1, c)]
        # Add 5x5 local mean and local std for spatial neighborhood context
        for ch in range(c):
            band = arr[:, :, ch]
            mean_5 = cv2.blur(band, (5, 5))
            sq_5 = cv2.blur(band * band, (5, 5))
            std_5 = np.sqrt(np.maximum(sq_5 - mean_5 * mean_5, 0.0))
            features.append(mean_5.reshape(-1, 1))
            features.append(std_5.reshape(-1, 1))
        return np.hstack(features)

    def train(
        self,
        train_rasters: list[np.ndarray],
        train_masks: list[np.ndarray],
        val_rasters: list[np.ndarray],
        val_masks: list[np.ndarray],
        version: str = "v1.0.0",
        dataset_scope: str = "unspecified",
        n_estimators: int = 80,
        max_depth: int = 12,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train flood segmentation model and evaluate on held-out validation rasters."""
        x_train = np.vstack([self.extract_pixel_features(r) for r in train_rasters])
        y_train = np.concatenate([(m.flatten() > 0).astype(np.uint8) for m in train_masks])

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(x_train, y_train)

        y_val_true = np.concatenate([(m.flatten() > 0).astype(np.uint8) for m in val_rasters])
        x_val = np.vstack([self.extract_pixel_features(r) for r in val_rasters])
        y_val_pred = clf.predict(x_val)

        metrics = compute_segmentation_metrics(y_val_true, y_val_pred)
        saved = self.artifacts.save_checkpoint(
            self.MODEL_NAME,
            version,
            clf,
            metadata={
                "dataset_scope": dataset_scope,
                "metrics": metrics,
                "hyperparameters": {"n_estimators": n_estimators, "max_depth": max_depth},
            },
        )
        eval_paths = save_evaluation_artifacts(
            model_name=self.MODEL_NAME,
            model_version=version,
            dataset_scope=dataset_scope,
            metrics=metrics,
            limitation_note=(
                "Validation metrics reflect the provided dataset split only; Chennai-specific "
                "pixel-level ground-truth flood masks remain limited until field/Sentinel validation."
            ),
        )
        return {"model": self.MODEL_NAME, "version": version, "metrics": metrics, **saved, **eval_paths}

    def predict(self, raster: np.ndarray) -> dict[str, Any]:
        """Predict binary flood mask and confidence probabilities using saved checkpoint."""
        clf, manifest = self.artifacts.load_latest(self.MODEL_NAME)
        h, w = raster.shape[:2]
        feats = self.extract_pixel_features(raster)
        preds = clf.predict(feats).reshape(h, w).astype(np.uint8)
        probs = clf.predict_proba(feats)[:, -1].reshape(h, w) if hasattr(clf, "predict_proba") else preds.astype(float)
        flood_fraction = float(np.mean(preds))
        return {
            "model_version": manifest["version"],
            "flood_pixel_fraction": round(flood_fraction, 4),
            "mean_confidence": round(float(np.mean(np.maximum(probs, 1.0 - probs))), 4),
            "mask": preds,
        }
