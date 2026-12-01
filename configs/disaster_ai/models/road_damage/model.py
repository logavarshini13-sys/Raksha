"""DISASTER-X Model 3: Road Damage Detection & Classification Model (UAV / Street-Level)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from disaster_ai.evaluation.metrics.evaluator import (
    compute_classification_metrics,
    save_evaluation_artifacts,
)
from disaster_ai.models.base import ModelArtifactManager

ROAD_DAMAGE_CLASSES = [
    "intact",
    "D00_longitudinal_crack",
    "D10_transverse_crack",
    "D20_alligator_crack",
    "D40_pothole",
    "flooded_impassable",
]


class RoadDamageModel:
    """Road structural damage and flood-impassability detector/classifier."""

    MODEL_NAME = "road_damage"

    def __init__(self, artifact_manager: ModelArtifactManager | None = None) -> None:
        self.artifacts = artifact_manager or ModelArtifactManager()

    @staticmethod
    def extract_road_patch_features(patch_rgb: np.ndarray) -> np.ndarray:
        """Extract directional Sobel, Laplacian crack sharpness, dark-blob, and water sheen descriptors."""
        resized = cv2.resize(patch_rgb, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        lap = cv2.Laplacian(gray, cv2.CV_32F)

        edges = cv2.Canny(gray, 60, 160) / 255.0
        dark_ratio = float(np.mean(gray < 65))
        return np.array(
            [
                float(np.mean(np.abs(gx))),
                float(np.mean(np.abs(gy))),
                float(np.mean(np.abs(gx)) / (np.mean(np.abs(gy)) + 1e-4)),
                float(np.var(lap)),
                float(np.mean(edges)),
                dark_ratio,
                float(np.mean(hsv[:, :, 0])),
                float(np.mean(hsv[:, :, 1])),
                float(np.mean(hsv[:, :, 2])),
            ],
            dtype=np.float32,
        )

    def train(
        self,
        train_patches: list[np.ndarray],
        train_labels: list[str],
        val_patches: list[np.ndarray],
        val_labels: list[str],
        version: str = "v1.0.0",
        dataset_scope: str = "rdd2022_and_uav",
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train road damage classifier and compute held-out precision, recall, F1."""
        x_train = np.vstack([self.extract_road_patch_features(p) for p in train_patches])
        x_val = np.vstack([self.extract_road_patch_features(p) for p in val_patches])

        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        clf.fit(x_train, train_labels)
        preds = clf.predict(x_val).tolist()

        metrics = compute_classification_metrics(val_labels, preds, labels=ROAD_DAMAGE_CLASSES)
        saved = self.artifacts.save_checkpoint(
            self.MODEL_NAME,
            version,
            clf,
            metadata={"dataset_scope": dataset_scope, "metrics": metrics, "classes": ROAD_DAMAGE_CLASSES},
        )
        eval_paths = save_evaluation_artifacts(
            model_name=self.MODEL_NAME,
            model_version=version,
            dataset_scope=dataset_scope,
            metrics=metrics,
            limitation_note=(
                "Patch-level road damage metrics reflect validation split only; Chennai UAV road "
                "imagery fine-tuning is recommended before operational deployment."
            ),
        )
        return {"model": self.MODEL_NAME, "version": version, "metrics": metrics, **saved, **eval_paths}

    def detect_in_image(self, image_rgb: np.ndarray, grid_rows: int = 2, grid_cols: int = 2) -> dict[str, Any]:
        """Scan image tiles and emit damaged road bounding boxes."""
        clf, manifest = self.artifacts.load_latest(self.MODEL_NAME)
        h, w = image_rgb.shape[:2]
        tile_h = max(h // grid_rows, 1)
        tile_w = max(w // grid_cols, 1)

        detections = []
        for r in range(grid_rows):
            for c in range(grid_cols):
                y1, y2 = r * tile_h, min((r + 1) * tile_h, h)
                x1, x2 = c * tile_w, min((c + 1) * tile_w, w)
                tile = image_rgb[y1:y2, x1:x2]
                feat = self.extract_road_patch_features(tile).reshape(1, -1)
                label = str(clf.predict(feat)[0])
                conf = float(np.max(clf.predict_proba(feat)[0]))
                if label != "intact":
                    detections.append(
                        {"label": label, "confidence": round(conf, 4), "bbox": [x1, y1, x2, y2]}
                    )

        return {
            "model_version": manifest["version"],
            "detection_count": len(detections),
            "detections": detections,
        }
