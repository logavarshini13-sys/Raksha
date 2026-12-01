"""DISASTER-X Model 4: Disaster Scene Image Classification Model."""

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

SCENE_CLASSES = ["flood", "building_damage", "road_damage", "normal_urban"]


class DisasterImageClassifier:
    """Multi-class disaster image classifier using spectral + gradient descriptors."""

    MODEL_NAME = "image_classification"

    def __init__(self, artifact_manager: ModelArtifactManager | None = None) -> None:
        self.artifacts = artifact_manager or ModelArtifactManager()

    @staticmethod
    def extract_image_features(image_rgb: np.ndarray) -> np.ndarray:
        """Compute RGB/HSV moments, colour histograms, and edge density vector."""
        resized = cv2.resize(image_rgb, (128, 128))
        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

        rgb_mean = np.mean(resized, axis=(0, 1)) / 255.0
        rgb_std = np.std(resized, axis=(0, 1)) / 255.0
        hsv_mean = np.mean(hsv, axis=(0, 1)) / 255.0
        edges = cv2.Canny(gray, 50, 150) / 255.0

        h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
        h_hist = h_hist / max(float(np.sum(h_hist)), 1.0)
        return np.concatenate([rgb_mean, rgb_std, hsv_mean, [float(np.mean(edges))], h_hist]).astype(
            np.float32
        )

    def train(
        self,
        train_images: list[np.ndarray],
        train_labels: list[str],
        val_images: list[np.ndarray],
        val_labels: list[str],
        version: str = "v1.0.0",
        dataset_scope: str = "mixed_disaster_benchmarks",
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train disaster image classifier and emit accuracy, F1, and confusion matrix."""
        x_train = np.vstack([self.extract_image_features(im) for im in train_images])
        x_val = np.vstack([self.extract_image_features(im) for im in val_images])

        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        clf.fit(x_train, train_labels)
        preds = clf.predict(x_val).tolist()

        metrics = compute_classification_metrics(val_labels, preds, labels=SCENE_CLASSES)
        saved = self.artifacts.save_checkpoint(
            self.MODEL_NAME,
            version,
            clf,
            metadata={"dataset_scope": dataset_scope, "metrics": metrics, "classes": SCENE_CLASSES},
        )
        eval_paths = save_evaluation_artifacts(
            model_name=self.MODEL_NAME,
            model_version=version,
            dataset_scope=dataset_scope,
            metrics=metrics,
            limitation_note=(
                "Scene classifier distinguishes broad visual disaster categories; it does not "
                "replace dedicated structural damage or pixel-level flood segmentation models."
            ),
        )
        return {"model": self.MODEL_NAME, "version": version, "metrics": metrics, **saved, **eval_paths}

    def predict(self, image_rgb: np.ndarray) -> dict[str, Any]:
        """Classify a single RGB image using trained checkpoint."""
        clf, manifest = self.artifacts.load_latest(self.MODEL_NAME)
        feat = self.extract_image_features(image_rgb).reshape(1, -1)
        label = str(clf.predict(feat)[0])
        probs = clf.predict_proba(feat)[0]
        return {
            "model_version": manifest["version"],
            "predicted_class": label,
            "confidence": round(float(np.max(probs)), 4),
            "class_probabilities": {
                cls: round(float(p), 4) for cls, p in zip(clf.classes_, probs)
            },
        }
