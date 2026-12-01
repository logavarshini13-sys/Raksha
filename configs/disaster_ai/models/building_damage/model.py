"""DISASTER-X Model 2: Pre/Post Building Damage Assessment (Siamese Feature-Diff Classifier)."""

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

DAMAGE_CLASSES = ["no_damage", "minor_damage", "major_damage", "destroyed"]


class BuildingDamageModel:
    """Siamese pre-disaster vs post-disaster building damage severity classifier."""

    MODEL_NAME = "building_damage"

    def __init__(self, artifact_manager: ModelArtifactManager | None = None) -> None:
        self.artifacts = artifact_manager or ModelArtifactManager()

    @staticmethod
    def extract_siamese_diff_features(pre_rgb: np.ndarray, post_rgb: np.ndarray) -> np.ndarray:
        """Compute structural, edge, spectral, and correlation deltas between pre & post imagery."""
        pre_resized = cv2.resize(pre_rgb.astype(np.float32) / 255.0, (128, 128))
        post_resized = cv2.resize(post_rgb.astype(np.float32) / 255.0, (128, 128))

        abs_diff = np.abs(post_resized - pre_resized)
        pre_gray = cv2.cvtColor((pre_resized * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        post_gray = cv2.cvtColor((post_resized * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

        pre_edges = cv2.Canny(pre_gray.astype(np.uint8), 50, 150) / 255.0
        post_edges = cv2.Canny(post_gray.astype(np.uint8), 50, 150) / 255.0
        edge_delta = np.abs(post_edges - pre_edges)

        corr = float(np.corrcoef(pre_gray.flatten(), post_gray.flatten())[0, 1]) if np.std(pre_gray) > 1e-5 and np.std(post_gray) > 1e-5 else 0.0
        if np.isnan(corr):
            corr = 0.0

        return np.array(
            [
                float(np.mean(abs_diff)),
                float(np.std(abs_diff)),
                float(np.percentile(abs_diff, 90)),
                float(np.mean(post_resized - pre_resized, axis=(0, 1))[0]),
                float(np.mean(post_resized - pre_resized, axis=(0, 1))[1]),
                float(np.mean(post_resized - pre_resized, axis=(0, 1))[2]),
                float(np.mean(pre_edges)),
                float(np.mean(post_edges)),
                float(np.mean(edge_delta)),
                corr,
            ],
            dtype=np.float32,
        )

    def train(
        self,
        train_pairs: list[tuple[np.ndarray, np.ndarray]],
        train_labels: list[str],
        val_pairs: list[tuple[np.ndarray, np.ndarray]],
        val_labels: list[str],
        version: str = "v1.0.0",
        dataset_scope: str = "international_training_xbd_bright",
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train pre/post building damage classifier and evaluate on held-out validation pairs."""
        x_train = np.vstack([self.extract_siamese_diff_features(pre, post) for pre, post in train_pairs])
        x_val = np.vstack([self.extract_siamese_diff_features(pre, post) for pre, post in val_pairs])

        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        clf.fit(x_train, train_labels)
        preds = clf.predict(x_val).tolist()

        metrics = compute_classification_metrics(val_labels, preds, labels=DAMAGE_CLASSES)
        saved = self.artifacts.save_checkpoint(
            self.MODEL_NAME,
            version,
            clf,
            metadata={"dataset_scope": dataset_scope, "metrics": metrics, "classes": DAMAGE_CLASSES},
        )
        eval_paths = save_evaluation_artifacts(
            model_name=self.MODEL_NAME,
            model_version=version,
            dataset_scope=dataset_scope,
            metrics=metrics,
            limitation_note=(
                "Trained/evaluated on provided pre-post building pairs. International datasets "
                "(xBD/BRIGHT) must not be presented as Chennai-specific ground-truth damage labels."
            ),
        )
        return {"model": self.MODEL_NAME, "version": version, "metrics": metrics, **saved, **eval_paths}

    def predict(self, pre_rgb: np.ndarray, post_rgb: np.ndarray) -> dict[str, Any]:
        """Classify structural damage between pre- and post-disaster building imagery."""
        clf, manifest = self.artifacts.load_latest(self.MODEL_NAME)
        feat = self.extract_siamese_diff_features(pre_rgb, post_rgb).reshape(1, -1)
        pred_label = str(clf.predict(feat)[0])
        probs = clf.predict_proba(feat)[0]
        classes = list(clf.classes_)
        confidence = float(np.max(probs))
        return {
            "model_version": manifest["version"],
            "damage_class": pred_label,
            "confidence": round(confidence, 4),
            "class_probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
        }
