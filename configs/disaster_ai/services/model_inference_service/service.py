"""Inference & evaluation listing service for Phase 3 AI/ML models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from disaster_ai.models.building_damage.model import BuildingDamageModel
from disaster_ai.models.flood_detection.model import FloodDetectionModel
from disaster_ai.models.image_classification.model import DisasterImageClassifier
from disaster_ai.models.road_damage.model import RoadDamageModel


class ModelInferenceService:
    """Serves predictions strictly from real trained checkpoints and real evaluation logs."""

    def __init__(self, eval_metrics_dir: Path = Path("disaster_ai/evaluation/metrics")) -> None:
        self.eval_metrics_dir = eval_metrics_dir
        self.flood_model = FloodDetectionModel()
        self.building_model = BuildingDamageModel()
        self.road_model = RoadDamageModel()
        self.scene_model = DisasterImageClassifier()

    @staticmethod
    def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image payload.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def predict_flood(self, image_bytes: bytes) -> dict[str, Any]:
        rgb = self.decode_image_bytes(image_bytes)
        result = self.flood_model.predict(rgb.astype(np.float32) / 255.0)
        return {
            "model_version": result["model_version"],
            "flood_pixel_fraction": result["flood_pixel_fraction"],
            "mean_confidence": result["mean_confidence"],
            "mask_shape": list(result["mask"].shape),
        }

    def predict_building_damage(self, pre_bytes: bytes, post_bytes: bytes) -> dict[str, Any]:
        pre_rgb = self.decode_image_bytes(pre_bytes)
        post_rgb = self.decode_image_bytes(post_bytes)
        return self.building_model.predict(pre_rgb, post_rgb)

    def predict_road_damage(self, image_bytes: bytes) -> dict[str, Any]:
        rgb = self.decode_image_bytes(image_bytes)
        return self.road_model.detect_in_image(rgb)

    def classify_scene(self, image_bytes: bytes) -> dict[str, Any]:
        rgb = self.decode_image_bytes(image_bytes)
        return self.scene_model.predict(rgb)

    def list_evaluations(self) -> list[dict[str, Any]]:
        """Return only real persisted evaluation JSON files (never fabricated metrics)."""
        if not self.eval_metrics_dir.is_dir():
            return []
        results = []
        for path in sorted(self.eval_metrics_dir.glob("*.json")):
            results.append(json.loads(path.read_text(encoding="utf-8")))
        return results
