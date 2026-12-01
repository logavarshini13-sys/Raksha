"""Real evaluation metrics and visual SVG/HTML report generator (never mocked)."""

from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_segmentation_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary flood segmentation IoU, Dice, Precision, and Recall."""
    yt = (y_true.flatten() > 0).astype(np.uint8)
    yp = (y_pred.flatten() > 0).astype(np.uint8)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    iou = tp / max(tp + fp + fn, 1)
    dice = (2 * tp) / max(2 * tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "iou": round(float(iou), 4),
        "dice_coefficient": round(float(dice), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
    }


def compute_classification_metrics(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    """Compute multi-class accuracy, precision, recall, F1, and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "labels": labels,
        "confusion_matrix": cm,
    }


def _bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_detection_metrics(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute class-aware precision, recall, F1, and mAP@IoU for bounding-box detections."""
    if not gt_boxes and not pred_boxes:
        return {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "mAP_50": 1.0}
    if not gt_boxes or not pred_boxes:
        return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "mAP_50": 0.0}

    sorted_preds = sorted(pred_boxes, key=lambda b: float(b.get("confidence", 0.0)), reverse=True)
    matched_gt: set[int] = set()
    tp_flags: list[int] = []

    for pred in sorted_preds:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt or gt["label"] != pred["label"]:
                continue
            iou = _bbox_iou(pred["bbox"], gt["bbox"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            matched_gt.add(best_idx)
            tp_flags.append(1)
        else:
            tp_flags.append(0)

    tp = sum(tp_flags)
    fp = len(sorted_preds) - tp
    fn = len(gt_boxes) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-9)

    # Interpolated AP approximation across ranked predictions
    precisions = []
    recalls = []
    cum_tp = 0
    for rank, flag in enumerate(tp_flags, start=1):
        cum_tp += flag
        precisions.append(cum_tp / rank)
        recalls.append(cum_tp / max(len(gt_boxes), 1))
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precisions, recalls):
        ap += p * max(0.0, r - prev_r)
        prev_r = r

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "mAP_50": round(float(ap), 4),
    }


def save_evaluation_artifacts(
    model_name: str,
    model_version: str,
    dataset_scope: str,
    metrics: dict[str, Any],
    limitation_note: str,
    eval_root: Path = Path("disaster_ai/evaluation"),
    report_root: Path = Path("disaster_ai/reports/model_evaluation_report"),
) -> dict[str, str]:
    """Persist structured JSON metrics and visual HTML+SVG evaluation report."""
    metrics_dir = eval_root / "metrics"
    cm_dir = eval_root / "confusion_matrices"
    viz_dir = eval_root / "visualizations"
    for d in (metrics_dir, cm_dir, viz_dir, report_root):
        d.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_name": model_name,
        "model_version": model_version,
        "dataset_scope": dataset_scope,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "metrics": metrics,
        "chennai_ground_truth_limitation": limitation_note,
    }

    metrics_path = metrics_dir / f"{model_name}_{model_version}.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if "confusion_matrix" in metrics and "labels" in metrics:
        cm_path = cm_dir / f"{model_name}_{model_version}_cm.json"
        cm_path.write_text(
            json.dumps({"labels": metrics["labels"], "matrix": metrics["confusion_matrix"]}, indent=2),
            encoding="utf-8",
        )

    # Generate lightweight inline SVG bar chart for numeric scalar metrics
    scalar_items = [(k, v) for k, v in metrics.items() if isinstance(v, (int, float))]
    bars_svg = []
    for idx, (k, v) in enumerate(scalar_items):
        y = 20 + idx * 34
        width = max(4, min(260, int(float(v) * 260)))
        bars_svg.append(
            f'<text x="10" y="{y + 15}" font-size="12" fill="#0F1E36">{html.escape(k)}</text>'
            f'<rect x="160" y="{y}" width="{width}" height="20" fill="#E85D04" rx="3"/>'
            f'<text x="{168 + width}" y="{y + 15}" font-size="12" fill="#0F1E36">{v:.4f}</text>'
        )
    svg_height = max(60, 30 + len(scalar_items) * 34)
    html_report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(model_name)} Evaluation</title></head>
<body style="font-family:sans-serif;max-width:820px;margin:24px auto;color:#0F1E36;">
<h1>{html.escape(model_name)} ({html.escape(model_version)}) Evaluation Report</h1>
<p><strong>Dataset Scope:</strong> {html.escape(dataset_scope)}</p>
<p><strong>Evaluated At:</strong> {html.escape(payload['evaluated_at'])}</p>
<p><strong>Limitation Note:</strong> {html.escape(limitation_note)}</p>
<svg width="520" height="{svg_height}" xmlns="http://www.w3.org/2000/svg">{''.join(bars_svg)}</svg>
<pre>{html.escape(json.dumps(metrics, indent=2))}</pre>
</body></html>"""
    html_path = report_root / f"{model_name}_{model_version}_report.html"
    html_path.write_text(html_report, encoding="utf-8")

    return {"metrics_json": str(metrics_path), "visual_report_html": str(html_path)}
