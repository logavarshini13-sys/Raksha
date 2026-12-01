"""Memory-safe streaming UAV video frame extractor with NavIC/GNSS timestamp sync."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from disaster_ai.preprocessing.geospatial.navic_gnss import (
    GNSSFix,
    synchronize_gnss_to_timestamp,
)


def stream_video_frames(
    video_path: Path,
    sample_every_n_frames: int = 15,
    start_utc: datetime | None = None,
    gnss_fixes: list[GNSSFix] | None = None,
) -> Iterator[dict[str, object]]:
    """Stream video frames sequentially without loading the entire video into memory."""
    if not video_path.is_file():
        raise FileNotFoundError(f"UAV video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open UAV video stream: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % sample_every_n_frames == 0:
                ts_ms = int(round((frame_idx / fps) * 1000.0))
                frame_rgb: np.ndarray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                synced_fix = None
                if start_utc is not None and gnss_fixes:
                    frame_utc = start_utc.astimezone(UTC) + timedelta(milliseconds=ts_ms)
                    synced_fix = synchronize_gnss_to_timestamp(gnss_fixes, frame_utc)
                yield {
                    "frame_index": frame_idx,
                    "video_timestamp_ms": ts_ms,
                    "shape": frame_rgb.shape,
                    "image_rgb": frame_rgb,
                    "gnss_fix": synced_fix,
                }
            frame_idx += 1
    finally:
        cap.release()
