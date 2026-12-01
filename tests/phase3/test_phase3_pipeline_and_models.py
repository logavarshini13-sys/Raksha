"""Comprehensive Phase 3 tests: dataset acquisition, Chennai geo filtering, NavIC, preprocessing, AI/ML, and API."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from httpx import AsyncClient
from PIL import Image

from disaster_ai.acquisition.downloaders.pipeline import (
    DatasetAcquisitionPipeline,
    DownloadApprovalRequiredError,
)
from disaster_ai.acquisition.source_registry.catalog import list_catalog
from disaster_ai.evaluation.metrics.evaluator import compute_detection_metrics
from disaster_ai.models.base import ModelArtifactManager, ModelNotTrainedError
from disaster_ai.models.building_damage.model import BuildingDamageModel
from disaster_ai.models.flood_detection.model import FloodDetectionModel
from disaster_ai.models.image_classification.model import DisasterImageClassifier
from disaster_ai.models.road_damage.model import RoadDamageModel
from disaster_ai.preprocessing.geospatial.chennai_filter import (
    ChennaiBoundaryFilter,
    area_sq_km_wgs84,
)
from disaster_ai.preprocessing.geospatial.navic_gnss import (
    CameraExtrinsics,
    CameraIntrinsics,
    evaluate_gcp_accuracy,
    inspect_rinex_header,
    parse_nmea_log,
    project_pixel_to_ground,
    synchronize_gnss_to_timestamp,
)
from disaster_ai.preprocessing.image_processing.pipeline import (
    leakage_free_group_split,
    preprocess_and_save_image,
    validate_and_clean_images,
)
from disaster_ai.preprocessing.satellite.processors import (
    compare_pre_post_flood,
    compute_ndvi,
    compute_ndwi,
    compute_sar_water_mask,
    sentinel1_lee_speckle_filter,
    sentinel1_linear_to_db,
    sentinel2_scale_reflectance,
)


def _nmea_with_checksum(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def test_catalog_separates_chennai_and_international_and_enforces_size_approval(tmp_path: Path) -> None:
    chennai_items = list_catalog(scope_tier="CHENNAI_SPECIFIC")
    intl_items = list_catalog(scope_tier="INTERNATIONAL_TRAINING")
    assert any(d.dataset_id == "chennai_gcc_zones" for d in chennai_items)
    assert any(d.dataset_id == "intl_xbd_xview2" for d in intl_items)

    pipeline = DatasetAcquisitionPipeline(raw_dir=tmp_path / "raw", logs_dir=tmp_path / "logs")
    est = pipeline.estimate_storage_requirements(["intl_xbd_xview2", "intl_bright_multimodal"])
    assert est["estimated_download_mb"] >= 16000.0

    with pytest.raises(DownloadApprovalRequiredError):
        pipeline.acquire_http_dataset("intl_xbd_xview2", approved=False)


def test_chennai_acquired_zones_and_wards_geofilter() -> None:
    zones_path = Path("disaster_ai/datasets/raw/chennai_gcc_zones/Zones.geojson")
    wards_path = Path("disaster_ai/datasets/raw/chennai_gcc_wards/Wards.geojson")
    assert zones_path.is_file(), "Zones.geojson should be acquired in Phase 3."
    assert wards_path.is_file(), "Wards.geojson should be acquired in Phase 3."

    flt = ChennaiBoundaryFilter(zones_geojson_path=zones_path, wards_geojson_path=wards_path)
    assert flt.authoritative_polygon_loaded is True
    assert len(flt.zones) == 16
    assert len(flt.wards) == 201
    assert flt.city_polygon is not None
    assert 350.0 < area_sq_km_wgs84(flt.city_polygon) < 550.0

    # Central Chennai / Teynampet inside; Bengaluru outside
    assert flt.contains_point(13.0418, 80.2341)["inside"] is True
    assert flt.contains_point(13.0418, 80.2341, zone="TEYNAMPET")["inside"] is True
    assert flt.contains_point(12.9716, 77.5946)["inside"] is False

    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Chennai Pt"},
                "geometry": {"type": "Point", "coordinates": [80.2565, 13.0067]},
            },
            {
                "type": "Feature",
                "properties": {"name": "Outside Pt"},
                "geometry": {"type": "Point", "coordinates": [77.5946, 12.9716]},
            },
        ],
    }
    clipped = flt.filter_geojson_features(fc)
    assert clipped["filter_metadata"]["kept_count"] == 1
    assert clipped["filter_metadata"]["excluded_outside_boundary"] == 1


def test_navic_nmea_rinex_timesync_and_camera_georef() -> None:
    navic_gsv = _nmea_with_checksum("GIGSV,1,1,04,02,45,120,42,03,50,180,44,05,60,210,41,07,55,240,43")
    navic_gga = _nmea_with_checksum("GNGGA,060000.00,1304.9620,N,08016.2420,E,1,10,0.9,87.0,M,-88.0,M,,")
    navic_gga_2 = _nmea_with_checksum("GNGGA,060010.00,1305.0160,N,08016.2420,E,1,10,0.9,87.0,M,-88.0,M,,")
    gps_only_gga = _nmea_with_checksum("GPGGA,060020.00,1305.0500,N,08016.2420,E,1,07,1.4,87.0,M,-88.0,M,,")

    fixes = parse_nmea_log("\n".join([navic_gsv, navic_gga, navic_gga_2]))
    assert len(fixes) == 2
    assert fixes[0].constellation_source == "MULTI_GNSS_WITH_NAVIC"
    assert "I02" in fixes[0].navic_prns

    gps_fixes = parse_nmea_log(gps_only_gga)
    assert gps_fixes[0].constellation_source == "GPS_FALLBACK"
    assert gps_fixes[0].navic_prns == []

    synced = synchronize_gnss_to_timestamp(fixes, datetime(2026, 1, 1, 6, 0, 5, tzinfo=UTC))
    assert fixes[0].latitude < synced.latitude < fixes[1].latitude

    rinex_hdr = "\n".join(
        [
            "     3.04           OBSERVATION DATA    M: MIXED            RINEX VERSION / TYPE",
            "I    4 C5I L5I D5I S5I                                      SYS / # / OBS TYPES",
            "                                                            END OF HEADER",
        ]
    )
    rinex_info = inspect_rinex_header(rinex_hdr)
    assert rinex_info["supports_navic_irnss"] is True

    intrinsics = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0, image_width=1000, image_height=1000)
    extrinsics = CameraExtrinsics(roll_deg=0.0, pitch_deg=-90.0, yaw_deg=0.0)
    # Off-nadir pixel (+100px right of center) at 80m AGL must NOT equal UAV nadir coordinates
    projected = project_pixel_to_ground(
        pixel_x=600.0,
        pixel_y=500.0,
        gnss_fix=synced,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        ground_elevation_m=7.0,
    )
    assert projected.longitude > synced.longitude
    assert projected.positioning_source == "MULTI_GNSS_WITH_NAVIC"

    eval_res = evaluate_gcp_accuracy(
        [(projected.latitude, projected.longitude)],
        [(projected.latitude, projected.longitude)],
    )
    assert eval_res["meets_10m_target"] is True
    assert eval_res["mean_positional_error_m"] == 0.0


def test_satellite_sar_ndwi_ndvi_and_flood_diff() -> None:
    sar_linear = np.full((32, 32), 0.2, dtype=np.float32)
    sar_linear[8:24, 8:24] = 0.005  # Calm open floodwater low backscatter
    db = sentinel1_linear_to_db(sar_linear)
    filtered = sentinel1_lee_speckle_filter(db)
    post_mask = compute_sar_water_mask(filtered, threshold_db=-16.0)
    pre_mask = np.zeros_like(post_mask)

    diff = compare_pre_post_flood(pre_mask, post_mask, pixel_area_sq_m=100.0)
    assert diff["new_flood_pixels"] > 100
    assert diff["new_flood_area_sq_km"] > 0.0

    green = sentinel2_scale_reflectance(np.full((16, 16), 3000, dtype=np.uint16))
    nir = sentinel2_scale_reflectance(np.full((16, 16), 800, dtype=np.uint16))
    red = sentinel2_scale_reflectance(np.full((16, 16), 400, dtype=np.uint16))
    assert float(np.mean(compute_ndwi(green, nir))) > 0.4
    assert float(np.mean(compute_ndvi(nir, red))) > 0.2


def test_image_cleaning_dedup_and_leakage_free_split(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    records = []
    for idx, (ev, loc, lbl, color) in enumerate(
        [
            ("ev1", "loc1", "flood", (20, 40, 200)),
            ("ev2", "loc2", "building_damage", (180, 60, 50)),
            ("ev3", "loc3", "road_damage", (90, 90, 90)),
            ("ev4", "loc4", "normal_urban", (40, 160, 60)),
            ("ev5", "loc5", "flood", (15, 70, 220)),
        ]
    ):
        p = raw_dir / f"img_{idx}.png"
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :] = color
        arr[idx * 4 : idx * 4 + 8, :] = (255 - color[0], 10, 10)
        Image.fromarray(arr).save(p)
        records.append({"path": str(p), "label": lbl, "event_id": ev, "location_id": loc})

    # Add an exact duplicate and a corrupt file
    dup = raw_dir / "dup.png"
    dup.write_bytes((raw_dir / "img_0.png").read_bytes())
    corrupt = raw_dir / "corrupt.png"
    corrupt.write_bytes(b"not-an-image")
    records.append({"path": str(dup), "label": "flood", "event_id": "ev9", "location_id": "loc9"})
    records.append({"path": str(corrupt), "label": "flood", "event_id": "ev10", "location_id": "loc10"})

    cleaned = validate_and_clean_images(records, {"flood", "building_damage", "road_damage", "normal_urban"})
    assert cleaned["valid_count"] == 5
    assert cleaned["rejected_count"] == 2

    out_img = preprocess_and_save_image(Path(records[0]["path"]), tmp_path / "processed" / "p0.png", (64, 64))
    assert out_img.shape == (64, 64, 3)

    splits = leakage_free_group_split(cleaned["valid_records"], output_root=tmp_path / "splits")
    train_groups = {f"{r.event_id}::{r.location_id}" for r in splits["training"]}
    val_groups = {f"{r.event_id}::{r.location_id}" for r in splits["validation"]}
    test_groups = {f"{r.event_id}::{r.location_id}" for r in splits["testing"]}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_all_four_models_train_evaluate_checkpoint_and_infer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    mgr = ModelArtifactManager(checkpoints_root=tmp_path / "checkpoints")

    # Guard: untrained model refuses inference
    flood_model = FloodDetectionModel(artifact_manager=mgr)
    with pytest.raises(ModelNotTrainedError):
        flood_model.predict(np.zeros((16, 16, 3), dtype=np.float32))

    # 1. Flood Detection
    r_water = np.zeros((24, 24, 3), dtype=np.float32)
    r_water[6:18, 6:18] = [0.1, 0.3, 0.9]
    m_water = np.zeros((24, 24), dtype=np.uint8)
    m_water[6:18, 6:18] = 1
    flood_res = flood_model.train([r_water], [m_water], [r_water], [m_water], dataset_scope="unit_test_fixture")
    assert flood_res["metrics"]["iou"] > 0.8
    assert Path(flood_res["visual_report_html"]).is_file()
    assert flood_model.predict(r_water)["flood_pixel_fraction"] > 0.1

    # 2. Building Damage
    b_model = BuildingDamageModel(artifact_manager=mgr)
    pre = np.full((64, 64, 3), 180, dtype=np.uint8)
    post_same = pre.copy()
    post_destroyed = np.full((64, 64, 3), 40, dtype=np.uint8)
    post_destroyed[10:50, 10:50] = 220
    b_res = b_model.train(
        [(pre, post_same), (pre, post_destroyed), (pre, post_same), (pre, post_destroyed)],
        ["no_damage", "destroyed", "no_damage", "destroyed"],
        [(pre, post_same), (pre, post_destroyed)],
        ["no_damage", "destroyed"],
        dataset_scope="unit_test_fixture",
    )
    assert "f1_score" in b_res["metrics"]
    assert b_model.predict(pre, post_destroyed)["damage_class"] in {"destroyed", "no_damage"}

    # 3. Road Damage
    r_model = RoadDamageModel(artifact_manager=mgr)
    intact_patch = np.full((64, 64, 3), 120, dtype=np.uint8)
    pothole_patch = np.full((64, 64, 3), 120, dtype=np.uint8)
    pothole_patch[16:48, 16:48] = 20
    r_res = r_model.train(
        [intact_patch, pothole_patch, intact_patch, pothole_patch],
        ["intact", "D40_pothole", "intact", "D40_pothole"],
        [intact_patch, pothole_patch],
        ["intact", "D40_pothole"],
        dataset_scope="unit_test_fixture",
    )
    assert "precision" in r_res["metrics"]
    assert "detections" in r_model.detect_in_image(pothole_patch)

    # 4. Disaster Image Classification
    c_model = DisasterImageClassifier(artifact_manager=mgr)
    flood_img = np.full((64, 64, 3), (30, 80, 200), dtype=np.uint8)
    urban_img = np.full((64, 64, 3), (120, 140, 110), dtype=np.uint8)
    c_res = c_model.train(
        [flood_img, urban_img, flood_img, urban_img],
        ["flood", "normal_urban", "flood", "normal_urban"],
        [flood_img, urban_img],
        ["flood", "normal_urban"],
        dataset_scope="unit_test_fixture",
    )
    assert "confusion_matrix" in c_res["metrics"]
    assert c_model.predict(flood_img)["predicted_class"] in {"flood", "normal_urban"}

    # Detection mAP helper
    det_metrics = compute_detection_metrics(
        [{"label": "D40_pothole", "bbox": [10, 10, 50, 50]}],
        [{"label": "D40_pothole", "bbox": [12, 12, 48, 48], "confidence": 0.9}],
    )
    assert det_metrics["mAP_50"] == 1.0


async def test_phase3_api_endpoints(api_client: AsyncClient) -> None:
    cat = await api_client.get("/api/v1/datasets/catalog?scope_tier=CHENNAI_SPECIFIC")
    assert cat.status_code == 200
    assert cat.json()["count"] >= 3

    est = await api_client.post(
        "/api/v1/datasets/storage-estimate",
        json={"dataset_ids": ["intl_xbd_xview2", "intl_rdd2022"]},
    )
    assert est.status_code == 200
    assert est.json()["estimated_download_mb"] == 14000.0

    # Register ANALYST and verify approval gate + NavIC NMEA + untrained model 503
    await api_client.post(
        "/api/v1/auth/register",
        json={"username": "p3_analyst", "password": "Phase3StrongPassword!", "role": "ANALYST"},
    )
    token = (
        await api_client.post(
            "/api/v1/auth/login",
            data={"username": "p3_analyst", "password": "Phase3StrongPassword!"},
        )
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    blocked_dl = await api_client.post(
        "/api/v1/datasets/acquire",
        headers=headers,
        json={"dataset_id": "intl_xbd_xview2", "approved_large_download": False},
    )
    assert blocked_dl.status_code == 409

    nmea = _nmea_with_checksum("GIGGA,071500.00,1304.9620,N,08016.2420,E,1,08,1.1,50.0,M,-88.0,M,,")
    navic_resp = await api_client.post(
        "/api/v1/preprocessing/navic/parse-nmea",
        headers=headers,
        json={"nmea_log": nmea},
    )
    assert navic_resp.status_code == 200
    assert navic_resp.json()["positioning_source_breakdown"] == {"NAVIC_ONLY": 1}

    audit_resp = await api_client.post(
        "/api/v1/preprocessing/chennai-audit",
        headers=headers,
        json={"zone": "TEYNAMPET"},
    )
    assert audit_resp.status_code == 200
    assert audit_resp.json()["authoritative_polygon_loaded"] is True

    eval_resp = await api_client.get("/api/v1/ai/evaluations")
    assert eval_resp.status_code == 200
    assert eval_resp.json()["count"] == 0

    # Untrained AI inference must return 503 rather than fake predictions
    img_path = Path("disaster_ai/datasets/raw")  # check upload bytes only
    assert img_path.exists()
    from io import BytesIO

    buf = BytesIO()
    Image.new("RGB", (32, 32), color=(0, 100, 200)).save(buf, format="PNG")
    untrained_resp = await api_client.post(
        "/api/v1/ai/flood-detect",
        headers=headers,
        files={"file": ("sample.png", buf.getvalue(), "image/png")},
    )
    assert untrained_resp.status_code == 503
    assert untrained_resp.json()["detail"]["error"] == "model_not_trained"
