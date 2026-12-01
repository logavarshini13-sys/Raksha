"""ISRO NavIC (IRNSS) & Multi-GNSS positioning, time-sync, and camera-to-ground georeferencing."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from pyproj import Transformer

PositioningSource = Literal[
    "NAVIC_ONLY",
    "MULTI_GNSS_WITH_NAVIC",
    "GPS_FALLBACK",
    "UNAVAILABLE",
]

_WGS84_TO_UTM44N = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True)
_UTM44N_TO_WGS84 = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True)


class GNSSFix(BaseModel):
    """Parsed GNSS/NavIC position fix preserving raw provenance."""

    utc_timestamp: datetime
    latitude: float
    longitude: float
    altitude_m: float
    fix_quality: int = 0
    hdop: float = Field(default=2.0, gt=0.0)
    satellites_used: int = 0
    constellation_source: PositioningSource
    navic_prns: list[str] = Field(default_factory=list)
    raw_sentence: str


def _nmea_deg_to_decimal(coord: str, hemi: str) -> float:
    if not coord or "." not in coord:
        raise ValueError(f"Invalid NMEA coordinate: {coord}")
    dot_idx = coord.index(".")
    deg_digits = dot_idx - 2
    degrees = float(coord[:deg_digits])
    minutes = float(coord[deg_digits:])
    val = degrees + minutes / 60.0
    if hemi in {"S", "W"}:
        val = -val
    return val


def _verify_nmea_checksum(sentence: str) -> bool:
    if "*" not in sentence:
        return True
    body, cksum_hex = sentence.lstrip("$!").split("*", maxsplit=1)
    computed = 0
    for ch in body:
        computed ^= ord(ch)
    try:
        return computed == int(cksum_hex.strip()[:2], 16)
    except ValueError:
        return False


def parse_nmea_log(nmea_text: str, reference_date: str = "2026-01-01") -> list[GNSSFix]:
    """Parse NMEA-0183 v4.10+ logs distinguishing ISRO NavIC (GI/GN + PRN/GSV) from GPS fallback."""
    fixes: list[GNSSFix] = []
    seen_navic_prns: set[str] = set()
    active_date = datetime.strptime(reference_date, "%Y-%m-%d").date()

    for raw_line in nmea_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("$") or not _verify_nmea_checksum(line):
            continue
        body = line.split("*", maxsplit=1)[0]
        parts = body.split(",")
        talker = parts[0][1:3].upper()
        sentence_type = parts[0][3:].upper()

        if sentence_type == "RMC" and len(parts) >= 10 and parts[9]:
            try:
                active_date = datetime.strptime(parts[9], "%d%m%y").date()
            except ValueError:
                pass

        if sentence_type == "GSV" and talker in {"GI", "IR"}:
            # NavIC / IRNSS satellite in view PRNs (fields 4, 8, 12, 16)
            for idx in range(4, min(len(parts), 20), 4):
                if parts[idx]:
                    seen_navic_prns.add(f"I{parts[idx]}")

        if sentence_type == "GSA" and talker in {"GI", "IR"}:
            for idx in range(3, min(len(parts), 15)):
                if parts[idx]:
                    seen_navic_prns.add(f"I{parts[idx]}")

        if sentence_type == "GGA" and len(parts) >= 10:
            if not parts[1] or not parts[2] or not parts[4]:
                continue
            hh, mm, ss = int(parts[1][0:2]), int(parts[1][2:4]), float(parts[1][4:])
            sec_int = int(ss)
            micro = int(round((ss - sec_int) * 1_000_000))
            ts = datetime(
                active_date.year,
                active_date.month,
                active_date.day,
                hh,
                mm,
                sec_int,
                micro,
                tzinfo=UTC,
            )
            lat = _nmea_deg_to_decimal(parts[2], parts[3])
            lon = _nmea_deg_to_decimal(parts[4], parts[5])
            fix_q = int(parts[6]) if parts[6] else 0
            sats = int(parts[7]) if parts[7] else 0
            hdop = float(parts[8]) if parts[8] else 2.0
            alt = float(parts[9]) if parts[9] else 0.0

            if talker in {"GI", "IR"}:
                source: PositioningSource = "NAVIC_ONLY"
            elif talker == "GN" and seen_navic_prns:
                source = "MULTI_GNSS_WITH_NAVIC"
            else:
                source = "GPS_FALLBACK"

            fixes.append(
                GNSSFix(
                    utc_timestamp=ts,
                    latitude=lat,
                    longitude=lon,
                    altitude_m=alt,
                    fix_quality=fix_q,
                    hdop=max(hdop, 0.1),
                    satellites_used=sats,
                    constellation_source=source,
                    navic_prns=sorted(seen_navic_prns) if source != "GPS_FALLBACK" else [],
                    raw_sentence=line,
                )
            )
    return fixes


def inspect_rinex_header(rinex_text: str) -> dict[str, object]:
    """Inspect RINEX 3.x+ observation/navigation header for NavIC ('I' constellation) support."""
    version = None
    constellations: set[str] = set()
    has_navic = False

    for line in rinex_text.splitlines():
        if "RINEX VERSION / TYPE" in line:
            version = line[:9].strip()
        if "SYS / # / OBS TYPES" in line:
            sys_char = line[0].strip()
            if sys_char:
                constellations.add(sys_char)
                if sys_char == "I":
                    has_navic = True
        if "END OF HEADER" in line:
            break

    return {
        "rinex_version": version,
        "constellations": sorted(constellations),
        "supports_navic_irnss": has_navic,
        "note": "NavIC uses constellation code 'I' (L5 1176.45 MHz / S 2492.028 MHz / L1).",
    }


def synchronize_gnss_to_timestamp(fixes: list[GNSSFix], target_utc: datetime) -> GNSSFix:
    """Linearly interpolate UAV GNSS trajectory to exact camera shutter UTC timestamp."""
    if not fixes:
        raise ValueError("No GNSS fixes available for timestamp synchronization.")
    ordered = sorted(fixes, key=lambda f: f.utc_timestamp)
    t_target = target_utc.timestamp()
    t_first = ordered[0].utc_timestamp.timestamp()
    t_last = ordered[-1].utc_timestamp.timestamp()

    if t_target <= t_first:
        return ordered[0]
    if t_target >= t_last:
        return ordered[-1]

    for left, right in zip(ordered, ordered[1:]):
        tl = left.utc_timestamp.timestamp()
        tr = right.utc_timestamp.timestamp()
        if tl <= t_target <= tr:
            alpha = 0.0 if tr == tl else (t_target - tl) / (tr - tl)
            source = left.constellation_source
            if source != right.constellation_source:
                if "NAVIC" in source or "NAVIC" in right.constellation_source:
                    source = "MULTI_GNSS_WITH_NAVIC"
            return GNSSFix(
                utc_timestamp=target_utc,
                latitude=left.latitude + alpha * (right.latitude - left.latitude),
                longitude=left.longitude + alpha * (right.longitude - left.longitude),
                altitude_m=left.altitude_m + alpha * (right.altitude_m - left.altitude_m),
                fix_quality=min(left.fix_quality, right.fix_quality),
                hdop=max(left.hdop, right.hdop),
                satellites_used=min(left.satellites_used, right.satellites_used),
                constellation_source=source,
                navic_prns=sorted(set(left.navic_prns) | set(right.navic_prns)),
                raw_sentence=f"INTERPOLATED({left.raw_sentence} -> {right.raw_sentence})",
            )
    return ordered[-1]


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsic parameters."""

    fx: float = Field(gt=0.0)
    fy: float = Field(gt=0.0)
    cx: float
    cy: float
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)


class CameraExtrinsics(BaseModel):
    """Camera orientation angles in degrees (ENU convention: yaw clockwise from North)."""

    roll_deg: float = 0.0
    pitch_deg: float = -90.0  # -90 = nadir looking straight down
    yaw_deg: float = 0.0


class GeoreferencedPoint(BaseModel):
    """Georeferenced ground coordinate with explicit positioning source and uncertainty."""

    latitude: float
    longitude: float
    utm_easting: float
    utm_northing: float
    positional_uncertainty_m: float
    positioning_source: PositioningSource
    navic_prns: list[str]


def project_pixel_to_ground(
    pixel_x: float,
    pixel_y: float,
    gnss_fix: GNSSFix,
    intrinsics: CameraIntrinsics,
    extrinsics: CameraExtrinsics,
    ground_elevation_m: float = 7.0,
    gnss_base_sigma_m: float = 3.5,
    imu_sigma_deg: float = 1.0,
) -> GeoreferencedPoint:
    """Project an image pixel onto ground elevation using pinhole camera ray-plane geometry."""
    agl_m = gnss_fix.altitude_m - ground_elevation_m
    if agl_m <= 1.0:
        raise ValueError(
            f"UAV altitude ({gnss_fix.altitude_m}m) must exceed ground elevation ({ground_elevation_m}m) by >1m."
        )

    # Normalised camera coordinates: x right, y down, z forward (optical axis)
    x_cam = (pixel_x - intrinsics.cx) / intrinsics.fx
    y_cam = (pixel_y - intrinsics.cy) / intrinsics.fy
    ray_cam = np.array([x_cam, y_cam, 1.0], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)

    # At nadir (pitch = -90 deg, yaw = 0, roll = 0), camera +Z points straight down (-Up),
    # camera +X points East, camera +Y points South (-North).
    pitch_offset = math.radians(extrinsics.pitch_deg + 90.0)
    roll = math.radians(extrinsics.roll_deg)
    yaw = math.radians(extrinsics.yaw_deg)

    # Convert camera vector to nadir-aligned local frame (East, North, Up)
    ray_local = np.array([ray_cam[0], -ray_cam[1], -ray_cam[2]], dtype=float)

    # Apply pitch tilt around East axis, roll around North axis, yaw clockwise around Up
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(pitch_offset), -math.sin(pitch_offset)],
        [0.0, math.sin(pitch_offset), math.cos(pitch_offset)],
    ])
    ry = np.array([
        [math.cos(roll), 0.0, math.sin(roll)],
        [0.0, 1.0, 0.0],
        [-math.sin(roll), 0.0, math.cos(roll)],
    ])
    rz = np.array([
        [math.cos(yaw), math.sin(yaw), 0.0],
        [-math.sin(yaw), math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    ray_enu = rz @ ry @ rx @ ray_local

    if ray_enu[2] >= -1e-4:
        raise ValueError("Camera ray points above the horizon; cannot intersect ground plane.")

    scale = -agl_m / ray_enu[2]
    d_east = float(ray_enu[0] * scale)
    d_north = float(ray_enu[1] * scale)

    uav_e, uav_n = _WGS84_TO_UTM44N.transform(gnss_fix.longitude, gnss_fix.latitude)
    ground_e = uav_e + d_east
    ground_n = uav_n + d_north
    ground_lon, ground_lat = _UTM44N_TO_WGS84.transform(ground_e, ground_n)

    # First-order error propagation combining GNSS HDOP & IMU angular uncertainty
    gnss_err = gnss_base_sigma_m * gnss_fix.hdop
    imu_err = agl_m * math.tan(math.radians(imu_sigma_deg))
    total_uncertainty = math.sqrt(gnss_err**2 + imu_err**2)

    return GeoreferencedPoint(
        latitude=float(ground_lat),
        longitude=float(ground_lon),
        utm_easting=float(ground_e),
        utm_northing=float(ground_n),
        positional_uncertainty_m=round(total_uncertainty, 3),
        positioning_source=gnss_fix.constellation_source,
        navic_prns=gnss_fix.navic_prns,
    )


def evaluate_gcp_accuracy(
    predicted_coords: list[tuple[float, float]],
    ground_truth_coords: list[tuple[float, float]],
    target_mean_error_m: float = 10.0,
) -> dict[str, object]:
    """Evaluate georeferencing positional error in metres against independent Ground Control Points."""
    if not predicted_coords or len(predicted_coords) != len(ground_truth_coords):
        raise ValueError("Predicted and ground-truth coordinate lists must be non-empty and equal length.")

    errors_m = []
    for (plat, plon), (tlat, tlon) in zip(predicted_coords, ground_truth_coords):
        pe, pn = _WGS84_TO_UTM44N.transform(plon, plat)
        te, tn = _WGS84_TO_UTM44N.transform(tlon, tlat)
        errors_m.append(math.hypot(pe - te, pn - tn))

    arr = np.array(errors_m, dtype=float)
    mean_err = float(np.mean(arr))
    rmse = float(np.sqrt(np.mean(arr**2)))
    max_err = float(np.max(arr))

    return {
        "gcp_count": len(errors_m),
        "mean_positional_error_m": round(mean_err, 3),
        "rmse_m": round(rmse, 3),
        "max_error_m": round(max_err, 3),
        "target_m": target_mean_error_m,
        "meets_10m_target": mean_err <= target_mean_error_m,
    }
