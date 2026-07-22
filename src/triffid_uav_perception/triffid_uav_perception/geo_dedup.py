"""
Approximate Ground-Position Dedup for the SegFormer Backend
===============================================================
SegFormer has no cross-frame instance identity (see uav_node.py's
_infer_frame_segformer): a static object visible across many processed
frames — the common case for survey footage that revisits the same site —
is independently re-detected in every one of them. Genuinely collapsing
"the same building, seen 40 times" into one detection needs to know where
a detection actually *is* in the real world, not just its pixel position
(the same building sits at a different pixel location in every frame as
the drone moves) — and pixel coordinates alone can't answer that.

This module is a rough, non-3DGS stand-in for that: it ray-casts each
detection's representative pixel onto an assumed flat ground plane using
the drone's GPS/altitude/gimbal telemetry (from the SRT sidecar) and a
guessed camera field of view, then clusters same-class detections within
a configurable radius, keeping only the highest-confidence one per
cluster. It is intentionally approximate — flat-ground, guessed FOV, no
laser-rangefinder depth — a real 3DGS raycast is the authoritative source
of real-world position once available; this only exists to cut an
otherwise inflated detection count down to something usable before that.

Adapted from this repo's own prior `geo.py` (removed in v3.0.0 as part of
retiring the old image-based geo-projection pipeline; see git history,
tag <= 2.4.0), simplified because the SRT sidecar carries no LRF (laser
rangefinder) depth, only GPS + gimbal angles — so only the flat-ground
projection branch applies here, not the LRF-based one.

**Caveat on radius choice**: keep ``radius_m`` conservative. Unlike
discrete point objects (vehicles, people — what the UGV pipeline's
near-identical dedup was designed for), the ground-cover classes here
(pavement, road, tree stands) are large and often legitimately have
multiple distinct patches within a few metres of each other. A radius large
enough to catch the same building's centroid jitter across viewing angles
but small enough not to merge genuinely distinct nearby patches is a
judgement call, not a precise number — the default here is deliberately
small (comparable to GPS + projection error) rather than aggressive.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# WGS-84 ellipsoid semi-major axis, metres — same constant used by
# triffid_ugv_perception.geojson_bridge for the same equirectangular
# approximation (accurate to ~1 m within 1 km).
_R_EARTH = 6378137.0


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics (square pixels, centred principal point)."""
    fx: float
    fy: float
    cx: float
    cy: float


def intrinsics_from_hfov(width: int, height: int,
                         hfov_deg: float) -> CameraIntrinsics:
    """Derive rough pinhole intrinsics from a horizontal field-of-view
    guess. Resolution-agnostic — scales automatically with the video's
    actual frame size, unlike a fixed fx/fy lookup table."""
    fx = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return CameraIntrinsics(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0)


def _pixel_to_ray(u: float, v: float, intr: CameraIntrinsics) -> np.ndarray:
    """Pixel → unit ray in camera frame (X=right, Y=down, Z=forward)."""
    ray = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0])
    return ray / np.linalg.norm(ray)


def _ned_rotation_matrix(yaw_deg: float, pitch_deg: float,
                         roll_deg: float) -> np.ndarray:
    """Camera-frame → NED (North-East-Down) rotation from DJI gimbal
    angles (yaw: 0=North/clockwise+, pitch: 0=horizontal/negative=down,
    roll: 0=level). Same convention/derivation as the removed geo.py."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))

    Rz = np.array([[math.cos(y), -math.sin(y), 0],
                   [math.sin(y),  math.cos(y), 0],
                   [0,            0,           1]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)],
                   [0,           1, 0          ],
                   [-math.sin(p), 0, math.cos(p)]])
    Rx = np.array([[1, 0,            0           ],
                   [0, math.cos(r), -math.sin(r)],
                   [0, math.sin(r),  math.cos(r)]])

    # Camera Z(forward)->NED North, X(right)->NED East, Y(down)->NED Down
    C_cam_to_ned = np.array([[0, 0, 1],
                             [1, 0, 0],
                             [0, 1, 0]])
    return Rz @ Ry @ Rx @ C_cam_to_ned


def _ned_offset_to_gps(lat_ref: float, lon_ref: float,
                       north_m: float, east_m: float) -> Tuple[float, float]:
    """NED metre offset -> (lat, lon), equirectangular approximation."""
    d_lat = north_m / _R_EARTH * (180.0 / math.pi)
    d_lon = east_m / (_R_EARTH * math.cos(math.radians(lat_ref))) * (180.0 / math.pi)
    return (lat_ref + d_lat, lon_ref + d_lon)


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance in metres between two (lon, lat) points."""
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2)
    return _R_EARTH * 2.0 * math.asin(math.sqrt(a))


def project_pixel_to_ground(
    u: float, v: float,
    lat: float, lon: float, abs_alt: float, ground_alt: float,
    gimbal_yaw: float, gimbal_pitch: float, gimbal_roll: float,
    intrinsics: CameraIntrinsics,
) -> Optional[Tuple[float, float]]:
    """Ray-cast pixel ``(u, v)`` onto a flat ground plane at ``ground_alt``
    metres, given the drone's GPS/altitude and gimbal orientation.

    Returns ``(lon, lat)`` of the ground intersection, or ``None`` if the
    ray doesn't point at the ground (pointing at/above the horizon, or the
    drone is at/below the assumed ground level).
    """
    ray_ned = _ned_rotation_matrix(gimbal_yaw, gimbal_pitch, gimbal_roll) \
        @ _pixel_to_ray(u, v, intrinsics)

    h_above_ground = abs_alt - ground_alt
    if h_above_ground < 0.1 or ray_ned[2] <= 1e-6:
        return None

    t = h_above_ground / ray_ned[2]
    north, east = t * ray_ned[0], t * ray_ned[1]
    lat_g, lon_g = _ned_offset_to_gps(lat, lon, north, east)
    return (lon_g, lat_g)


def dedup_by_ground_position(features: list, radius_m: float) -> list:
    """Greedy per-class spatial dedup on ``approx_ground_lon``/
    ``approx_ground_lat`` feature properties (attached by the caller —
    see ``uav_node.py``): sort by confidence descending, drop any
    candidate within ``radius_m`` of an already-kept same-class feature.
    Mirrors ``triffid_ugv_perception.geojson_bridge._deduplicate_features``.

    Features without an approximate ground position (no SRT telemetry, or
    the ray didn't hit the ground) pass through unchanged — dedup simply
    couldn't be computed for them.
    """
    if len(features) <= 1 or radius_m <= 0:
        return features

    def _conf(f):
        return f.get('properties', {}).get('confidence', 0.0)

    kept = []
    for candidate in sorted(features, key=_conf, reverse=True):
        props = candidate.get('properties', {})
        lon = props.get('approx_ground_lon')
        lat = props.get('approx_ground_lat')
        if lon is None or lat is None:
            kept.append(candidate)
            continue
        cls = props.get('class', '')
        suppressed = False
        for existing in kept:
            existing_props = existing.get('properties', {})
            if existing_props.get('class', '') != cls:
                continue
            e_lon = existing_props.get('approx_ground_lon')
            e_lat = existing_props.get('approx_ground_lat')
            if e_lon is None or e_lat is None:
                continue
            if _haversine_m(lon, lat, e_lon, e_lat) < radius_m:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return kept
