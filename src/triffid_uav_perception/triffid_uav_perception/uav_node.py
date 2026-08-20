"""
TRIFFID UAV Perception Node
=============================
Standalone pipeline (no ROS2) that processes drone video:

  1. Read frames from a video file — either a local recording, or (PoC,
     --poll-api) a video polled from the FUTURISED media-upload API. See
     api_client.py; FUTURISED does not stream live video today, it serves
     uploaded files the same way it serves images, so "live" here means
     "poll for newly uploaded videos and process each one."
  2. Run the perception model on each sampled frame — either the SegFormer
     (mmsegmentation) semantic-segmentation backend (default: background +
     building/tree/pavement/road, reduced to per-frame instances via
     connected-component labeling — SegFormer has no notion of instance
     identity, so there's no cross-frame tracking here), or the legacy
     YOLO-seg backend with persistent ByteTrack IDs (--backend yolo)
  3. Reduce each detection to a handful of independent pixel sample points
     (not an outline) — how many is decided by its geometry type
     (Point / Line / Polygon), purely to control sampling density
  4. Save one GeoJSON FeatureCollection per video, in PIXEL coordinates —
     a downstream consumer raycasts each point independently against a
     3D Gaussian Splatting reconstruction to recover real-world coordinates
  5. Optionally (--post-telesto, off by default) upload the collection to
     the TELESTO backend — only meaningful once coordinates are geographic

Usage:
  python -m triffid_uav_perception.uav_node video.mp4
  python -m triffid_uav_perception.uav_node video.mp4 \\
      --model segformer_mit_b4_groundcover.pth --stride 5 \\
      --sample-seconds 1.0 --output ./samples

  # Legacy YOLO-seg + ByteTrack backend (63-class disaster-response model)
  python -m triffid_uav_perception.uav_node video.mp4 \\
      --backend yolo --model best.pt

  # PoC: poll FUTURISED for new video uploads instead of a local file
  python -m triffid_uav_perception.uav_node --poll-api \\
      --api-media-key "$FUTURISED_MEDIA_API_KEY" --output ./uav_samples
"""

import argparse
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from triffid_uav_perception.api_client import FuturisedClient
from triffid_uav_perception.srt_metadata import SrtIndex, find_sidecar_srt
from triffid_uav_perception.geo_dedup import (
    CameraIntrinsics,
    dedup_by_ground_position,
    intrinsics_from_hfov,
    project_pixel_to_ground,
)

try:
    from ultralytics import YOLO
    _HAS_YOLO = True
except ImportError:
    _HAS_YOLO = False

try:
    import torch
    from mmseg.apis import init_model as _mmseg_init_model
    from mmseg.apis import inference_model as _mmseg_inference_model
    _HAS_MMSEG = True
except ImportError:
    _HAS_MMSEG = False

log = logging.getLogger('triffid_uav')

# Default mmseg config bundled with this package (see configs/README for
# how it was derived). Only used when --seg-config isn't given.
_DEFAULT_SEGFORMER_CONFIG = str(
    Path(__file__).resolve().parent / 'configs'
    / 'segformer_mit_b4_groundcover.py'
)

# Fallback ground-cover class table for the SegFormer backend — used only
# when the checkpoint carries no class names of its own (see
# UAVPipeline.__init__). Background is never emitted as a detection.
_SEGFORMER_DEFAULT_CLASSES = {
    0: 'background',
    1: 'building',
    2: 'tree',
    3: 'pavement',
    4: 'road',
}

# All SegFormer ground-cover classes are broad, irregular regions rather
# than compact objects — always take the simplified 8-12 point contour,
# never the 4-corner min-area-rect branch used for compact Polygon classes
# in the YOLO taxonomy.
_SEGFORMER_GEOMETRY = {
    'building': 'Polygon',
    'tree': 'Polygon',
    'pavement': 'Polygon',
    'road': 'Polygon',
}


# Same 63 classes as UGV (shared TRIFFID model)
TARGET_CLASSES = {
    0: 'water', 1: 'fence', 2: 'green tree', 3: 'helmet',
    4: 'flame', 5: 'smoke', 6: 'first responder', 7: 'destroyed vehicle',
    8: 'fire hose', 9: 'scba', 10: 'boot', 11: 'green plant',
    12: 'mask', 13: 'window', 14: 'building', 15: 'destroyed building',
    16: 'debris', 17: 'ladder', 18: 'dirt road', 19: 'dry tree',
    20: 'wall', 21: 'civilian vehicle', 22: 'road', 23: 'citizen',
    24: 'green grass', 25: 'pole', 26: 'boat', 27: 'pavement',
    28: 'dry grass', 29: 'animal', 30: 'excavator', 31: 'door',
    32: 'mud', 33: 'barrier', 34: 'hole in the ground', 35: 'bag',
    36: 'burnt tree', 37: 'ambulance', 38: 'fire truck', 39: 'cone',
    40: 'bicycle', 41: 'tower', 42: 'silo', 43: 'military personnel',
    44: 'burnt grass', 45: 'ax', 46: 'glove', 47: 'crane',
    48: 'stairs', 49: 'dry plant', 50: 'furniture', 51: 'tank',
    52: 'protective glasses', 53: 'barrel', 54: 'shovel',
    55: 'fire hydrant', 56: 'police vehicle', 57: 'burnt plant',
    58: 'army vehicle', 59: 'chainsaw', 60: 'aerial vehicle',
    61: 'lifesaver', 62: 'extinguisher',
}

# Same styling helpers as UGV geojson_bridge — kept here to avoid
# importing from the UGV package (they're independent deployments).

_CLASS_COLORS = {
    'flame': '#ff0000', 'smoke': '#ff4500', 'burnt tree': '#8b0000',
    'burnt grass': '#a52a2a', 'burnt plant': '#b22222',
    'fire hose': '#dc143c', 'fire hydrant': '#ff6347',
    'fire truck': '#ff0000', 'extinguisher': '#ff1493',
    'first responder': '#1e90ff', 'citizen': '#4169e1',
    'military personnel': '#000080',
    'civilian vehicle': '#0000ff', 'destroyed vehicle': '#00008b',
    'ambulance': '#4682b4', 'police vehicle': '#191970',
    'army vehicle': '#2f4f4f', 'boat': '#5f9ea0', 'bicycle': '#00ff00',
    'aerial vehicle': '#87ceeb',
    'green tree': '#228b22', 'green plant': '#32cd32',
    'green grass': '#7cfc00', 'dry tree': '#daa520',
    'dry grass': '#bdb76b', 'dry plant': '#f0e68c', 'animal': '#ff8c00',
    'building': '#708090', 'destroyed building': '#696969',
    'wall': '#808080', 'road': '#a9a9a9', 'pavement': '#c0c0c0',
    'dirt road': '#d2b48c', 'window': '#b0c4de', 'door': '#8b4513',
    'stairs': '#a0522d', 'pole': '#778899', 'tower': '#556b2f',
    'silo': '#6b8e23',
    'debris': '#ff8c00', 'fence': '#daa520', 'barrier': '#ffd700',
    'cone': '#ff7f50', 'hole in the ground': '#8b4513',
    'mud': '#a0522d', 'water': '#00bfff',
    'helmet': '#9370db', 'scba': '#8a2be2', 'boot': '#4b0082',
    'mask': '#9400d3', 'glove': '#da70d6', 'protective glasses': '#ba55d3',
    'ladder': '#ff8c00', 'ax': '#cd853f', 'shovel': '#d2691e',
    'chainsaw': '#b8860b', 'bag': '#bc8f8f', 'barrel': '#8b8682',
    'furniture': '#deb887', 'tank': '#2e8b57', 'crane': '#b8860b',
    'excavator': '#daa520', 'lifesaver': '#ff4500',
    # SegFormer ground-cover backend — 'building'/'road'/'pavement' reuse
    # the entries above (same label strings); 'tree' is new.
    'tree': '#3cb371',
}

_CLASS_CATEGORIES = {
    'flame': 'hazard', 'smoke': 'hazard', 'burnt tree': 'hazard',
    'burnt grass': 'hazard', 'burnt plant': 'hazard',
    'first responder': 'person', 'citizen': 'person',
    'military personnel': 'person',
    'civilian vehicle': 'vehicle', 'destroyed vehicle': 'vehicle',
    'ambulance': 'vehicle', 'police vehicle': 'vehicle',
    'fire truck': 'vehicle', 'army vehicle': 'vehicle',
    'boat': 'vehicle', 'bicycle': 'vehicle', 'aerial vehicle': 'vehicle',
    'green tree': 'nature', 'green plant': 'nature',
    'green grass': 'nature', 'dry tree': 'nature',
    'dry grass': 'nature', 'dry plant': 'nature', 'animal': 'nature',
    'building': 'infrastructure', 'destroyed building': 'infrastructure',
    'wall': 'infrastructure', 'road': 'infrastructure',
    'pavement': 'infrastructure', 'dirt road': 'infrastructure',
    'window': 'infrastructure', 'door': 'infrastructure',
    'stairs': 'infrastructure', 'pole': 'infrastructure',
    'tower': 'infrastructure', 'silo': 'infrastructure',
    'debris': 'obstacle', 'fence': 'obstacle', 'barrier': 'obstacle',
    'cone': 'obstacle', 'hole in the ground': 'obstacle',
    'mud': 'obstacle', 'water': 'obstacle',
    'fire hose': 'equipment', 'fire hydrant': 'equipment',
    'extinguisher': 'equipment', 'helmet': 'equipment',
    'scba': 'equipment', 'boot': 'equipment', 'mask': 'equipment',
    'glove': 'equipment', 'protective glasses': 'equipment',
    'ladder': 'equipment', 'ax': 'equipment', 'shovel': 'equipment',
    'chainsaw': 'equipment', 'bag': 'equipment', 'barrel': 'equipment',
    'furniture': 'equipment', 'tank': 'equipment', 'crane': 'equipment',
    'excavator': 'equipment', 'lifesaver': 'equipment',
    # SegFormer ground-cover backend — see _CLASS_COLORS note above.
    'tree': 'nature',
}

_CLASS_SYMBOLS = {
    'first responder': 'pitch', 'citizen': 'pitch',
    'military personnel': 'pitch',
    'civilian vehicle': 'car', 'destroyed vehicle': 'car',
    'ambulance': 'hospital', 'police vehicle': 'police',
    'fire truck': 'fire-station', 'army vehicle': 'car',
    'boat': 'harbor', 'bicycle': 'bicycle', 'aerial vehicle': 'airfield',
    'flame': 'fire-station', 'smoke': 'fire-station',
    'building': 'building', 'destroyed building': 'building',
    'water': 'water', 'animal': 'dog-park',
}


# ── Geometry mapping (single source of truth: classes.txt) ───────────
#
# Each class id maps to the "GeoJSON Type" agreed in classes.txt, which
# decides how many boundary pixel points we emit per detection for
# downstream 3DGS raycasting:
#   Point   → 1 point  (centroid)
#   Line    → 4 points (min-area-rect corners — keeps the structure's height,
#                       not just its ground line)
#   Polygon → 4 points (min-area-rect corners), or a simplified 8–12 pt
#             contour for the large/irregular area classes below.
# Transcribed from classes.txt; TestClassesTxtConsistency in the unit suite
# asserts this table matches the file, so drift fails CI-style.
_GEOMETRY_TYPE_BY_ID = {
    0: 'Polygon',   # Water
    1: 'Line',      # Fence
    2: 'Polygon',   # Green tree
    3: 'Point',     # Helmet
    4: 'Polygon',   # Flame
    5: 'Polygon',   # Smoke
    6: 'Point',     # First responder
    7: 'Point',     # Destroyed vehicle
    8: 'Point',     # Fire hose
    9: 'Point',     # SCBA
    10: 'Point',    # Boot
    11: 'Polygon',  # Green plant
    12: 'Point',    # Mask
    13: 'Point',    # Window
    14: 'Polygon',  # Building
    15: 'Polygon',  # Destroyed building
    16: 'Polygon',  # Debris
    17: 'Polygon',  # Ladder
    18: 'Polygon',  # Dirt road
    19: 'Polygon',  # Dry tree
    20: 'Line',     # Wall
    21: 'Point',    # Civilian vehicle
    22: 'Polygon',  # Road
    23: 'Point',    # Citizen
    24: 'Polygon',  # Green grass
    25: 'Point',    # Pole
    26: 'Polygon',  # Boat
    27: 'Polygon',  # Pavement
    28: 'Polygon',  # Dry grass
    29: 'Point',    # Animal
    30: 'Polygon',  # Excavator
    31: 'Point',    # Door
    32: 'Polygon',  # Mud
    33: 'Polygon',  # Barrier
    34: 'Point',    # Hole in the ground
    35: 'Point',    # Bag
    36: 'Polygon',  # Burnt tree
    37: 'Point',    # Ambulance
    38: 'Point',    # Fire truck
    39: 'Point',    # Cone
    40: 'Polygon',  # Bicycle
    41: 'Polygon',  # Tower
    42: 'Polygon',  # Silo
    43: 'Point',    # Military personnel
    44: 'Polygon',  # Burnt grass
    45: 'Point',    # Ax
    46: 'Point',    # Glove
    47: 'Polygon',  # Crane
    48: 'Point',    # Stairs
    49: 'Polygon',  # Dry plant
    50: 'Polygon',  # Furniture
    51: 'Polygon',  # Tank
    52: 'Point',    # Protective glasses
    53: 'Polygon',  # Barrel
    54: 'Point',    # Shovel
    55: 'Point',    # Fire hydrant
    56: 'Point',    # Police vehicle
    57: 'Polygon',  # Burnt plant
    58: 'Point',    # Army vehicle
    59: 'Point',    # Chainsaw
    60: 'Point',    # aerial vehicle
    61: 'Point',    # Lifesaver
    62: 'Point',    # Extinguisher
}

# Large / irregular Polygon classes whose shape isn't captured by 4 corners —
# these get a simplified contour (~8–12 points) instead. Editable.
_LARGE_AREA_CLASS_IDS = {
    0,   # Water
    16,  # Debris
    18,  # Dirt road
    22,  # Road
    24,  # Green grass
    27,  # Pavement
    28,  # Dry grass
    32,  # Mud
    44,  # Burnt grass
}


def _simplify_contour(pts: np.ndarray, lo: int = 8, hi: int = 12,
                      max_iter: int = 16):
    """Reduce a contour to between ``lo`` and ``hi`` points via approxPolyDP.

    Bisection-searches the Douglas–Peucker epsilon (as a fraction of the
    contour perimeter): a larger epsilon yields fewer points. Returns an
    ``(N, 2)`` array with ``lo <= N <= hi`` when possible (capped at ``hi``),
    or ``None`` if the contour is degenerate.
    """
    cnt = pts.reshape(-1, 1, 2).astype(np.float32)
    peri = cv2.arcLength(cnt, True)
    if peri <= 0:
        return None

    lo_eps, hi_eps = 0.0005, 0.2
    best = None
    for _ in range(max_iter):
        eps = (lo_eps + hi_eps) / 2.0
        approx = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2)
        n = len(approx)
        if lo <= n <= hi:
            return approx
        if n > hi:
            lo_eps = eps          # too many points → need a larger epsilon
        else:                     # n < lo → need a smaller epsilon
            hi_eps = eps
            best = approx         # densest under-shoot seen so far
    # No exact landing: cap an over-shoot at hi, else return densest under-shoot.
    approx = cv2.approxPolyDP(cnt, lo_eps * peri, True).reshape(-1, 2)
    if len(approx) > hi:
        return approx[:hi]
    if len(approx) >= lo:
        return approx
    return best


def _boundary_points(contour_xy, geometry_type: str, class_id,
                     bbox=None, large_area: Optional[bool] = None) -> list:
    """Reduce a detection to a few boundary pixel points for raycasting.

    Parameters
    ----------
    contour_xy : array-like or None
        ``(N, 2)`` mask contour points in original-frame pixels (e.g.
        ``masks.xy[i]``), or None when the model produced no mask.
    geometry_type : str
        ``'Point' | 'Line' | 'Polygon'`` from ``_GEOMETRY_TYPE_BY_ID``.
    class_id : int
        Selects the large-area contour branch for Polygon classes via
        ``_LARGE_AREA_CLASS_IDS`` (YOLO 63-class taxonomy) — ignored when
        ``large_area`` is given explicitly.
    bbox : sequence or None
        ``[x1, y1, x2, y2]`` fallback when no usable contour is available.
    large_area : bool, optional
        Overrides the ``class_id in _LARGE_AREA_CLASS_IDS`` lookup. Callers
        outside the YOLO taxonomy (e.g. the SegFormer backend, whose
        class ids are a separate small namespace) must pass this
        explicitly rather than rely on the default lookup.

    Returns a list of ``[x, y]`` points rounded to 1 decimal:
    Point → 1, Line → 4 (min-area-rect corners), Polygon → 4 corners or
    8–12 simplified-contour points for large-area classes.
    """
    def _round(arr):
        return [[round(float(x), 1), round(float(y), 1)] for x, y in arr]

    pts = None
    if contour_xy is not None:
        arr = np.asarray(contour_xy, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3:
            pts = arr

    if pts is None:
        if bbox is None:
            return []
        x1, y1, x2, y2 = bbox
        pts = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32,
        )

    if geometry_type == 'Point':
        return _round([[float(pts[:, 0].mean()), float(pts[:, 1].mean())]])

    if large_area is None:
        large_area = class_id in _LARGE_AREA_CLASS_IDS

    if geometry_type == 'Polygon' and large_area:
        simplified = _simplify_contour(pts)
        if simplified is not None and len(simplified) >= 3:
            return _round(simplified)
        # fall through to the 4-corner min-area-rect on failure

    # Line and compact Polygon → 4 corners of the minimum-area rectangle.
    box = cv2.boxPoints(cv2.minAreaRect(pts))
    return _round(box)


def _detection_to_pixel_feature(det: dict, frame_index: int,
                                timestamp_s: float,
                                frame_meta=None) -> dict:
    """Convert one tracked detection into a pixel-space GeoJSON Feature.

    The geometry is a **bag of independent sample points** for raycasting,
    not an outline: single-point classes (``classes.txt`` "Point") become a
    GeoJSON ``Point``; everything else (``Line``/``Polygon`` classes, which
    just get more sample points — 4, or 8-12 for large-area classes) becomes
    a GeoJSON ``MultiPoint``. There is no implied ordering, connectivity, or
    closed boundary between the points — each one is meant to be raycast
    independently against the 3DGS reconstruction. ``classes_txt_geometry``
    keeps the original classes.txt classification for traceability only; it
    does not describe the shape of ``geometry`` here.

    Coordinates are ``[x, y]`` pixels in the original frame resolution.

    When ``frame_meta`` (an ``SrtFrameMeta`` from the sidecar SRT) is
    given, the *drone/camera* telemetry for this frame is attached as
    ``drone_*`` / ``gimbal_*`` properties — these describe where the
    camera was, not where the detection is, and are meant as input for
    the downstream raycast.

    Properties otherwise mirror the UGV geojson_bridge feature schema so
    both platforms render consistently on the TELESTO map.

    ``det['id']`` is a persistent cross-frame track id for backends that
    have one (YOLO + ByteTrack). Backends without instance identity (e.g.
    SegFormer's per-frame connected-component blobs) set ``id=-1`` and
    instead carry a ``feature_id`` unique *within that frame* (e.g.
    ``"{class_id}-{component_id}"``); this function combines it with
    ``frame_index`` so every emitted feature still gets a distinct,
    reproducible GeoJSON ``id`` instead of every blob sharing ``"-1"``.
    """
    label = det['label']
    points = det['points']
    geom_type = det['geometry_type']

    if geom_type == 'Point':
        geometry = {"type": "Point", "coordinates": points[0]}
    else:
        geometry = {"type": "MultiPoint", "coordinates": points}

    if 'feature_id' in det:
        track_id = f"{frame_index}-{det['feature_id']}"
    else:
        track_id = str(det['id'])
    feature = {
        "type": "Feature",
        "id": track_id,
        "geometry": geometry,
        "properties": {
            "class": label,
            "class_id": det['class_id'],
            "id": track_id,
            "confidence": det['confidence'],
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "category": _CLASS_CATEGORIES.get(label, 'unknown'),
            "detection_type": det.get('detection_type', 'seg'),
            "source": "uav",
            "coordinate_space": "pixel",
            "classes_txt_geometry": geom_type,
            "marker-color": _CLASS_COLORS.get(label, '#808080'),
            "marker-size": "medium",
            "marker-symbol": _CLASS_SYMBOLS.get(label, 'marker'),
        },
    }

    if frame_meta is not None:
        props = feature["properties"]
        telemetry = {
            "drone_latitude": frame_meta.lat,
            "drone_longitude": frame_meta.lon,
            "drone_altitude_m": frame_meta.abs_alt,
            "drone_rel_altitude_m": frame_meta.rel_alt,
            "gimbal_yaw": frame_meta.gimbal_yaw,
            "gimbal_pitch": frame_meta.gimbal_pitch,
            "gimbal_roll": frame_meta.gimbal_roll,
        }
        props.update({k: v for k, v in telemetry.items() if v is not None})

    return feature


def _build_feature_collection(features: list, metadata: dict) -> dict:
    """Assemble the output FeatureCollection.

    ``metadata`` is attached as a top-level foreign member (permitted by
    RFC 7946 §6.1) so per-video context travels with the features without
    colliding with per-feature ``properties``.
    """
    return {
        "type": "FeatureCollection",
        "metadata": metadata,
        "features": features,
    }


def _write_geojson(collection: dict, video_path: str,
                   output_dir: Optional[str]) -> Path:
    """Write the collection as ``<video-stem>_detections.geojson``.

    ``output_dir=None`` writes next to the input video.
    """
    out = Path(output_dir) if output_dir else Path(video_path).parent
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{Path(video_path).stem}_detections.geojson'
    path.write_text(json.dumps(collection, indent=2))
    return path


def _parse_class_filter(spec: Optional[str]) -> Optional[set]:
    """Parse a comma-separated allowlist of class ids and/or labels."""
    if not spec:
        return None
    class_filter = set()
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        class_filter.add(int(tok) if tok.isdigit() else tok.lower())
    return class_filter or None


def _parse_seg_classes(spec: Optional[str]) -> Optional[dict]:
    """Parse ``--seg-classes``, e.g. ``"0:background,1:building"``, into a
    ``{class_id: label}`` dict. Returns None when unset."""
    if not spec:
        return None
    mapping = {}
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        cls_id, sep, label = tok.partition(':')
        if not sep or not label:
            raise ValueError(
                f'--seg-classes entry {tok!r} is not "id:label"'
            )
        mapping[int(cls_id)] = label.strip().lower()
    return mapping or None


def _open_video(video_path: str):
    """Open a video and return ``(cap, fps, width, height, total_frames)``.

    Returns ``None`` when the file cannot be opened. Falls back to 30 fps
    when the container reports no frame rate (timestamps stay usable).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.error(f'Failed to open video: {video_path}')
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        log.warning('Video FPS unavailable; assuming 30.0 for timestamps.')
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, width, height, total


_class_color_cache = {}


def _class_color(label: str):
    """Visually distinct color per class label (not per track id — a
    semantic-seg frame can have many detections of the same class and no
    track id at all, so id-based coloring made every segformer box the
    same grey). Colors are assigned in order of first appearance, spaced
    by the golden angle around the hue wheel so they stay distinguishable
    regardless of how many distinct classes show up."""
    if label not in _class_color_cache:
        hue = int((len(_class_color_cache) * 137.508) % 180)
        hsv = np.uint8([[[hue, 220, 255]]])
        b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        _class_color_cache[label] = (int(b), int(g), int(r))
    return _class_color_cache[label]


def _draw_debug_overlay(frame: np.ndarray, detections: list) -> np.ndarray:
    """Draw bbox + label + sample points for each detection (debug video)."""
    img = frame.copy()
    for det in detections:
        color = _class_color(det['label'])
        x1, y1, x2, y2 = (int(round(v)) for v in det['bbox'])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        label = f"{det['label']} #{det['id']} {det['confidence']:.2f}"
        cv2.putText(img, label, (x1, max(20, y1 - 8)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        for px, py in det['points']:
            cv2.circle(img, (int(round(px)), int(round(py))), 5, color, -1)
    return img


def _debug_frame_size(width: int, height: int, max_width: int):
    """Target size for the debug video, downscaled to max_width, even dims."""
    if width > max_width:
        height = round(height * max_width / width)
        width = max_width
    return width - (width % 2), height - (height % 2)


def _debug_video_path(video_path: str, output_dir: Optional[str]) -> Path:
    out = Path(output_dir) if output_dir else Path(video_path).parent
    out.mkdir(parents=True, exist_ok=True)
    return out / f'{Path(video_path).stem}_debug.mp4'


class UAVPipeline:
    """UAV perception pipeline: video in, pixel-space GeoJSON out.

    Two interchangeable model backends:

    - ``'segformer'`` (default) — SegFormer-MiT-B4 (mmsegmentation) semantic
      segmentation over background/building/tree/pavement/road. Semantic
      segmentation has no notion of instance identity, so there's no
      cross-frame tracking: each processed frame's per-class mask is split
      into per-frame instances via connected-component labeling.
    - ``'yolo'`` — the legacy 63-class disaster-response YOLO-seg model with
      persistent ByteTrack/BoT-SORT track ids across frames.
    """

    # Defaults so code paths that construct a bare instance (e.g. tests via
    # ``UAVPipeline.__new__``) still see sane values without running
    # __init__.
    backend = 'yolo'
    model_path = 'best.pt'
    geo_dedup_radius_m = 0.0
    camera_hfov_deg = 70.0

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence: float = 0.5,
        yolo_imgsz: int = 1280,
        backend: str = 'segformer',
        seg_config: Optional[str] = None,
        seg_device: str = 'auto',
        seg_classes: Optional[dict] = None,
        seg_min_area: int = 96,
        geo_dedup_radius_m: Optional[float] = None,
        camera_hfov_deg: float = 70.0,
    ):
        if backend not in ('segformer', 'yolo'):
            raise ValueError(
                f"backend must be 'segformer' or 'yolo', got {backend!r}"
            )
        self.conf_thresh = confidence
        self.yolo_imgsz = yolo_imgsz
        self.backend = backend
        self.seg_min_area = seg_min_area
        self.camera_hfov_deg = camera_hfov_deg
        self.model_path = model_path or (
            'segformer_mit_b4_groundcover.pth' if backend == 'segformer'
            else 'best.pt'
        )
        # Approximate geo-dedup (see geo_dedup.py) defaults on for segformer
        # — its lack of cross-frame tracking means static scenery gets
        # re-detected every processed frame — and off for yolo, which
        # already dedups via persistent track ids; pass a value explicitly
        # to override either way. <= 0 disables it.
        self.geo_dedup_radius_m = (
            geo_dedup_radius_m if geo_dedup_radius_m is not None
            else (4.0 if backend == 'segformer' else 0.0)
        )

        if backend == 'yolo':
            if not _HAS_YOLO:
                raise RuntimeError(
                    'ultralytics is required for --backend yolo — '
                    'pip install ultralytics'
                )
            log.info(f'Loading YOLO model: {self.model_path}')
            self.model = YOLO(self.model_path)
            log.info('Model loaded.')
            return

        # backend == 'segformer'
        if not _HAS_MMSEG:
            raise RuntimeError(
                'mmsegmentation is required for --backend segformer — '
                'pip install -U openmim && '
                'mim install mmengine "mmcv>=2.0.0,<2.2.0" mmsegmentation'
            )
        if seg_device == 'auto':
            seg_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        config_path = seg_config or _DEFAULT_SEGFORMER_CONFIG
        log.info(
            f'Loading SegFormer-MiT-B4 model: {self.model_path} '
            f'(config={config_path}, device={seg_device})'
        )

        # Peek at the raw checkpoint first. mmseg.apis.init_model()
        # unconditionally does `checkpoint['meta'].get('dataset_meta')` —
        # it crashes with KeyError on checkpoints that have no 'meta' key
        # at all, which is exactly what TRIFFID's own fine-tuning script
        # saves (a bare {'state_dict', 'classes', 'num_classes'} dict, not
        # an mmseg Runner checkpoint). Work around it by loading through a
        # temp copy patched with an empty 'meta' — keeps using the tested
        # init_model/inference_model API instead of reimplementing it.
        raw_ckpt = torch.load(self.model_path, map_location='cpu',
                              weights_only=False)
        ckpt_top_level_classes = (
            raw_ckpt.get('classes') if isinstance(raw_ckpt, dict) else None
        )
        init_model_path = self.model_path
        tmp_ckpt_path = None
        if isinstance(raw_ckpt, dict) and 'meta' not in raw_ckpt:
            patched = dict(raw_ckpt)
            patched['meta'] = {}
            fd, tmp_ckpt_path = tempfile.mkstemp(suffix='.pth')
            os.close(fd)
            torch.save(patched, tmp_ckpt_path)
            init_model_path = tmp_ckpt_path
            log.info("Checkpoint has no 'meta' key (not an mmseg Runner "
                     "checkpoint) — loading through a temp copy patched "
                     "with an empty one.")
        del raw_ckpt

        try:
            self.model = _mmseg_init_model(config_path, init_model_path,
                                           device=seg_device)
        finally:
            if tmp_ckpt_path is not None:
                os.unlink(tmp_ckpt_path)
        log.info('Model loaded.')

        # Prefer the class names/order baked into the checkpoint over the
        # module-level fallback — it's the ground truth for what the model
        # was actually trained on. The top-level 'classes' key (TRIFFID's
        # own fine-tuning script's format) is checked *before*
        # model.dataset_meta on purpose: when a checkpoint has no real
        # meta.dataset_meta, mmseg's init_model silently substitutes a
        # bogus default (observed: 19-class Cityscapes) rather than leaving
        # it empty, so model.dataset_meta being non-empty does NOT mean
        # it's trustworthy — ckpt_top_level_classes is the one we know is
        # genuine (it came straight off this checkpoint, before mmseg
        # touched anything).
        if seg_classes is not None:
            self.seg_classes = dict(seg_classes)
            log.info(f'Using explicit --seg-classes override: '
                     f'{self.seg_classes}')
        else:
            ckpt_classes = ckpt_top_level_classes or (
                getattr(self.model, 'dataset_meta', None) or {}
            ).get('classes')
            if ckpt_classes:
                self.seg_classes = {
                    i: str(name).lower()
                    for i, name in enumerate(ckpt_classes)
                }
                log.info(f'Using {len(self.seg_classes)} classes from '
                         f'the checkpoint: {ckpt_classes}')
            else:
                self.seg_classes = dict(_SEGFORMER_DEFAULT_CLASSES)
                log.warning(
                    'Checkpoint carries no class names (neither '
                    'dataset_meta nor a top-level "classes" key); falling '
                    'back to the default 5-class ground-cover mapping '
                    f'{self.seg_classes} — verify this matches your '
                    'training class order, or override with --seg-classes.'
                )

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        stride: int = 5,
        tracker: str = 'bytetrack.yaml',
        sample_seconds: float = 1.0,
        classes: Optional[set] = None,
        srt_path: Optional[str] = None,
        debug_video: bool = False,
        debug_video_seconds: float = 20.0,
        debug_video_start_s: float = 0.0,
        debug_video_width: int = 1280,
    ) -> Optional[dict]:
        """Run detection + tracking over a video, emit pixel-space GeoJSON.

        For every ``stride``-th frame, runs the YOLO-seg model with
        persistent track IDs. Each detection is reduced to a few independent
        pixel sample points (count decided by its ``classes.txt`` geometry
        type — not an outline), in the *original* frame resolution
        (origin = top-left), and becomes one GeoJSON Feature.

        To keep the output small, emission is **deduplicated per track**: a
        given track id is written at most once every ``sample_seconds``.
        Tracking still runs on every ``stride`` frame so ids stay stable;
        only the writing is throttled.

        Parameters
        ----------
        video_path : str
            Path to the input video file.
        output_path : str, optional
            Directory to write ``<video-stem>_detections.geojson`` into
            (None = don't write, just return the collection).
        stride : int
            Process every Nth frame (1 = every frame).
        tracker : str
            Ultralytics tracker config (``bytetrack.yaml`` or
            ``botsort.yaml``).
        sample_seconds : float
            Minimum seconds between successive emissions of the same track
            id (0 = emit on every processed frame).
        classes : set of int/str, optional
            Allowlist of class ids and/or labels to keep (None = all).
        srt_path : str, optional
            DJI SRT telemetry sidecar. When None, ``<video-stem>.srt`` /
            ``.SRT`` next to the video is auto-detected. Per-frame drone
            position/gimbal telemetry is attached to each feature.
        debug_video : bool
            Also write ``<video-stem>_debug.mp4`` with boxes/points/labels
            drawn on top, for a ``debug_video_seconds`` window starting at
            ``debug_video_start_s`` (downscaled to ``debug_video_width``).

        Returns the FeatureCollection dict, or None on failure.
        """
        video_path = str(video_path)
        if stride < 1:
            stride = 1
        if sample_seconds < 0:
            sample_seconds = 0.0

        srt_file = Path(srt_path) if srt_path else find_sidecar_srt(video_path)
        srt_index = None
        if srt_file is not None:
            try:
                srt_index = SrtIndex.from_file(srt_file)
                log.info(
                    f'SRT telemetry: {srt_file} ({len(srt_index)} frames)'
                )
                if len(srt_index) == 0:
                    log.warning('SRT contained no parsable telemetry.')
                    srt_index = None
            except OSError as e:
                log.warning(f'Could not read SRT {srt_file}: {e}')
                srt_index = None
        else:
            log.info('No SRT telemetry sidecar found — features will carry '
                     'pixel coordinates only.')

        opened = _open_video(video_path)
        if opened is None:
            return None
        cap, fps, width, height, total = opened

        tracker_desc = tracker if self.backend == 'yolo' else 'none (segformer)'
        log.info(
            f'Video: {video_path} — {width}x{height} @ {fps:.3f} fps, '
            f'{total} frames. Processing every {stride} frame(s), '
            f'backend={self.backend}, tracker={tracker_desc}.'
        )

        # Fresh tracker state for this video (YOLO/ByteTrack only).
        if self.backend == 'yolo':
            try:
                self.model.predictor = None
            except Exception:
                pass

        features = []
        frame_idx = 0
        processed = 0
        last_emit = {}          # track_id -> timestamp_s of last written record
        last_debug_dets = []    # carried over onto skipped frames
        t_start = time.time()

        debug_writer = None
        debug_path = None
        debug_start_frame = round(debug_video_start_s * fps)
        debug_end_frame = round((debug_video_start_s + debug_video_seconds) * fps)
        debug_size = _debug_frame_size(width, height, debug_video_width)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            in_debug_window = (
                debug_video and debug_start_frame <= frame_idx < debug_end_frame
            )

            if frame_idx % stride == 0:
                detections = self._track_frame(frame, tracker)
                processed += 1

                timestamp_s = round(frame_idx / fps, 3)
                frame_meta = (
                    srt_index.at(frame_idx, timestamp_s)
                    if srt_index is not None else None
                )
                visible = detections if classes is None else [
                    d for d in detections
                    if d['class_id'] in classes or d['label'] in classes
                ]
                for det in visible:
                    tid = det['id']
                    last = last_emit.get(tid)
                    # New track, untracked/no-identity (-1 — always true for
                    # the segformer backend, whose per-frame blobs have no
                    # cross-frame track id to dedup on), or enough time
                    # elapsed → emit.
                    if (sample_seconds <= 0 or tid < 0 or last is None
                            or timestamp_s - last >= sample_seconds):
                        features.append(_detection_to_pixel_feature(
                            det, frame_idx, timestamp_s,
                            frame_meta=frame_meta,
                        ))
                        if tid >= 0:
                            last_emit[tid] = timestamp_s

                if in_debug_window:
                    last_debug_dets = visible

                if processed % 100 == 0:
                    elapsed = time.time() - t_start
                    rate = processed / elapsed if elapsed > 0 else 0.0
                    log.info(
                        f'  frame {frame_idx}/{total} '
                        f'({processed} processed, {len(features)} detections, '
                        f'{rate:.1f} proc-fps)'
                    )

            if in_debug_window:
                if debug_writer is None:
                    debug_path = _debug_video_path(video_path, output_path)
                    debug_writer = cv2.VideoWriter(
                        str(debug_path), cv2.VideoWriter_fourcc(*'mp4v'),
                        fps, debug_size,
                    )
                    log.info(f'Recording debug video: {debug_path}')
                annotated = _draw_debug_overlay(frame, last_debug_dets)
                debug_writer.write(cv2.resize(annotated, debug_size))
            elif debug_writer is not None:
                debug_writer.release()
                debug_writer = None

            frame_idx += 1

        cap.release()
        if debug_writer is not None:
            debug_writer.release()

        geo_dedup_removed = 0
        if self.geo_dedup_radius_m > 0:
            before = len(features)
            features = self._geo_dedup(features, width, height)
            geo_dedup_removed = before - len(features)
            log.info(
                f'Approximate geo-dedup (radius={self.geo_dedup_radius_m}m): '
                f'{before} -> {len(features)} features '
                f'({geo_dedup_removed} removed).'
            )

        metadata = {
            'video': os.path.basename(video_path),
            'backend': self.backend,
            'model': self.model_path,
            'fps': round(fps, 3),
            'frame_width': width,
            'frame_height': height,
            'total_frames': total,
            'stride': stride,
            'tracker': tracker if self.backend == 'yolo' else None,
            'confidence': self.conf_thresh,
            'sample_seconds': (
                sample_seconds if self.backend == 'yolo' else None
            ),
            'classes': (
                sorted(str(c) for c in classes) if classes is not None
                else 'all'
            ),
            'geometry_source': (
                'classes.txt' if self.backend == 'yolo'
                else 'segformer ground-cover taxonomy'
            ),
            'srt_file': srt_file.name if srt_index is not None else None,
            'srt_frames': len(srt_index) if srt_index is not None else 0,
            'geo_dedup_radius_m': self.geo_dedup_radius_m,
            'geo_dedup_removed': geo_dedup_removed,
            'debug_video': debug_path.name if debug_path else None,
            'processed_frames': processed,
            'total_detections': len(features),
            'coordinate_space': (
                'pixels in original frame resolution, origin top-left '
                '(x = column, y = row)'
            ),
            'generated_at': datetime.now(timezone.utc).isoformat(
                timespec='seconds',
            ),
        }
        collection = _build_feature_collection(features, metadata)

        elapsed = time.time() - t_start
        log.info(
            f'Done: {processed} frames processed in {elapsed:.1f}s, '
            f'{len(features)} detections emitted.'
        )
        if debug_path:
            log.info(f'Saved debug video: {debug_path}')

        if output_path:
            path = _write_geojson(collection, video_path, output_path)
            log.info(f'Saved GeoJSON: {path}')

        return collection

    def _geo_dedup(self, features: list, width: int, height: int) -> list:
        """Approximate ground-position dedup (see geo_dedup.py).

        For each feature carrying SRT drone/gimbal telemetry, ray-casts its
        pixel centroid onto an assumed flat ground plane (using
        ``self.camera_hfov_deg`` as a guessed field of view) and attaches
        the result as ``approx_ground_lon``/``approx_ground_lat`` — kept on
        the output as informational fields, clearly separate from the
        pixel-space ``geometry`` this module otherwise guarantees. Features
        without telemetry (no SRT sidecar, or the ray missed the ground)
        pass through unprojected and are never deduped away.
        """
        intrinsics = intrinsics_from_hfov(width, height, self.camera_hfov_deg)
        for feature in features:
            props = feature.get('properties', {})
            required = ('drone_latitude', 'drone_longitude',
                       'drone_altitude_m', 'drone_rel_altitude_m',
                       'gimbal_yaw', 'gimbal_pitch', 'gimbal_roll')
            if not all(k in props for k in required):
                continue

            geom = feature.get('geometry') or {}
            coords = geom.get('coordinates')
            if geom.get('type') == 'Point':
                pts = [coords]
            elif geom.get('type') == 'MultiPoint' and coords:
                pts = coords
            else:
                continue
            u = sum(p[0] for p in pts) / len(pts)
            v = sum(p[1] for p in pts) / len(pts)

            ground_alt = props['drone_altitude_m'] - props['drone_rel_altitude_m']
            projected = project_pixel_to_ground(
                u, v,
                props['drone_latitude'], props['drone_longitude'],
                props['drone_altitude_m'], ground_alt,
                props['gimbal_yaw'], props['gimbal_pitch'], props['gimbal_roll'],
                intrinsics,
            )
            if projected is not None:
                props['approx_ground_lon'], props['approx_ground_lat'] = projected

        return dedup_by_ground_position(features, self.geo_dedup_radius_m)

    def _track_frame(self, frame: np.ndarray, tracker: str) -> list:
        """Run the configured backend on one frame, return pixel-space
        detections. Dispatches to ``_track_frame_yolo`` or
        ``_infer_frame_segformer`` based on ``self.backend``.
        """
        if self.backend == 'segformer':
            return self._infer_frame_segformer(frame)
        return self._track_frame_yolo(frame, tracker)

    def _infer_frame_segformer(self, frame: np.ndarray) -> list:
        """Run SegFormer semantic segmentation on one frame, return
        pixel-space detections.

        SegFormer produces one class index per pixel, not per-instance
        masks — there's no track id to persist across frames. Each
        non-background class's mask is split into per-frame blobs via
        8-connectivity connected-component labeling; each blob becomes one
        detection with ``id=-1`` (untracked — see the dedup comment in
        ``process_video``, which always emits untracked detections) and a
        ``feature_id`` unique within this frame so multiple blobs of the
        same class don't collide once combined with ``frame_index`` in
        ``_detection_to_pixel_feature``.
        """
        result = _mmseg_inference_model(self.model, frame)
        pred = result.pred_sem_seg.data.squeeze(0).cpu().numpy()

        # seg_logits are raw (pre-softmax) per-pixel class scores, already
        # resized back to the original frame resolution by mmseg's
        # EncoderDecoder.postprocess_result — softmax them for a per-blob
        # mean confidence score.
        logits = result.seg_logits.data
        probs = torch.softmax(logits.float(), dim=0).cpu().numpy()

        detections = []
        for cls_id, label in self.seg_classes.items():
            if label == 'background':
                continue
            mask = (pred == cls_id).astype(np.uint8)
            if not mask.any():
                continue

            n_labels, comp = cv2.connectedComponents(mask, connectivity=8)
            geom = _SEGFORMER_GEOMETRY.get(label, 'Polygon')
            for comp_id in range(1, n_labels):
                comp_mask = comp == comp_id
                area = int(comp_mask.sum())
                if area < self.seg_min_area:
                    continue

                confidence = float(probs[cls_id][comp_mask].mean())
                if confidence < self.conf_thresh:
                    continue

                ys, xs = np.nonzero(comp_mask)
                bbox = [
                    round(float(xs.min()), 1), round(float(ys.min()), 1),
                    round(float(xs.max()), 1), round(float(ys.max()), 1),
                ]
                contours, _ = cv2.findContours(
                    (comp_mask.astype(np.uint8) * 255),
                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                )
                contour = (
                    max(contours, key=cv2.contourArea).reshape(-1, 2)
                    if contours else None
                )

                detections.append({
                    'id': -1,
                    'feature_id': f'{cls_id}-{comp_id}',
                    'label': label,
                    'class_id': int(cls_id),
                    'confidence': round(confidence, 4),
                    'bbox': bbox,
                    'geometry_type': geom,
                    'detection_type': 'semantic-seg',
                    'points': _boundary_points(
                        contour, geom, cls_id, bbox=bbox, large_area=True,
                    ),
                })

        return detections

    def _track_frame_yolo(self, frame: np.ndarray, tracker: str) -> list:
        """Run tracked YOLO-seg on one frame, return pixel-space detections.

        Every detection carries the persistent track ``id``, class
        ``label``/``class_id``, ``confidence``, ``bbox`` ([x1,y1,x2,y2]),
        a ``geometry_type`` (from ``classes.txt`` via
        ``_GEOMETRY_TYPE_BY_ID``) and a short ``points`` list — Point→1,
        Line→4, Polygon→4 (or 8–12 for large-area classes) — ready for
        downstream 3DGS raycasting.
        """
        results = self.model.track(
            frame,
            persist=True,
            conf=self.conf_thresh,
            imgsz=self.yolo_imgsz,
            tracker=tracker,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            masks = r.masks
            ids = boxes.id

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                if cls_id not in TARGET_CLASSES:
                    continue

                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().tolist()
                bbox = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                track_id = int(ids[i]) if ids is not None else -1

                # Mask contour in original-frame pixel coordinates (if any).
                contour = None
                if masks is not None and masks.xy is not None and i < len(masks.xy):
                    pts = masks.xy[i]
                    if pts is not None and len(pts) >= 3:
                        contour = pts

                geom = _GEOMETRY_TYPE_BY_ID.get(cls_id, 'Polygon')
                detections.append({
                    'id': track_id,
                    'label': TARGET_CLASSES[cls_id],
                    'class_id': cls_id,
                    'confidence': round(float(boxes.conf[i]), 4),
                    'bbox': bbox,
                    'geometry_type': geom,
                    'points': _boundary_points(contour, geom, cls_id, bbox=bbox),
                })

        return detections


def _upload_to_telesto(collection: dict, telesto_base_url: str = '') -> int:
    """Upload a FeatureCollection to TELESTO via telesto_client. Returns
    the number of features uploaded. Raises SystemExit if the package
    (repo-local, not pip-installed) isn't on PYTHONPATH."""
    try:
        from triffid_telesto.telesto_client import TelestoClient
    except ImportError as e:
        raise SystemExit(
            f'--post-telesto needs the triffid_telesto package on '
            f'PYTHONPATH (src/ of this repo): {e}'
        )
    client = (
        TelestoClient(base_url=telesto_base_url)
        if telesto_base_url else TelestoClient()
    )
    results = client.upload_collection(collection)
    log.info(f'Uploaded {len(results)} features to TELESTO.')
    return len(results)


def _poll_api_video_once(pipeline: UAVPipeline, client: FuturisedClient,
                         camera: str, output_path: Optional[str],
                         post_telesto: bool = False,
                         telesto_base_url: str = '',
                         **video_kwargs) -> int:
    """One poll+download+process pass. Returns the number of videos processed.

    ``.SRT`` sidecars are polled alongside the videos: they download into
    the same directory, where ``process_video``'s ``find_sidecar_srt``
    pairs them with their MP4 by matching basename. PoC limitation: if an
    SRT upload appears only *after* its MP4 was already processed, the
    video is not reprocessed.

    Split out from the poll loop so it's unit-testable without mocking
    ``time.sleep``/``KeyboardInterrupt``.
    """
    new_files = client.poll_new_images(
        camera_filter=camera, extensions={'.MP4', '.MOV', '.SRT'},
    )
    new_videos = [p for p in new_files if p.suffix.upper() != '.SRT']
    processed = 0
    for video_path in new_videos:
        log.info(f'Processing downloaded video: {video_path}')
        collection = pipeline.process_video(
            str(video_path), output_path=output_path, **video_kwargs,
        )
        processed += 1
        if collection is not None and post_telesto:
            _upload_to_telesto(collection, telesto_base_url)
    return processed


def _poll_api_video(pipeline: UAVPipeline, client: FuturisedClient,
                    poll_interval: float, camera: str,
                    output_path: Optional[str], **video_kwargs):
    """Poll FUTURISED for new video uploads and process each one (PoC).

    FUTURISED's Media Files API serves *uploaded* files, not a continuous
    stream — this polls for newly-appeared ``.MP4``/``.MOV`` files the same
    way the old still-image poll mode watched for JPEGs, and runs the full
    video pipeline on each as it's found.
    """
    log.info(
        f'Polling FUTURISED for new video uploads every {poll_interval}s '
        f'(camera={camera or "all"}) — PoC.'
    )
    while True:
        try:
            _poll_api_video_once(pipeline, client, camera, output_path,
                                 **video_kwargs)
            time.sleep(poll_interval)
        except KeyboardInterrupt:
            break
    log.info('API polling stopped.')


def main():
    parser = argparse.ArgumentParser(
        description='TRIFFID UAV Perception Pipeline — video in, '
                    'pixel-space GeoJSON out (for 3DGS raycasting)',
    )
    parser.add_argument('video', type=str, nargs='?', default=None,
                        help='Input video file (omit when using --poll-api)')

    parser.add_argument('--backend', type=str, default='segformer',
                        choices=['segformer', 'yolo'],
                        help='Perception model backend: segformer '
                             '(SegFormer-MiT-B4 semantic segmentation, no '
                             'cross-frame tracking) or yolo (legacy '
                             '63-class YOLO-seg + ByteTrack) '
                             '(default: segformer)')
    parser.add_argument('--model', type=str, default=None,
                        help='Model checkpoint path (default: '
                             'segformer_mit_b4_groundcover.pth for '
                             '--backend segformer, best.pt for --backend '
                             'yolo)')
    parser.add_argument('--confidence', type=float, default=0.5,
                        help='Detection confidence threshold (default: 0.5)')
    parser.add_argument('--imgsz', type=int, default=1280,
                        help='YOLO input size, --backend yolo only '
                             '(default: 1280)')
    parser.add_argument('--stride', type=int, default=5,
                        help='Process every Nth video frame (default: 5)')
    parser.add_argument('--tracker', type=str, default='bytetrack.yaml',
                        help='Ultralytics tracker config, --backend yolo '
                             'only: bytetrack.yaml or botsort.yaml '
                             '(default: bytetrack.yaml)')
    parser.add_argument('--seg-config', type=str, default=None,
                        help='mmsegmentation config file, --backend '
                             'segformer only (default: the bundled '
                             'SegFormer-MiT-B4 ground-cover config)')
    parser.add_argument('--seg-device', type=str, default='auto',
                        help='Device for the segformer backend: cuda:0, '
                             'cpu, or auto to pick based on GPU '
                             'availability (default: auto)')
    parser.add_argument('--seg-classes', type=str, default=None,
                        help='Override the segformer class-id → label '
                             'mapping, e.g. '
                             '"0:background,1:building,2:tree,'
                             '3:pavement,4:road" (default: use the '
                             "checkpoint's own dataset_meta if present, "
                             'else a built-in 5-class fallback)')
    parser.add_argument('--seg-min-area', type=int, default=96,
                        help='Minimum connected-component pixel area for '
                             'a segformer blob to become a detection '
                             '(default: 96)')
    parser.add_argument('--geo-dedup-radius-m', type=float, default=None,
                        help='Approximate ground-position dedup radius in '
                             'metres (see geo_dedup.py): same-class '
                             'detections within this radius of each other '
                             '(ray-cast onto flat ground via SRT '
                             'telemetry) are collapsed to the highest-'
                             'confidence one. <= 0 disables it. Default: '
                             '4.0 for --backend segformer (no cross-frame '
                             'tracking there, so static scenery is '
                             're-detected every processed frame), 0.0 '
                             '(off) for --backend yolo, which already '
                             'dedups via persistent track ids. No effect '
                             'without an SRT telemetry sidecar.')
    parser.add_argument('--camera-hfov-deg', type=float, default=70.0,
                        help='Guessed camera horizontal field of view in '
                             'degrees, used only by --geo-dedup-radius-m '
                             "(default: 70, a rough DJI wide-camera "
                             'estimate — override if you know the actual '
                             'value, it directly scales the projection)')
    parser.add_argument('--sample-seconds', type=float, default=1.0,
                        help='Min seconds between emissions of the same '
                             'track id; 0 = every processed frame '
                             '(default: 1.0)')
    parser.add_argument('--classes', type=str, default=None,
                        help='Comma-separated class ids and/or labels to '
                             'keep (default: all classes)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for the GeoJSON '
                             '(default: next to the input video)')
    parser.add_argument('--srt', type=str, default=None,
                        help='DJI SRT telemetry sidecar for the input video '
                             '(default: auto-detect <video-stem>.srt next '
                             'to it). Attaches per-frame drone position/'
                             'gimbal properties to each feature.')
    parser.add_argument('--debug-video', action='store_true',
                        help='Also save <video-stem>_debug.mp4 with boxes/'
                             'points/labels drawn on top, for a short '
                             'window of the video (for eyeballing whether '
                             'detections look right).')
    parser.add_argument('--debug-video-seconds', type=float, default=20.0,
                        help='Length of the debug video window in seconds '
                             '(default: 20.0)')
    parser.add_argument('--debug-video-start', type=float, default=0.0,
                        help='Start offset of the debug video window in '
                             'seconds (default: 0.0)')
    parser.add_argument('--post-telesto', action='store_true',
                        help='Upload the resulting FeatureCollection to the '
                             'TELESTO backend (default: off). Only meaningful '
                             'once coordinates are geographic — the pixel-'
                             'space output must first go through 3DGS '
                             'raycasting.')
    parser.add_argument('--telesto-base-url', type=str,
                        default=os.environ.get('TELESTO_BASE_URL', ''),
                        help='TELESTO API base URL (or env TELESTO_BASE_URL; '
                             'default: the client\'s built-in production URL)')
    parser.add_argument('-v', '--verbose', action='store_true')

    api_group = parser.add_argument_group(
        'FUTURISED API poll mode (PoC) — poll for new video uploads '
        'instead of processing a local file',
    )
    api_group.add_argument(
        '--poll-api', action='store_true',
        help='Poll the FUTURISED Media Files API for new video uploads '
             '(.mp4/.mov) and process each one as it appears. Proof of '
             'concept: FUTURISED serves uploaded files, not a continuous '
             'live stream, and video support there is unconfirmed.',
    )
    api_group.add_argument(
        '--api-media-key', type=str,
        default=os.environ.get('FUTURISED_MEDIA_API_KEY', ''),
        help='Media Files API key (or env FUTURISED_MEDIA_API_KEY)',
    )
    api_group.add_argument(
        '--api-org-id', type=str,
        default=os.environ.get(
            'FUTURISED_ORG_ID', '66f9f3ae-cd33-4313-b474-ae24e923a185',
        ),
        help='Organisation UUID for the media API (or env FUTURISED_ORG_ID)',
    )
    api_group.add_argument(
        '--api-camera', type=str, default='Wide',
        help='Camera filter: Wide, Zoom, Thermal, or empty for all '
             '(default: Wide)',
    )
    api_group.add_argument(
        '--api-poll-interval', type=float, default=30.0,
        help='Seconds between polls (default: 30)',
    )
    api_group.add_argument(
        '--api-download-dir', type=str, default='./uav_videos',
        help='Local directory for downloaded videos (default: ./uav_videos)',
    )

    args = parser.parse_args()

    if args.poll_api and args.video:
        parser.error('pass either a video file or --poll-api, not both')
    if not args.poll_api and not args.video:
        parser.error('a video file is required unless --poll-api is given')
    if args.poll_api and not args.api_media_key:
        parser.error(
            '--poll-api requires --api-media-key or '
            'env FUTURISED_MEDIA_API_KEY'
        )

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )

    pipeline = UAVPipeline(
        model_path=args.model,
        confidence=args.confidence,
        yolo_imgsz=args.imgsz,
        backend=args.backend,
        seg_config=args.seg_config,
        seg_device=args.seg_device,
        seg_classes=_parse_seg_classes(args.seg_classes),
        seg_min_area=args.seg_min_area,
        geo_dedup_radius_m=args.geo_dedup_radius_m,
        camera_hfov_deg=args.camera_hfov_deg,
    )
    video_kwargs = dict(
        stride=args.stride,
        tracker=args.tracker,
        sample_seconds=args.sample_seconds,
        classes=_parse_class_filter(args.classes),
        debug_video=args.debug_video,
        debug_video_seconds=args.debug_video_seconds,
        debug_video_start_s=args.debug_video_start,
    )

    if args.poll_api:
        client = FuturisedClient(
            media_api_key=args.api_media_key,
            org_id=args.api_org_id,
            download_dir=args.api_download_dir,
        )
        try:
            _poll_api_video(
                pipeline, client,
                poll_interval=args.api_poll_interval,
                camera=args.api_camera,
                output_path=args.output,
                post_telesto=args.post_telesto,
                telesto_base_url=args.telesto_base_url,
                **video_kwargs,
            )
        except KeyboardInterrupt:
            pass
        return

    try:
        collection = pipeline.process_video(
            args.video,
            output_path=args.output or str(Path(args.video).parent),
            srt_path=args.srt,
            **video_kwargs,
        )
    except KeyboardInterrupt:
        return

    if collection is None:
        raise SystemExit(1)

    print(json.dumps(collection['metadata'], indent=2))

    if args.post_telesto:
        _upload_to_telesto(collection, args.telesto_base_url)


if __name__ == '__main__':
    main()
