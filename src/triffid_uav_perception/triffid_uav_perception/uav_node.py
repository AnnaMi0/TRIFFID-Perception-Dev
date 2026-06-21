"""
TRIFFID UAV Perception Node
=============================
Standalone pipeline (no ROS2) that processes DJI drone images:

  1. Load image + extract embedded XMP metadata
  2. Run YOLO segmentation model on the RGB frame
  3. For each detection: project mask/bbox → ground GPS via gimbal geometry
  4. Build GeoJSON FeatureCollection (same schema as UGV output)
  5. Publish to MQTT broker

Usage:
  # Process a single image:
  python -m triffid_uav_perception.uav_node --image photo.jpg

  # Watch a directory for new images:
  python -m triffid_uav_perception.uav_node --watch /path/to/images/

  # Process all images in a directory (batch):
  python -m triffid_uav_perception.uav_node --batch /path/to/images/
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from triffid_uav_perception.metadata import DJIMetadata, extract_metadata
from triffid_uav_perception.geo import (
    CameraIntrinsics,
    get_intrinsics,
    project_mask_to_ground,
    project_bbox_to_ground,
    estimate_object_height,
)
from triffid_uav_perception.api_client import FuturisedClient

try:
    from ultralytics import YOLO
    _HAS_YOLO = True
except ImportError:
    _HAS_YOLO = False

try:
    import paho.mqtt.client as paho_mqtt
    _HAS_PAHO = True
except ImportError:
    _HAS_PAHO = False

log = logging.getLogger('triffid_uav')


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

# Person classes get Point geometry (small, mobile targets)
_POINT_CLASSES = frozenset([
    'first responder', 'citizen', 'military personnel',
])

# Linear structures get LineString
_LINE_CLASSES = frozenset([
    'fence',
])


# ── Video-mode geometry mapping (single source of truth: classes.txt) ──
#
# Used ONLY by the video path (process_video / _track_frame). Each class id
# maps to the "GeoJSON Type" agreed in classes.txt, which decides how many
# boundary pixel points we emit per detection for downstream 3DGS raycasting:
#   Point   → 1 point  (centroid)
#   Line    → 4 points (min-area-rect corners — keeps the structure's height,
#                       not just its ground line)
#   Polygon → 4 points (min-area-rect corners), or a simplified 8–12 pt
#             contour for the large/irregular area classes below.
# This is intentionally separate from the image-mode GeoJSON rules
# (_geometry_type_for_class etc.) so the GeoJSON tests stay untouched;
# aligning the two is future work. Transcribed from classes.txt — edit there
# and mirror here when the mapping changes.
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

# How many points each geometry type yields (legend for output metadata).
_POINTS_PER_GEOMETRY = {
    'Point': 1,
    'Line': 4,
    'Polygon': '4 (compact) or 8–12 (large-area classes)',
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


def _boundary_points(contour_xy, geometry_type: str, class_id: int,
                     bbox=None) -> list:
    """Reduce a detection to a few boundary pixel points for raycasting.

    Parameters
    ----------
    contour_xy : array-like or None
        ``(N, 2)`` mask contour points in original-frame pixels (e.g.
        ``masks.xy[i]``), or None when the model produced no mask.
    geometry_type : str
        ``'Point' | 'Line' | 'Polygon'`` from ``_GEOMETRY_TYPE_BY_ID``.
    class_id : int
        Selects the large-area contour branch for Polygon classes.
    bbox : sequence or None
        ``[x1, y1, x2, y2]`` fallback when no usable contour is available.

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

    if geometry_type == 'Polygon' and class_id in _LARGE_AREA_CLASS_IDS:
        simplified = _simplify_contour(pts)
        if simplified is not None and len(simplified) >= 3:
            return _round(simplified)
        # fall through to the 4-corner min-area-rect on failure

    # Line and compact Polygon → 4 corners of the minimum-area rectangle.
    box = cv2.boxPoints(cv2.minAreaRect(pts))
    return _round(box)


class UAVPipeline:
    """Main UAV perception pipeline.

    Processes images one at a time: extract metadata, run YOLO, project
    to ground GPS, build GeoJSON, publish to MQTT.
    """

    def __init__(
        self,
        model_path: str = 'yolo11n-seg.pt',
        confidence: float = 0.35,
        mqtt_host: str = 'localhost',
        mqtt_port: int = 1883,
        mqtt_topic: str = 'triffid/uav/geojson',
        intrinsics: Optional[CameraIntrinsics] = None,
        yolo_imgsz: int = 1280,
        enable_mqtt: bool = True,
    ):
        self.conf_thresh = confidence
        self.mqtt_topic = mqtt_topic
        self.intrinsics_override = intrinsics
        self.yolo_imgsz = yolo_imgsz
        self._next_id = 1

        # Load YOLO model
        if _HAS_YOLO:
            log.info(f'Loading YOLO model: {model_path}')
            self.model = YOLO(model_path)
            log.info('Model loaded.')
        else:
            self.model = None
            log.error(
                'ultralytics not installed — no detections will be produced. '
                'pip install ultralytics'
            )

        # MQTT client
        self._mqtt = None
        if not enable_mqtt:
            # Video mode and other offline workflows don't publish to MQTT.
            log.info('MQTT disabled (offline mode).')
        elif _HAS_PAHO:
            try:
                self._mqtt = paho_mqtt.Client(
                    paho_mqtt.CallbackAPIVersion.VERSION2,
                    client_id='uav_perception',
                    protocol=paho_mqtt.MQTTv311,
                )
                self._mqtt.connect(mqtt_host, mqtt_port)
                self._mqtt.loop_start()
                log.info(f'MQTT connected: {mqtt_host}:{mqtt_port} → {mqtt_topic}')
            except Exception as e:
                log.warning(f'MQTT connect failed: {e}')
                self._mqtt = None
        else:
            log.warning('paho-mqtt not installed — MQTT disabled.')

    def process_image(self, image_path: str) -> Optional[dict]:
        """Process a single image through the full pipeline.

        Returns the GeoJSON FeatureCollection dict, or None on failure.
        """
        image_path = str(image_path)
        log.info(f'Processing: {image_path}')

        # Step 1: Extract metadata
        try:
            meta = extract_metadata(image_path)
        except ValueError as e:
            log.warning(f'Metadata extraction failed: {e}')
            return None

        # Validate RTK quality
        if meta.rtk_flag < 16:
            log.warning(
                f'Poor GPS quality (rtk_flag={meta.rtk_flag}), '
                f'proceeding with caution'
            )

        log.info(
            f'  Drone: ({meta.lat:.7f}, {meta.lon:.7f}) alt={meta.abs_alt:.1f}m '
            f'gimbal=({meta.gimbal_yaw:.1f}°, {meta.gimbal_pitch:.1f}°) '
            f'LRF={"OK" if meta.lrf_valid else "N/A"}'
        )

        # Step 2: Load image and run YOLO
        cv_image = cv2.imread(image_path)
        if cv_image is None:
            log.error(f'Failed to read image: {image_path}')
            return None

        h, w = cv_image.shape[:2]
        intrinsics = get_intrinsics(w, h, self.intrinsics_override)
        detections = self._detect(cv_image)

        if not detections:
            log.info('  No detections.')
            return None

        log.info(f'  {len(detections)} detections found.')

        # Step 3: Project each detection to ground GPS
        features = []
        for det in detections:
            feature = self._detection_to_feature(det, meta, intrinsics)
            if feature is not None:
                features.append(feature)

        if not features:
            log.info('  No features could be geo-projected.')
            return None

        # Step 4: Build GeoJSON
        geojson = {
            "type": "FeatureCollection",
            "features": features,
        }

        # Step 5: Publish to MQTT
        self._publish_mqtt(geojson)

        log.info(f'  Published {len(features)} features to MQTT.')
        return geojson

    # ── Video mode (pixel-space output for 3DGS raycasting) ──────────
    #
    # Unlike process_image (which geo-projects detections to WGS-84 GPS via
    # DJI XMP metadata), video mode is metadata-free. It runs YOLO with
    # persistent ByteTrack IDs across frames and emits *pixel-level*
    # coordinates only. A downstream consumer raycasts those pixels against
    # a 3D Gaussian Splatting reconstruction to recover real-world
    # coordinates — so no gimbal/GPS geometry is needed here.

    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        stride: int = 5,
        tracker: str = 'bytetrack.yaml',
        sample_seconds: float = 1.0,
        classes: Optional[set] = None,
        detail: str = 'boundary',
    ) -> Optional[dict]:
        """Run detection + tracking over a video, emit pixel-space JSON.

        For every ``stride``-th frame, runs the YOLO-seg model with
        persistent track IDs. Each detection is reduced to a few boundary
        pixel points (``detail='boundary'``) decided by its ``classes.txt``
        geometry type, in the *original* frame resolution (origin = top-left).

        To keep the output small, emission is **deduplicated per track**: a
        given track id is written at most once every ``sample_seconds``.
        Tracking still runs on every ``stride`` frame so ids stay stable; only
        the writing is throttled. Only frames with ≥1 emitted detection are
        written.

        Parameters
        ----------
        video_path : str
            Path to the input video file.
        output_path : str, optional
            Directory to write ``<video-stem>_detections.json`` into.
        stride : int
            Process every Nth frame (1 = every frame).
        tracker : str
            Ultralytics tracker config (``bytetrack.yaml`` or
            ``botsort.yaml``).
        sample_seconds : float
            Minimum seconds between successive emissions of the same track id
            (0 = emit on every processed frame).
        classes : set of int/str, optional
            Allowlist of class ids and/or labels to keep (None = all classes).
        detail : str
            ``'boundary'`` (geometry-aware points) or ``'full'`` (legacy
            centroid + full mask polygon).

        Returns the result dict, or None on failure.
        """
        video_path = str(video_path)
        if self.model is None:
            log.error('No YOLO model loaded — cannot process video.')
            return None
        if stride < 1:
            stride = 1
        if sample_seconds < 0:
            sample_seconds = 0.0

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

        log.info(
            f'Video: {video_path} — {width}x{height} @ {fps:.3f} fps, '
            f'{total} frames. Processing every {stride} frame(s), '
            f'tracker={tracker}.'
        )

        # Fresh tracker state for this video.
        try:
            self.model.predictor = None
        except Exception:
            pass

        frames_out = []
        frame_idx = 0
        processed = 0
        total_dets = 0
        last_emit = {}          # track_id -> timestamp_s of last written record
        t_start = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride == 0:
                detections = self._track_frame(frame, tracker, detail=detail)
                processed += 1

                timestamp_s = round(frame_idx / fps, 3)
                due = []
                for det in detections:
                    if classes is not None and not (
                        det['class_id'] in classes or det['label'] in classes
                    ):
                        continue
                    tid = det['id']
                    last = last_emit.get(tid)
                    # New track, untracked (-1), or enough time elapsed → emit.
                    if (sample_seconds <= 0 or tid < 0 or last is None
                            or timestamp_s - last >= sample_seconds):
                        due.append(det)
                        if tid >= 0:
                            last_emit[tid] = timestamp_s

                if due:
                    total_dets += len(due)
                    frames_out.append({
                        'frame_index': frame_idx,
                        'timestamp_s': timestamp_s,
                        'detections': due,
                    })

                if processed % 100 == 0:
                    elapsed = time.time() - t_start
                    rate = processed / elapsed if elapsed > 0 else 0.0
                    log.info(
                        f'  frame {frame_idx}/{total} '
                        f'({processed} processed, {total_dets} detections, '
                        f'{rate:.1f} proc-fps)'
                    )

            frame_idx += 1

        cap.release()

        result = {
            'video': os.path.basename(video_path),
            'model': getattr(self.model, 'ckpt_path', None) or 'unknown',
            'fps': round(fps, 3),
            'frame_width': width,
            'frame_height': height,
            'total_frames': total,
            'stride': stride,
            'tracker': tracker,
            'confidence': self.conf_thresh,
            'sample_seconds': sample_seconds,
            'detail': detail,
            'classes': (
                sorted(str(c) for c in classes) if classes is not None
                else 'all'
            ),
            'geometry_source': 'classes.txt',
            'points_per_geometry': _POINTS_PER_GEOMETRY,
            'processed_frames': processed,
            'frames_with_detections': len(frames_out),
            'total_detections': total_dets,
            'coordinate_space': (
                'pixels in original frame resolution, origin top-left '
                '(x = column, y = row)'
            ),
            'frames': frames_out,
        }

        elapsed = time.time() - t_start
        log.info(
            f'Done: {processed} frames processed in {elapsed:.1f}s, '
            f'{len(frames_out)} frames with detections, '
            f'{total_dets} total detections.'
        )

        if output_path:
            out = Path(output_path)
            out.mkdir(parents=True, exist_ok=True)
            stem = Path(video_path).stem
            json_path = out / f'{stem}_detections.json'
            json_path.write_text(json.dumps(result, indent=2))
            log.info(f'Saved detections JSON: {json_path}')

        return result

    def _track_frame(self, frame: np.ndarray, tracker: str,
                     detail: str = 'boundary') -> list:
        """Run tracked YOLO-seg on one frame, return pixel-space detections.

        Every detection carries the persistent track ``id``, class
        ``label``/``class_id``, ``confidence``, and ``bbox`` ([x1,y1,x2,y2]).
        The geometry payload depends on ``detail``:

        ``'boundary'`` (default)
            A ``geometry_type`` (from ``classes.txt`` via
            ``_GEOMETRY_TYPE_BY_ID``) and a short ``points`` list — Point→1,
            Line→4, Polygon→4 (or 8–12 for large-area classes) — ready for
            downstream 3DGS raycasting.
        ``'full'``
            The legacy v2.3 record: a ``centroid`` ([cx,cy]) and the full
            ``mask_polygon`` (list of [x,y] contour points, or null when the
            model produced no mask).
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

                det = {
                    'id': track_id,
                    'label': TARGET_CLASSES[cls_id],
                    'class_id': cls_id,
                    'confidence': round(float(boxes.conf[i]), 4),
                    'bbox': bbox,
                }

                if detail == 'full':
                    polygon = None
                    centroid = [round((x1 + x2) / 2.0, 1),
                                round((y1 + y2) / 2.0, 1)]
                    if contour is not None:
                        polygon = [[round(float(px), 1), round(float(py), 1)]
                                   for px, py in contour]
                        # Mask centroid (mean of contour points) — more
                        # representative than the bbox centre.
                        arr = np.asarray(contour, dtype=np.float64)
                        centroid = [round(float(arr[:, 0].mean()), 1),
                                    round(float(arr[:, 1].mean()), 1)]
                    det['centroid'] = centroid
                    det['mask_polygon'] = polygon
                else:
                    geom = _GEOMETRY_TYPE_BY_ID.get(cls_id, 'Polygon')
                    det['geometry_type'] = geom
                    det['points'] = _boundary_points(
                        contour, geom, cls_id, bbox=bbox,
                    )

                detections.append(det)

        return detections

    def _detect(self, cv_image: np.ndarray) -> list:
        """Run YOLO segmentation on an image."""
        if self.model is None:
            return []

        results = self.model(
            cv_image, conf=self.conf_thresh, imgsz=self.yolo_imgsz, verbose=False,
        )
        detections = []
        for r in results:
            masks_data = r.masks
            for i, box in enumerate(r.boxes):
                cls_id = int(box.cls[0])
                if cls_id not in TARGET_CLASSES:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                mask = None
                if masks_data is not None and i < len(masks_data.data):
                    mask = masks_data.data[i].cpu().numpy().astype(bool)
                    h, w = cv_image.shape[:2]
                    if mask.shape != (h, w):
                        mask = cv2.resize(
                            mask.astype(np.uint8), (w, h),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)

                detections.append({
                    'bbox': (float(x1), float(y1), float(x2), float(y2)),
                    'class_id': cls_id,
                    'class_name': TARGET_CLASSES[cls_id],
                    'confidence': float(box.conf[0]),
                    'mask': mask,
                })

        return detections

    def _detection_to_feature(
        self,
        det: dict,
        meta: DJIMetadata,
        intrinsics: CameraIntrinsics,
    ) -> Optional[dict]:
        """Convert a single detection to a GeoJSON Feature."""
        class_name = det['class_name']
        geom_type = self._geometry_type_for_class(class_name)
        mask = det.get('mask')

        # Try mask-based projection first, fall back to bbox
        if mask is not None:
            result = project_mask_to_ground(mask, meta, intrinsics)
        else:
            result = None

        if result is None:
            x1, y1, x2, y2 = det['bbox']
            result = project_bbox_to_ground(x1, y1, x2, y2, meta, intrinsics)

        if result is None:
            return None

        ring, (centre_lon, centre_lat, centre_alt) = result

        # Estimate object height
        height_m = 0.0
        if mask is not None:
            height_m = estimate_object_height(mask, meta, intrinsics)

        # Build geometry based on class type
        if geom_type == 'Point':
            geometry = {
                "type": "Point",
                "coordinates": [centre_lon, centre_lat],
            }
        elif geom_type == 'LineString':
            # Use first and last ring points as the line endpoints
            if len(ring) >= 3:
                mid = len(ring) // 2
                geometry = {
                    "type": "LineString",
                    "coordinates": [ring[0], ring[mid]],
                }
            else:
                geometry = {
                    "type": "Point",
                    "coordinates": [centre_lon, centre_lat],
                }
        else:
            geometry = {
                "type": "Polygon",
                "coordinates": [ring],
            }

        track_id = str(self._next_id)
        self._next_id += 1

        feature = {
            "type": "Feature",
            "id": track_id,
            "geometry": geometry,
            "properties": {
                "class": class_name,
                "id": track_id,
                "confidence": round(det['confidence'], 4),
                "category": _CLASS_CATEGORIES.get(class_name, 'unknown'),
                "detection_type": "seg",
                "source": "uav",
                "local_frame": False,
                "altitude_m": round(centre_alt, 2),
                "height_m": round(height_m, 2),
                "marker-color": _CLASS_COLORS.get(class_name, '#808080'),
                "marker-size": "medium",
                "marker-symbol": _CLASS_SYMBOLS.get(class_name, 'marker'),
            },
        }

        # SimpleStyle extras for Polygon and LineString
        if geometry['type'] == 'Polygon':
            feature["properties"]["stroke"] = feature["properties"]["marker-color"]
            feature["properties"]["stroke-width"] = 2
            feature["properties"]["stroke-opacity"] = 1.0
            feature["properties"]["fill"] = feature["properties"]["marker-color"]
            feature["properties"]["fill-opacity"] = 0.25
        elif geometry['type'] == 'LineString':
            feature["properties"]["stroke"] = feature["properties"]["marker-color"]
            feature["properties"]["stroke-width"] = 2
            feature["properties"]["stroke-opacity"] = 1.0

        return feature

    def _publish_mqtt(self, geojson: dict):
        """Publish GeoJSON to MQTT broker."""
        if self._mqtt is None:
            return
        try:
            self._mqtt.publish(
                self.mqtt_topic,
                json.dumps(geojson),
                qos=0,
            )
        except Exception as e:
            log.warning(f'MQTT publish failed: {e}')

    def shutdown(self):
        """Clean up MQTT connection."""
        if self._mqtt is not None:
            self._mqtt.loop_stop()
            self._mqtt.disconnect()

    @staticmethod
    def _geometry_type_for_class(class_name: str) -> str:
        if class_name in _POINT_CLASSES:
            return 'Point'
        if class_name in _LINE_CLASSES:
            return 'LineString'
        return 'Polygon'


def _process_batch(pipeline: UAVPipeline, image_dir: str,
                   output_dir: Optional[str] = None):
    """Process all images in a directory."""
    img_dir = Path(image_dir)
    extensions = {'.jpg', '.jpeg', '.tif', '.tiff', '.png', '.dng'}
    images = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in extensions
    )

    if not images:
        log.warning(f'No images found in {image_dir}')
        return

    log.info(f'Found {len(images)} images in {image_dir}')
    all_features = []

    for img_path in images:
        geojson = pipeline.process_image(str(img_path))
        if geojson is not None:
            all_features.extend(geojson['features'])

    # Save merged output
    if output_dir and all_features:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        merged = {"type": "FeatureCollection", "features": all_features}
        merged_path = out / 'geojson_merged.json'
        merged_path.write_text(json.dumps(merged, indent=2))
        log.info(f'Saved merged GeoJSON: {merged_path} ({len(all_features)} features)')


def _watch_directory(pipeline: UAVPipeline, watch_dir: str,
                     poll_interval: float = 2.0):
    """Watch a directory for new images and process them as they appear."""
    img_dir = Path(watch_dir)
    extensions = {'.jpg', '.jpeg', '.tif', '.tiff', '.png', '.dng'}
    processed = set()

    log.info(f'Watching {watch_dir} for new images (poll every {poll_interval}s)...')

    while True:
        try:
            current = set(
                p for p in img_dir.iterdir()
                if p.suffix.lower() in extensions
            )
            new_files = sorted(current - processed)
            for img_path in new_files:
                # Small delay to ensure file is fully written
                time.sleep(0.5)
                pipeline.process_image(str(img_path))
                processed.add(img_path)

            time.sleep(poll_interval)
        except KeyboardInterrupt:
            break

    log.info('Watch stopped.')


def _poll_api(pipeline: UAVPipeline, client: FuturisedClient,
              poll_interval: float = 10.0, camera: str = 'Wide',
              output_dir: Optional[str] = None):
    """Poll the FUTURISED API for new images and process them.

    Checks for new image uploads at ``poll_interval`` seconds.
    Downloads new images, processes them through the pipeline, and
    optionally saves merged GeoJSON output.

    Parameters
    ----------
    pipeline : UAVPipeline
        The perception pipeline instance.
    client : FuturisedClient
        Configured API client.
    poll_interval : float
        Seconds between API polls.
    camera : str
        Camera filter (e.g. 'Wide'). Empty string for all cameras.
    output_dir : str, optional
        Directory to save merged GeoJSON output.
    """
    log.info(
        f'Polling FUTURISED API every {poll_interval}s '
        f'(camera={camera or "all"}) ...'
    )
    all_features = []

    while True:
        try:
            new_images = client.poll_new_images(camera_filter=camera)
            for img_path in new_images:
                geojson = pipeline.process_image(str(img_path))
                if geojson is not None:
                    all_features.extend(geojson['features'])

            time.sleep(poll_interval)
        except KeyboardInterrupt:
            break

    # Save merged output
    if output_dir and all_features:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        merged = {"type": "FeatureCollection", "features": all_features}
        merged_path = out / 'geojson_merged.json'
        merged_path.write_text(json.dumps(merged, indent=2))
        log.info(f'Saved merged GeoJSON: {merged_path} ({len(all_features)} features)')

    log.info('API polling stopped.')


def main():
    parser = argparse.ArgumentParser(
        description='TRIFFID UAV Perception Pipeline',
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--image', type=str, help='Process a single image')
    mode.add_argument('--batch', type=str, help='Process all images in directory')
    mode.add_argument('--watch', type=str, help='Watch directory for new images')
    mode.add_argument('--video', type=str,
                      help='Process a video file → pixel-space detections '
                           'JSON (metadata-free, for 3DGS raycasting)')
    mode.add_argument('--poll-api', action='store_true',
                      help='Poll FUTURISED API for new drone images')

    parser.add_argument('--model', type=str, default='yolo11n-seg.pt',
                        help='YOLO model path (default: yolo11n-seg.pt)')
    parser.add_argument('--confidence', type=float, default=0.35,
                        help='Detection confidence threshold (default: 0.35)')
    parser.add_argument('--mqtt-host', type=str, default='localhost')
    parser.add_argument('--mqtt-port', type=int, default=1883)
    parser.add_argument('--mqtt-topic', type=str, default='triffid/uav/geojson')
    parser.add_argument('--imgsz', type=int, default=1280,
                        help='YOLO input size (default: 1280)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for saved GeoJSON (batch mode) '
                             'or detections JSON (video mode)')
    parser.add_argument('-v', '--verbose', action='store_true')

    # Video mode options
    video_group = parser.add_argument_group('Video mode options')
    video_group.add_argument('--stride', type=int, default=5,
                             help='Process every Nth video frame (default: 5)')
    video_group.add_argument('--tracker', type=str, default='bytetrack.yaml',
                             help='Ultralytics tracker config: bytetrack.yaml '
                                  'or botsort.yaml (default: bytetrack.yaml)')
    video_group.add_argument('--sample-seconds', type=float, default=1.0,
                             help='Min seconds between emissions of the same '
                                  'track id; 0 = every processed frame '
                                  '(default: 1.0)')
    video_group.add_argument('--full-mask', action='store_true',
                             help='Emit legacy full mask polygons + centroid '
                                  'instead of geometry-aware boundary points')
    video_group.add_argument('--classes', type=str, default=None,
                             help='Comma-separated class ids and/or labels to '
                                  'keep (default: all classes)')

    # FUTURISED API options
    api_group = parser.add_argument_group('FUTURISED API options')
    api_group.add_argument(
        '--api-media-key', type=str,
        default=os.environ.get('FUTURISED_MEDIA_API_KEY', ''),
        help='Media Files API key (or env FUTURISED_MEDIA_API_KEY)',
    )
    api_group.add_argument(
        '--api-org-id', type=str,
        default=os.environ.get(
            'FUTURISED_ORG_ID',
            '66f9f3ae-cd33-4313-b474-ae24e923a185',
        ),
        help='Organisation UUID for media API (or env FUTURISED_ORG_ID)',
    )
    api_group.add_argument(
        '--api-telemetry-token', type=str,
        default=os.environ.get('FUTURISED_TELEMETRY_TOKEN', ''),
        help='Telemetry API bearer token (or env FUTURISED_TELEMETRY_TOKEN)',
    )
    api_group.add_argument(
        '--api-telemetry-project', type=str, default='Triffid_test',
        help='Telemetry project name (default: Triffid_test)',
    )
    api_group.add_argument(
        '--api-poll-interval', type=float, default=10.0,
        help='Seconds between API polls (default: 10)',
    )
    api_group.add_argument(
        '--api-camera', type=str, default='Wide',
        help='Camera filter: Wide, Zoom, Thermal, or empty for all (default: Wide)',
    )
    api_group.add_argument(
        '--api-download-dir', type=str, default='./uav_images',
        help='Local directory for downloaded images (default: ./uav_images)',
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )

    pipeline = UAVPipeline(
        model_path=args.model,
        confidence=args.confidence,
        mqtt_host=args.mqtt_host,
        mqtt_port=args.mqtt_port,
        mqtt_topic=args.mqtt_topic,
        yolo_imgsz=args.imgsz,
        # Video mode is offline (pixel-space JSON only) — no MQTT needed.
        enable_mqtt=not bool(args.video),
    )

    try:
        if args.image:
            result = pipeline.process_image(args.image)
            if result:
                print(json.dumps(result, indent=2))
        elif args.batch:
            _process_batch(pipeline, args.batch, args.output)
        elif args.watch:
            _watch_directory(pipeline, args.watch)
        elif args.video:
            class_filter = None
            if args.classes:
                class_filter = set()
                for tok in args.classes.split(','):
                    tok = tok.strip()
                    if not tok:
                        continue
                    # Accept either numeric ids or class labels.
                    class_filter.add(int(tok) if tok.isdigit() else tok.lower())
            result = pipeline.process_video(
                args.video,
                output_path=args.output,
                stride=args.stride,
                tracker=args.tracker,
                sample_seconds=args.sample_seconds,
                classes=class_filter,
                detail='full' if args.full_mask else 'boundary',
            )
            if result is not None:
                print(json.dumps({
                    k: v for k, v in result.items() if k != 'frames'
                }, indent=2))
        elif args.poll_api:
            if not args.api_media_key:
                parser.error(
                    '--poll-api requires --api-media-key or '
                    'env FUTURISED_MEDIA_API_KEY'
                )
            client = FuturisedClient(
                media_api_key=args.api_media_key,
                org_id=args.api_org_id,
                telemetry_token=args.api_telemetry_token or None,
                telemetry_project=args.api_telemetry_project,
                download_dir=args.api_download_dir,
            )
            _poll_api(
                pipeline, client,
                poll_interval=args.api_poll_interval,
                camera=args.api_camera,
                output_dir=args.output,
            )
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.shutdown()


if __name__ == '__main__':
    main()
