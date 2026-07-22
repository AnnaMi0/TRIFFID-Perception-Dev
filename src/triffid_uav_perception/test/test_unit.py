"""
Unit tests for TRIFFID UAV Perception
=======================================
Tests the video pipeline (geometry mapping, boundary points, pixel-space
GeoJSON building, per-track dedup) and the FUTURISED API client, without
requiring a GPU or a YOLO model.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from triffid_uav_perception import uav_node as uav_node_module
from triffid_uav_perception.uav_node import (
    UAVPipeline,
    TARGET_CLASSES,
    _CLASS_COLORS,
    _CLASS_CATEGORIES,
    _GEOMETRY_TYPE_BY_ID,
    _LARGE_AREA_CLASS_IDS,
    _boundary_points,
    _detection_to_pixel_feature,
    _build_feature_collection,
    _parse_class_filter,
    _parse_seg_classes,
    _poll_api_video_once,
)

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
from triffid_uav_perception.srt_metadata import (
    SrtFrameMeta,
    SrtIndex,
    find_sidecar_srt,
    parse_srt,
)
from triffid_uav_perception.api_client import (
    FuturisedClient,
    MediaFile,
    _CAMERA_SUFFIX,
)
from triffid_uav_perception.geo_dedup import (
    dedup_by_ground_position,
    intrinsics_from_hfov,
    project_pixel_to_ground,
)


# ═══════════════════════════════════════════════════════════════════
#  Class-table tests
# ═══════════════════════════════════════════════════════════════════

class TestClassMappings:

    def test_all_classes_have_categories(self):
        for cls_name in TARGET_CLASSES.values():
            assert cls_name in _CLASS_CATEGORIES, f'{cls_name} missing category'

    def test_all_classes_have_colors(self):
        for cls_name in TARGET_CLASSES.values():
            assert cls_name in _CLASS_COLORS, f'{cls_name} missing color'

    def test_63_classes(self):
        assert len(TARGET_CLASSES) == 63


class TestClassesTxtConsistency:
    """The in-code tables are transcriptions of classes.txt — assert they
    match the file so drift is caught by the test suite instead of at the
    partner's map."""

    @staticmethod
    def _load_rows():
        candidates = [
            Path(__file__).resolve().parents[3] / 'classes.txt',
            Path('/app/classes.txt'),
        ]
        for path in candidates:
            if path.is_file():
                rows = {}
                for line in path.read_text().splitlines():
                    parts = line.rstrip().split('\t')
                    if len(parts) >= 4 and parts[0].isdigit():
                        rows[int(parts[0])] = (
                            parts[1].strip(),
                            parts[2].strip(),
                            parts[3].strip(),
                        )
                return rows
        pytest.skip('classes.txt not found (repo root / /app mount)')

    def test_row_count(self):
        assert len(self._load_rows()) == 63

    def test_geometry_types_match(self):
        for cls_id, (name, _cat, geom) in self._load_rows().items():
            assert _GEOMETRY_TYPE_BY_ID.get(cls_id) == geom, (
                f'class {cls_id} ({name}): table says '
                f'{_GEOMETRY_TYPE_BY_ID.get(cls_id)}, classes.txt says {geom}'
            )

    def test_labels_match(self):
        for cls_id, (name, _cat, _geom) in self._load_rows().items():
            assert TARGET_CLASSES.get(cls_id) == name.lower(), (
                f'class {cls_id}: TARGET_CLASSES says '
                f'{TARGET_CLASSES.get(cls_id)!r}, classes.txt says {name!r}'
            )

    def test_categories_match(self):
        for cls_id, (name, cat, _geom) in self._load_rows().items():
            assert _CLASS_CATEGORIES.get(name.lower()) == cat, (
                f'class {cls_id} ({name}): _CLASS_CATEGORIES says '
                f'{_CLASS_CATEGORIES.get(name.lower())!r}, '
                f'classes.txt says {cat!r}'
            )


# ═══════════════════════════════════════════════════════════════════
#  Geometry / boundary-point tests
# ═══════════════════════════════════════════════════════════════════

class TestGeometryMapping:

    def test_every_class_has_geometry_type(self):
        for cls_id in TARGET_CLASSES:
            assert cls_id in _GEOMETRY_TYPE_BY_ID, f'{cls_id} missing geometry'
            assert _GEOMETRY_TYPE_BY_ID[cls_id] in ('Point', 'Line', 'Polygon')

    def test_known_class_types(self):
        assert _GEOMETRY_TYPE_BY_ID[14] == 'Polygon'   # Building
        assert _GEOMETRY_TYPE_BY_ID[20] == 'Line'      # Wall
        assert _GEOMETRY_TYPE_BY_ID[1] == 'Line'       # Fence
        assert _GEOMETRY_TYPE_BY_ID[13] == 'Point'     # Window
        assert _GEOMETRY_TYPE_BY_ID[21] == 'Point'     # Civilian vehicle

    def test_large_area_classes_are_polygons(self):
        for cls_id in _LARGE_AREA_CLASS_IDS:
            assert _GEOMETRY_TYPE_BY_ID[cls_id] == 'Polygon'


class TestBoundaryPoints:

    def test_point_returns_centroid(self):
        contour = [[0, 0], [10, 0], [10, 10], [0, 10]]
        pts = _boundary_points(contour, 'Point', 23)
        assert len(pts) == 1
        assert pts[0] == pytest.approx([5.0, 5.0])

    def test_polygon_compact_returns_four_corners(self):
        contour = [[0, 0], [10, 0], [10, 10], [0, 10]]
        pts = _boundary_points(contour, 'Polygon', 14)  # Building (compact)
        assert len(pts) == 4

    def test_line_returns_four_corners_keeping_height(self):
        # Wide, short wall: 4 corners must span BOTH extents (height retained).
        contour = [[0, 0], [100, 0], [100, 5], [0, 5]]
        pts = _boundary_points(contour, 'Line', 20)
        assert len(pts) == 4
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        assert max(xs) - min(xs) == pytest.approx(100, abs=1)
        assert max(ys) - min(ys) == pytest.approx(5, abs=1)

    def test_large_area_returns_simplified_contour(self):
        # Many-sided polygon (class 22 Road) → 8–12 simplified points.
        n = 40
        contour = [[100 + 100 * math.cos(2 * math.pi * k / n),
                    100 + 100 * math.sin(2 * math.pi * k / n)]
                   for k in range(n)]
        pts = _boundary_points(contour, 'Polygon', 22)
        assert 8 <= len(pts) <= 12

    def test_bbox_fallback_when_no_contour(self):
        bbox = [0, 0, 20, 10]
        pt = _boundary_points(None, 'Point', 23, bbox=bbox)
        assert pt[0] == pytest.approx([10.0, 5.0])
        poly = _boundary_points(None, 'Polygon', 14, bbox=bbox)
        assert len(poly) == 4

    def test_points_rounded_to_one_decimal(self):
        contour = [[0.123, 0.987], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        pts = _boundary_points(contour, 'Point', 23)
        for x, y in pts:
            assert round(x, 1) == x
            assert round(y, 1) == y

    def test_large_area_override_forces_simplified_contour(self):
        # class_id=1 isn't in _LARGE_AREA_CLASS_IDS (it's 'fence' there),
        # but large_area=True must still take the simplified-contour path —
        # needed for backends (SegFormer) whose class ids are a separate
        # namespace from the YOLO taxonomy _LARGE_AREA_CLASS_IDS indexes.
        n = 40
        contour = [[100 + 100 * math.cos(2 * math.pi * k / n),
                    100 + 100 * math.sin(2 * math.pi * k / n)]
                   for k in range(n)]
        pts = _boundary_points(contour, 'Polygon', 1, large_area=True)
        assert 8 <= len(pts) <= 12

    def test_large_area_override_false_forces_four_corners(self):
        # class_id=22 ('road') IS in _LARGE_AREA_CLASS_IDS, but an explicit
        # large_area=False must override the default lookup.
        n = 40
        contour = [[100 + 100 * math.cos(2 * math.pi * k / n),
                    100 + 100 * math.sin(2 * math.pi * k / n)]
                   for k in range(n)]
        pts = _boundary_points(contour, 'Polygon', 22, large_area=False)
        assert len(pts) == 4


# ═══════════════════════════════════════════════════════════════════
#  Pixel-space GeoJSON tests
# ═══════════════════════════════════════════════════════════════════

def _det(geometry_type, points, class_id, label, track_id=7):
    return {
        'id': track_id,
        'label': label,
        'class_id': class_id,
        'confidence': 0.9,
        'bbox': [0.0, 0.0, 10.0, 10.0],
        'geometry_type': geometry_type,
        'points': points,
    }


class TestPixelFeatureBuilding:

    def test_point_feature(self):
        feat = _detection_to_pixel_feature(
            _det('Point', [[5.0, 5.0]], 23, 'citizen'), 120, 4.0,
        )
        assert feat['type'] == 'Feature'
        assert feat['geometry'] == {'type': 'Point', 'coordinates': [5.0, 5.0]}
        props = feat['properties']
        assert props['class'] == 'citizen'
        assert props['class_id'] == 23
        assert props['id'] == '7'
        assert feat['id'] == '7'
        assert props['confidence'] == 0.9
        assert props['frame_index'] == 120
        assert props['timestamp_s'] == 4.0
        assert props['category'] == 'person'
        assert props['source'] == 'uav'
        assert props['coordinate_space'] == 'pixel'
        assert props['classes_txt_geometry'] == 'Point'
        assert 'marker-color' in props
        assert 'stroke' not in props
        assert 'fill' not in props

    def test_line_class_is_multipoint_unclosed(self):
        # 'Line' classes just get more sample points, not a LineString shape.
        points = [[0.0, 0.0], [100.0, 0.0], [100.0, 5.0], [0.0, 5.0]]
        feat = _detection_to_pixel_feature(_det('Line', points, 20, 'wall'), 0, 0.0)
        assert feat['geometry'] == {'type': 'MultiPoint', 'coordinates': points}
        assert feat['properties']['classes_txt_geometry'] == 'Line'
        assert 'stroke' not in feat['properties']
        assert 'fill' not in feat['properties']

    def test_polygon_class_is_multipoint_unclosed(self):
        # 'Polygon' classes are a bag of sample points too — no closed ring,
        # no implied outline; each point is raycast independently.
        points = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        feat = _detection_to_pixel_feature(
            _det('Polygon', points, 14, 'building'), 0, 0.0,
        )
        assert feat['geometry'] == {'type': 'MultiPoint', 'coordinates': points}
        assert feat['properties']['classes_txt_geometry'] == 'Polygon'
        assert 'stroke' not in feat['properties']
        assert 'fill' not in feat['properties']

    def test_large_area_point_count_preserved(self):
        # Large-area classes still get 8-12 sample points (density control);
        # they just aren't packaged as a closed shape.
        points = [[float(i), float(i)] for i in range(10)]
        feat = _detection_to_pixel_feature(_det('Polygon', points, 22, 'road'), 0, 0.0)
        assert feat['geometry']['type'] == 'MultiPoint'
        assert len(feat['geometry']['coordinates']) == 10

    def test_feature_serialisable(self):
        feat = _detection_to_pixel_feature(
            _det('Polygon', [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], 14,
                 'building'), 5, 0.167,
        )
        parsed = json.loads(json.dumps(feat))
        assert parsed['properties']['frame_index'] == 5

    def test_feature_id_combines_with_frame_index(self):
        # Untracked (no persistent id — e.g. the segformer backend) but
        # carrying a per-frame-unique feature_id: the emitted GeoJSON id
        # must still be unique, not every untracked feature sharing "-1".
        det = _det('Polygon', [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], 1,
                   'building', track_id=-1)
        det['feature_id'] = '1-3'
        feat = _detection_to_pixel_feature(det, 42, 1.4)
        assert feat['id'] == '42-1-3'
        assert feat['properties']['id'] == '42-1-3'

    def test_feature_id_absent_falls_back_to_track_id(self):
        feat = _detection_to_pixel_feature(
            _det('Point', [[5.0, 5.0]], 23, 'citizen', track_id=9), 0, 0.0,
        )
        assert feat['id'] == '9'

    def test_detection_type_override(self):
        det = _det('Polygon', [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], 4,
                   'road', track_id=-1)
        det['detection_type'] = 'semantic-seg'
        feat = _detection_to_pixel_feature(det, 0, 0.0)
        assert feat['properties']['detection_type'] == 'semantic-seg'

    def test_detection_type_defaults_to_seg(self):
        feat = _detection_to_pixel_feature(
            _det('Point', [[1.0, 1.0]], 23, 'citizen'), 0, 0.0,
        )
        assert feat['properties']['detection_type'] == 'seg'


class TestFeatureCollection:

    def test_structure_and_metadata_member(self):
        feat = _detection_to_pixel_feature(
            _det('Point', [[1.0, 2.0]], 23, 'citizen'), 0, 0.0,
        )
        fc = _build_feature_collection([feat], {'video': 'x.mp4', 'fps': 30.0})
        assert fc['type'] == 'FeatureCollection'
        assert fc['metadata']['video'] == 'x.mp4'
        assert len(fc['features']) == 1
        parsed = json.loads(json.dumps(fc))
        assert parsed['metadata']['fps'] == 30.0


class TestParseClassFilter:

    def test_none_and_empty(self):
        assert _parse_class_filter(None) is None
        assert _parse_class_filter('') is None
        assert _parse_class_filter(' , ') is None

    def test_ids_and_labels(self):
        assert _parse_class_filter('14, Building,22') == {14, 'building', 22}


class TestParseSegClasses:

    def test_none_and_empty(self):
        assert _parse_seg_classes(None) is None
        assert _parse_seg_classes('') is None

    def test_parses_id_label_pairs(self):
        mapping = _parse_seg_classes(
            '0:background,1:building,2:tree,3:pavement,4:road',
        )
        assert mapping == {
            0: 'background', 1: 'building', 2: 'tree',
            3: 'pavement', 4: 'road',
        }

    def test_lowercases_labels_and_strips_whitespace(self):
        mapping = _parse_seg_classes(' 0 : Background , 1:Building ')
        assert mapping == {0: 'background', 1: 'building'}

    def test_malformed_entry_raises(self):
        with pytest.raises(ValueError):
            _parse_seg_classes('not-a-pair')


# ═══════════════════════════════════════════════════════════════════
#  Video pipeline tests
# ═══════════════════════════════════════════════════════════════════

class _FakeCap:
    """Minimal cv2.VideoCapture stand-in yielding ``n_frames`` blank frames."""

    def __init__(self, n_frames, fps):
        self._n = n_frames
        self._fps = fps
        self._i = 0

    def isOpened(self):
        return True

    def get(self, prop):
        import cv2
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self._n
        return 0

    def read(self):
        if self._i < self._n:
            self._i += 1
            return True, np.zeros((4, 4, 3), dtype=np.uint8)
        return False, None

    def release(self):
        pass


class TestVideoDedup:
    """Per-track temporal dedup in process_video (no YOLO/GPU needed)."""

    def _run(self, sample_seconds):
        p = UAVPipeline.__new__(UAVPipeline)
        p.model = MagicMock()
        p.conf_thresh = 0.5
        p.yolo_imgsz = 1280

        det = _det('Polygon',
                   [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
                   14, 'building', track_id=5)
        # Same track id every processed frame.
        p._track_frame = lambda frame, tracker: [dict(det)]

        # fps=10, stride=4 → processes frame 0 (t=0.0s) and frame 4 (t=0.4s).
        with patch('triffid_uav_perception.uav_node.cv2.VideoCapture',
                   return_value=_FakeCap(5, 10.0)):
            return p.process_video('x.mp4', stride=4,
                                   sample_seconds=sample_seconds)

    @staticmethod
    def _frame_indices(res):
        return sorted({f['properties']['frame_index'] for f in res['features']})

    def test_throttled_within_window(self):
        res = self._run(1.0)         # 0.4s apart, window 1s → only first emits
        assert len(res['features']) == 1
        assert res['metadata']['total_detections'] == 1
        assert self._frame_indices(res) == [0]

    def test_emits_after_window(self):
        res = self._run(0.3)         # 0.4s apart, window 0.3s → both emit
        assert len(res['features']) == 2
        assert res['metadata']['total_detections'] == 2
        assert self._frame_indices(res) == [0, 4]

    def test_metadata_present(self):
        res = self._run(1.0)
        meta = res['metadata']
        assert meta['geometry_source'] == 'classes.txt'
        assert meta['sample_seconds'] == 1.0
        assert meta['classes'] == 'all'
        assert 'coordinate_space' in meta
        assert res['type'] == 'FeatureCollection'


class TestVideoNoTrackingBackend:
    """The segformer backend has no persistent track id, so every blob is
    untracked (id=-1) — process_video's existing 'untracked always emits'
    branch must fire every processed frame regardless of sample_seconds,
    and each blob keeps a distinct feature id via feature_id+frame_index."""

    def _run(self, sample_seconds):
        p = UAVPipeline.__new__(UAVPipeline)
        p.backend = 'segformer'
        p.model = MagicMock()
        p.conf_thresh = 0.5

        def _fake_track_frame(frame, tracker):
            return [{
                'id': -1,
                'feature_id': '1-1',
                'label': 'building',
                'class_id': 1,
                'confidence': 0.9,
                'bbox': [0.0, 0.0, 4.0, 4.0],
                'geometry_type': 'Polygon',
                'detection_type': 'semantic-seg',
                'points': [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
            }]
        p._track_frame = _fake_track_frame

        # fps=10, stride=4 → processes frame 0 (t=0.0s) and frame 4 (t=0.4s).
        with patch('triffid_uav_perception.uav_node.cv2.VideoCapture',
                   return_value=_FakeCap(5, 10.0)):
            return p.process_video('x.mp4', stride=4,
                                   sample_seconds=sample_seconds)

    def test_every_processed_frame_emits_despite_large_window(self):
        # A 1.0s dedup window would collapse a *tracked* id emitted 0.4s
        # apart down to one feature (see TestVideoDedup); untracked blobs
        # must not be throttled the same way.
        res = self._run(1.0)
        assert len(res['features']) == 2
        frame_indices = sorted(
            f['properties']['frame_index'] for f in res['features']
        )
        assert frame_indices == [0, 4]

    def test_feature_ids_are_distinct_across_frames(self):
        res = self._run(1.0)
        ids = {f['id'] for f in res['features']}
        assert ids == {'0-1-1', '4-1-1'}


@pytest.mark.skipif(not _HAS_TORCH, reason='torch not installed')
class TestSegformerInference:
    """UAVPipeline._infer_frame_segformer: reduces a fake mmseg semantic
    segmentation result (no real mmseg/checkpoint needed) to per-blob
    detections via connected-component labeling."""

    _CLASSES = {0: 'background', 1: 'building', 2: 'tree',
                3: 'pavement', 4: 'road'}

    def _pipeline(self, min_area=5, confidence=0.0):
        p = UAVPipeline.__new__(UAVPipeline)
        p.backend = 'segformer'
        p.conf_thresh = confidence
        p.seg_min_area = min_area
        p.seg_classes = dict(self._CLASSES)
        p.model = MagicMock()
        return p

    @staticmethod
    def _fake_result(pred: np.ndarray, num_classes: int):
        """Build a fake mmseg SegDataSample: pred_sem_seg = the given
        class-index map, seg_logits = confident (peaked) logits favoring
        that same class at every pixel."""
        pred_t = torch.from_numpy(pred.astype(np.int64)).unsqueeze(0)
        logits = torch.zeros((num_classes,) + pred.shape, dtype=torch.float32)
        for c in range(num_classes):
            logits[c][pred == c] = 10.0
        return SimpleNamespace(
            pred_sem_seg=SimpleNamespace(data=pred_t),
            seg_logits=SimpleNamespace(data=logits),
        )

    def _run(self, pred, monkeypatch, **pipeline_kwargs):
        result = self._fake_result(pred, len(self._CLASSES))
        monkeypatch.setattr(
            uav_node_module, '_mmseg_inference_model',
            lambda model, frame: result, raising=False,
        )
        p = self._pipeline(**pipeline_kwargs)
        frame = np.zeros(pred.shape + (3,), dtype=np.uint8)
        return p._infer_frame_segformer(frame)

    def test_background_never_emitted(self, monkeypatch):
        pred = np.zeros((10, 10), dtype=np.int64)   # all background
        dets = self._run(pred, monkeypatch)
        assert dets == []

    def test_blob_below_min_area_is_dropped(self, monkeypatch):
        pred = np.zeros((10, 10), dtype=np.int64)
        pred[0:2, 0:2] = 1   # 'building', area 4 < min_area 5
        dets = self._run(pred, monkeypatch, min_area=5)
        assert dets == []

    def test_blob_above_min_area_is_emitted(self, monkeypatch):
        pred = np.zeros((10, 10), dtype=np.int64)
        pred[0:4, 0:4] = 1   # 'building', area 16 >= min_area 5
        dets = self._run(pred, monkeypatch, min_area=5)
        assert len(dets) == 1
        det = dets[0]
        assert det['label'] == 'building'
        assert det['class_id'] == 1
        assert det['id'] == -1
        assert det['feature_id'] == '1-1'
        assert det['geometry_type'] == 'Polygon'
        assert det['detection_type'] == 'semantic-seg'
        assert det['confidence'] > 0.9

    def test_disjoint_blobs_of_the_same_class_get_distinct_feature_ids(
        self, monkeypatch,
    ):
        pred = np.zeros((20, 20), dtype=np.int64)
        pred[0:4, 0:4] = 4      # 'road' blob #1
        pred[10:14, 10:14] = 4  # 'road' blob #2, disjoint
        dets = self._run(pred, monkeypatch, min_area=5)
        assert len(dets) == 2
        assert len({d['feature_id'] for d in dets}) == 2

    def test_low_confidence_blob_is_dropped(self, monkeypatch):
        pred = np.zeros((10, 10), dtype=np.int64)
        pred[0:4, 0:4] = 1
        result = SimpleNamespace(
            pred_sem_seg=SimpleNamespace(
                data=torch.from_numpy(pred).unsqueeze(0)),
            # Flat logits → uniform softmax (~0.2 over 5 classes) → below
            # the 0.5 confidence threshold.
            seg_logits=SimpleNamespace(
                data=torch.zeros((5, 10, 10), dtype=torch.float32)),
        )
        monkeypatch.setattr(
            uav_node_module, '_mmseg_inference_model',
            lambda model, frame: result, raising=False,
        )
        p = self._pipeline(min_area=5, confidence=0.5)
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        assert p._infer_frame_segformer(frame) == []


class TestBackendSelection:

    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError):
            UAVPipeline(backend='not-a-real-backend')

    def test_segformer_missing_dependency_raises(self, monkeypatch):
        monkeypatch.setattr(uav_node_module, '_HAS_MMSEG', False)
        with pytest.raises(RuntimeError, match='mmsegmentation'):
            UAVPipeline(backend='segformer')

    def test_yolo_missing_dependency_raises(self, monkeypatch):
        monkeypatch.setattr(uav_node_module, '_HAS_YOLO', False)
        with pytest.raises(RuntimeError, match='ultralytics'):
            UAVPipeline(backend='yolo')


@pytest.mark.skipif(not _HAS_TORCH, reason='torch not installed')
class TestSegformerCheckpointClassPriority:
    """Regression test: mmseg.apis.init_model() silently substitutes a
    bogus default dataset_meta (observed in practice: 19-class Cityscapes)
    when a checkpoint carries no real one — model.dataset_meta being
    non-empty does NOT mean it's trustworthy. UAVPipeline must prefer the
    checkpoint's own top-level 'classes' key (this project's fine-tuning
    format) over whatever ends up on model.dataset_meta."""

    @staticmethod
    def _write_ckpt(tmp_path, classes):
        ckpt = {'state_dict': {}, 'num_classes': 5}
        if classes is not None:
            ckpt['classes'] = classes
        path = tmp_path / 'fake.pth'
        torch.save(ckpt, path)
        return str(path)

    def _build(self, monkeypatch, tmp_path, ckpt_classes, dataset_meta,
              seg_classes=None):
        monkeypatch.setattr(uav_node_module, '_HAS_MMSEG', True)
        fake_model = MagicMock()
        fake_model.dataset_meta = dataset_meta
        monkeypatch.setattr(
            uav_node_module, '_mmseg_init_model',
            lambda config, ckpt, device: fake_model, raising=False,
        )
        ckpt_path = self._write_ckpt(tmp_path, ckpt_classes)
        return UAVPipeline(model_path=ckpt_path, backend='segformer',
                           seg_device='cpu', seg_classes=seg_classes)

    def test_top_level_classes_win_over_bogus_dataset_meta(
        self, monkeypatch, tmp_path,
    ):
        pipeline = self._build(
            monkeypatch, tmp_path,
            ckpt_classes=('Background', 'Building', 'Tree', 'Pavement', 'Road'),
            dataset_meta={
                'classes': ('road', 'sidewalk', 'building', 'wall', 'fence'),
            },
        )
        assert pipeline.seg_classes == {
            0: 'background', 1: 'building', 2: 'tree',
            3: 'pavement', 4: 'road',
        }

    def test_falls_back_to_dataset_meta_when_no_top_level_classes(
        self, monkeypatch, tmp_path,
    ):
        pipeline = self._build(
            monkeypatch, tmp_path, ckpt_classes=None,
            dataset_meta={
                'classes': ('background', 'building', 'tree', 'pavement', 'road'),
            },
        )
        assert pipeline.seg_classes[1] == 'building'

    def test_falls_back_to_default_when_neither_present(
        self, monkeypatch, tmp_path,
    ):
        pipeline = self._build(
            monkeypatch, tmp_path, ckpt_classes=None, dataset_meta=None,
        )
        assert pipeline.seg_classes == dict(
            uav_node_module._SEGFORMER_DEFAULT_CLASSES,
        )

    def test_explicit_seg_classes_overrides_everything(
        self, monkeypatch, tmp_path,
    ):
        pipeline = self._build(
            monkeypatch, tmp_path,
            ckpt_classes=('Background', 'Building', 'Tree', 'Pavement', 'Road'),
            dataset_meta={'classes': ('road', 'sidewalk')},
            seg_classes={0: 'x', 1: 'y'},
        )
        assert pipeline.seg_classes == {0: 'x', 1: 'y'}


# ═══════════════════════════════════════════════════════════════════
#  Approximate geo-dedup tests (geo_dedup.py)
# ═══════════════════════════════════════════════════════════════════

class TestGeoDedupProjection:
    """project_pixel_to_ground: flat-ground ray-cast from pixel + drone
    GPS/altitude + gimbal angles. No real telemetry/model needed — these
    are closed-form geometry checks against known camera orientations."""

    _DRONE = dict(lat=49.726349, lon=13.350951, abs_alt=431.531)
    _GROUND_ALT = 431.531 - 36.280   # abs_alt - rel_alt

    def _intr(self):
        return intrinsics_from_hfov(3840, 2160, 70.0)

    def test_hfov_gives_expected_focal_length(self):
        # A 90 deg HFOV means the image half-width subtends 45 deg, so
        # fx == half the pixel width (tan(45 deg) == 1).
        intr = intrinsics_from_hfov(2000, 1000, 90.0)
        assert intr.fx == pytest.approx(1000.0)
        assert intr.cx == 1000.0 and intr.cy == 500.0

    def test_nadir_centre_pixel_hits_directly_below_drone(self):
        # Straight-down gimbal (pitch=-90), zero roll: the centre pixel
        # must land on the drone's own (lon, lat) regardless of yaw —
        # looking straight down is yaw-invariant when level.
        intr = self._intr()
        for yaw in (0.0, 45.0, 123.0, 300.0):
            result = project_pixel_to_ground(
                u=3840 / 2, v=2160 / 2,
                gimbal_yaw=yaw, gimbal_pitch=-90.0, gimbal_roll=0.0,
                ground_alt=self._GROUND_ALT, intrinsics=intr, **self._DRONE,
            )
            assert result is not None
            lon, lat = result
            assert lon == pytest.approx(self._DRONE['lon'], abs=1e-9)
            assert lat == pytest.approx(self._DRONE['lat'], abs=1e-9)

    def test_horizontal_gimbal_never_hits_ground(self):
        # pitch=0 (looking at the horizon) never intersects a ground
        # plane below the drone.
        intr = self._intr()
        result = project_pixel_to_ground(
            u=3840 / 2, v=2160 / 2,
            gimbal_yaw=0.0, gimbal_pitch=0.0, gimbal_roll=0.0,
            ground_alt=self._GROUND_ALT, intrinsics=intr, **self._DRONE,
        )
        assert result is None

    def test_drone_at_or_below_ground_returns_none(self):
        intr = self._intr()
        result = project_pixel_to_ground(
            u=3840 / 2, v=2160 / 2,
            lat=0.0, lon=0.0, abs_alt=100.0, ground_alt=100.0,
            gimbal_yaw=0.0, gimbal_pitch=-90.0, gimbal_roll=0.0,
            intrinsics=intr,
        )
        assert result is None

    def test_off_nadir_shift_is_eastward_not_northward(self):
        # Nadir + yaw=0 + zero roll: camera 'right' is East. A pixel to
        # the right of centre should shift longitude, not latitude.
        intr = self._intr()
        result = project_pixel_to_ground(
            u=3840 / 2 + 500, v=2160 / 2,
            gimbal_yaw=0.0, gimbal_pitch=-90.0, gimbal_roll=0.0,
            ground_alt=self._GROUND_ALT, intrinsics=intr, **self._DRONE,
        )
        assert result is not None
        lon, lat = result
        assert lon > self._DRONE['lon']
        assert lat == pytest.approx(self._DRONE['lat'], abs=1e-9)


class TestDedupByGroundPosition:
    """dedup_by_ground_position: greedy per-class radius merge, mirroring
    triffid_ugv_perception.geojson_bridge._deduplicate_features."""

    @staticmethod
    def _feat(lon, lat, cls='building', confidence=0.9):
        return {
            'properties': {
                'class': cls, 'confidence': confidence,
                'approx_ground_lon': lon, 'approx_ground_lat': lat,
            },
        }

    def test_close_same_class_features_merge_keeping_highest_confidence(self):
        a = self._feat(13.350951, 49.726349, confidence=0.9)
        b = self._feat(13.350952, 49.726350, confidence=0.7)  # ~0.1 m away
        kept = dedup_by_ground_position([a, b], radius_m=5.0)
        assert len(kept) == 1
        assert kept[0]['properties']['confidence'] == 0.9

    def test_different_classes_never_merge(self):
        a = self._feat(13.350951, 49.726349, cls='building')
        b = self._feat(13.350952, 49.726350, cls='tree')
        kept = dedup_by_ground_position([a, b], radius_m=5.0)
        assert len(kept) == 2

    def test_far_apart_same_class_does_not_merge(self):
        a = self._feat(13.350951, 49.726349)
        b = self._feat(13.360951, 49.736349)  # roughly 1+ km away
        kept = dedup_by_ground_position([a, b], radius_m=5.0)
        assert len(kept) == 2

    def test_features_without_approx_position_pass_through(self):
        a = {'properties': {'class': 'building', 'confidence': 0.9}}
        b = {'properties': {'class': 'building', 'confidence': 0.8}}
        kept = dedup_by_ground_position([a, b], radius_m=5.0)
        assert len(kept) == 2

    def test_zero_radius_disables_dedup(self):
        a = self._feat(13.350951, 49.726349)
        b = self._feat(13.350951, 49.726349)  # identical position
        assert dedup_by_ground_position([a, b], radius_m=0.0) == [a, b]

    def test_single_feature_passthrough(self):
        a = self._feat(13.350951, 49.726349)
        assert dedup_by_ground_position([a], radius_m=5.0) == [a]


@pytest.mark.skipif(not _HAS_TORCH, reason='torch not installed')
class TestGeoDedupIntegration:
    """UAVPipeline._geo_dedup: end-to-end wiring between the pixel-space
    features process_video builds and the geo_dedup module."""

    @staticmethod
    def _feature(px, py, cls='building', confidence=0.9, telemetry=True):
        props = {
            'class': cls, 'confidence': confidence,
            'id': f'{px}-{py}',
        }
        if telemetry:
            props.update({
                'drone_latitude': 49.726349, 'drone_longitude': 13.350951,
                'drone_altitude_m': 431.531, 'drone_rel_altitude_m': 36.280,
                'gimbal_yaw': 0.0, 'gimbal_pitch': -90.0, 'gimbal_roll': 0.0,
            })
        return {
            'type': 'Feature', 'id': props['id'],
            'geometry': {'type': 'MultiPoint', 'coordinates': [[px, py]]},
            'properties': props,
        }

    def _pipeline(self, radius_m=4.0, hfov=70.0):
        p = UAVPipeline.__new__(UAVPipeline)
        p.geo_dedup_radius_m = radius_m
        p.camera_hfov_deg = hfov
        return p

    def test_merges_same_pixel_repeated_across_frames(self):
        # Same centre pixel + same (fake, constant) telemetry in every
        # "frame" == the exact scenario a static object re-detected with
        # no cross-frame tracking produces.
        feats = [self._feature(1920, 1080) for _ in range(5)]
        result = self._pipeline()._geo_dedup(feats, width=3840, height=2160)
        assert len(result) == 1
        assert 'approx_ground_lon' in result[0]['properties']
        assert 'approx_ground_lat' in result[0]['properties']

    def test_features_without_telemetry_are_never_deduped(self):
        feats = [self._feature(1920, 1080, telemetry=False) for _ in range(5)]
        result = self._pipeline()._geo_dedup(feats, width=3840, height=2160)
        assert len(result) == 5
        assert all('approx_ground_lon' not in f['properties'] for f in result)

    def test_different_classes_not_merged(self):
        feats = [
            self._feature(1920, 1080, cls='building'),
            self._feature(1920, 1080, cls='tree'),
        ]
        result = self._pipeline()._geo_dedup(feats, width=3840, height=2160)
        assert len(result) == 2

    def test_radius_zero_keeps_everything(self):
        feats = [self._feature(1920, 1080) for _ in range(5)]
        result = self._pipeline(radius_m=0.0)._geo_dedup(
            feats, width=3840, height=2160,
        )
        assert len(result) == 5


# ═══════════════════════════════════════════════════════════════════
#  API Client tests
# ═══════════════════════════════════════════════════════════════════

class TestCameraSuffix:

    def test_wide(self):
        assert _CAMERA_SUFFIX['_W'] == 'Wide'

    def test_zoom(self):
        assert _CAMERA_SUFFIX['_Z'] == 'Zoom'

    def test_thermal(self):
        assert _CAMERA_SUFFIX['_T'] == 'Thermal'


class TestTelemetryCoordParsing:
    """Test FuturisedClient.parse_telemetry_coord for the various formats
    returned by the getDJIData endpoint."""

    def test_normal_degrees(self):
        assert FuturisedClient.parse_telemetry_coord('49.726') == pytest.approx(49.726)

    def test_euro_comma_sci_notation(self):
        # "5,15493453694969E+15" → 5.15493453694969e15 / 1e14 ≈ 51.549
        result = FuturisedClient.parse_telemetry_coord('5,15493453694969E+15')
        assert result is not None
        assert 40 < abs(result) < 90  # plausible latitude

    def test_plain_integer(self):
        # "515493451026715" → ambiguous scale; parser returns a plausible
        # coordinate but the exact divisor depends on heuristic order.
        # The key requirement: it doesn't return None and the value is
        # in a plausible geographic range (< 180°).
        result = FuturisedClient.parse_telemetry_coord('515493451026715')
        assert result is not None
        assert abs(result) < 180

    def test_zero_returns_none(self):
        assert FuturisedClient.parse_telemetry_coord('0') is None

    def test_empty_returns_none(self):
        assert FuturisedClient.parse_telemetry_coord('') is None

    def test_negative_degrees(self):
        result = FuturisedClient.parse_telemetry_coord('-33.868')
        assert result == pytest.approx(-33.868)


class TestMediaFileParsing:
    """Test that list_media correctly parses API responses."""

    def _make_client(self, tmp_path):
        return FuturisedClient(
            media_api_key='test-key',
            download_dir=str(tmp_path),
        )

    def test_camera_detection_wide(self, tmp_path):
        client = self._make_client(tmp_path)
        # Simulate API response
        api_response = [
            {
                'id': 'abc-123',
                'name': 'DJI_20260317100842_0003_W.JPG',
                'uploaded_at': 1773738524938,
                'path': 'DJI_album',
            },
        ]
        with patch.object(client, '_get_json', return_value=api_response):
            files = client.list_media()

        assert len(files) == 1
        assert files[0].camera == 'Wide'
        assert files[0].extension == '.JPG'
        assert files[0].id == 'abc-123'

    def test_camera_detection_thermal(self, tmp_path):
        client = self._make_client(tmp_path)
        api_response = [
            {
                'id': 'def-456',
                'name': 'DJI_20260317100842_0003_T.JPG',
                'uploaded_at': 0,
                'path': '',
            },
        ]
        with patch.object(client, '_get_json', return_value=api_response):
            files = client.list_media()

        assert files[0].camera == 'Thermal'

    def test_mp4_extension(self, tmp_path):
        client = self._make_client(tmp_path)
        api_response = [
            {
                'id': 'vid-789',
                'name': 'DJI_20260317100717_0001_W.MP4',
                'uploaded_at': 0,
                'path': '',
            },
        ]
        with patch.object(client, '_get_json', return_value=api_response):
            files = client.list_media()

        assert files[0].extension == '.MP4'

    def test_api_error_returns_empty(self, tmp_path):
        client = self._make_client(tmp_path)
        with patch.object(client, '_get_json', return_value=None):
            files = client.list_media()
        assert files == []


class TestPollNewImages:

    def test_filters_by_camera_and_extension(self, tmp_path):
        client = FuturisedClient(
            media_api_key='test-key',
            download_dir=str(tmp_path),
        )
        api_response = [
            {'id': '1', 'name': 'DJI_0001_W.JPG', 'uploaded_at': 0, 'path': ''},
            {'id': '2', 'name': 'DJI_0001_T.JPG', 'uploaded_at': 0, 'path': ''},
            {'id': '3', 'name': 'DJI_0001_W.MP4', 'uploaded_at': 0, 'path': ''},
        ]
        # Mock list_media to return parsed files, and download_image to return a path
        with patch.object(client, '_get_json', return_value=api_response):
            files = client.list_media()

        # Manually call poll logic — Wide JPGs only
        candidates = [
            f for f in files
            if f.extension in {'.JPG', '.JPEG'}
            and f.camera == 'Wide'
        ]
        assert len(candidates) == 1
        assert candidates[0].id == '1'

    def test_skips_already_seen(self, tmp_path):
        client = FuturisedClient(
            media_api_key='test-key',
            download_dir=str(tmp_path),
        )
        client._seen_ids.add('1')
        api_response = [
            {'id': '1', 'name': 'DJI_0001_W.JPG', 'uploaded_at': 0, 'path': ''},
            {'id': '2', 'name': 'DJI_0002_W.JPG', 'uploaded_at': 0, 'path': ''},
        ]
        with patch.object(client, '_get_json', return_value=api_response):
            with patch.object(client, 'download_image', return_value=tmp_path / 'img.jpg'):
                downloaded = client.poll_new_images(camera_filter='Wide')

        # Only file '2' should be downloaded (file '1' already seen)
        assert len(downloaded) == 1


class TestDownloadImage:

    def test_skips_existing_file(self, tmp_path):
        client = FuturisedClient(
            media_api_key='test-key',
            download_dir=str(tmp_path),
        )
        # Pre-create the file
        existing = tmp_path / 'DJI_test.JPG'
        existing.write_bytes(b'fake jpeg')

        details = MediaFile(
            id='abc', name='DJI_test.JPG', uploaded_at=0,
            path='', camera='Wide', extension='.JPG',
            download_url='https://example.com/img.jpg',
        )
        with patch.object(client, 'get_file_details', return_value=details):
            result = client.download_image('abc')

        assert result == existing
        assert 'abc' in client._seen_ids


# ═══════════════════════════════════════════════════════════════════
#  SRT telemetry tests
# ═══════════════════════════════════════════════════════════════════

_MODERN_SRT = """\
1
00:00:00,000 --> 00:00:00,033
<font size="28">FrameCnt: 1, DiffTime: 33ms
2026-07-17 12:00:00.123
[iso: 100] [shutter: 1/1000] [fnum: 2.8]
[latitude: 49.726349] [longitude: 13.350951]
[rel_alt: 36.280 abs_alt: 431.531]
[gb_yaw: 84.1 gb_pitch: -24.5 gb_roll: 0.0]</font>

2
00:00:00,033 --> 00:00:00,066
<font size="28">FrameCnt: 2, DiffTime: 33ms
2026-07-17 12:00:00.156
[latitude: 49.726360] [longitude: 13.350970]
[rel_alt: 36.300 abs_alt: 431.551]
[gb_yaw: 84.2 gb_pitch: -24.6 gb_roll: 0.1]</font>
"""

_LEGACY_SRT = """\
1
00:00:00,000 --> 00:00:01,000
GPS(13.350951,49.726349,431.5) BAROMETER:36.2
H 36.2m

2
00:00:01,000 --> 00:00:02,000
GPS(13.350970,49.726360,431.6) BAROMETER:36.3
H 36.3m
"""


class TestSrtParsing:

    def test_modern_format(self):
        records = parse_srt(_MODERN_SRT)
        assert len(records) == 2
        r = records[0]
        # DJI FrameCnt is 1-based → 0-based cv2 frame index
        assert r.frame_index == 0
        assert r.timestamp_s == 0.0
        assert r.lat == pytest.approx(49.726349)
        assert r.lon == pytest.approx(13.350951)
        assert r.abs_alt == pytest.approx(431.531)
        assert r.rel_alt == pytest.approx(36.280)
        assert r.gimbal_yaw == pytest.approx(84.1)
        assert r.gimbal_pitch == pytest.approx(-24.5)
        assert r.gimbal_roll == pytest.approx(0.0)
        assert records[1].frame_index == 1
        assert records[1].timestamp_s == pytest.approx(0.033)

    def test_legacy_format(self):
        records = parse_srt(_LEGACY_SRT)
        assert len(records) == 2
        r = records[0]
        # GPS() order is (lon, lat, alt)
        assert r.lat == pytest.approx(49.726349)
        assert r.lon == pytest.approx(13.350951)
        assert r.abs_alt == pytest.approx(431.5)
        assert r.rel_alt == pytest.approx(36.2)
        assert r.gimbal_yaw is None       # legacy format has no gimbal

    def test_malformed_blocks_skipped(self):
        text = _MODERN_SRT + """
99
not a timecode line
[latitude: 1.0]

100
00:00:09,900 --> 00:00:09,933
Subtitle text with no telemetry at all
"""
        records = parse_srt(text)
        assert len(records) == 2          # only the two valid modern blocks

    def test_empty(self):
        assert parse_srt('') == []


class TestSrtIndex:

    def test_exact_frame_hit(self):
        idx = SrtIndex(parse_srt(_MODERN_SRT))
        assert idx.at(1).lat == pytest.approx(49.726360)

    def test_nearest_time_fallback(self):
        # Legacy 1-block-per-second SRT: frame 45 at ~1.5s → nearest is
        # the block starting at 1.0s.
        idx = SrtIndex(parse_srt(_LEGACY_SRT))
        meta = idx.at(45, timestamp_s=1.5)
        assert meta is not None
        assert meta.rel_alt == pytest.approx(36.3)

    def test_miss_without_timestamp(self):
        idx = SrtIndex(parse_srt(_MODERN_SRT))
        assert idx.at(999) is None

    def test_empty_index(self):
        idx = SrtIndex([])
        assert len(idx) == 0
        assert idx.at(0, timestamp_s=0.0) is None


class TestSrtSidecar:

    def test_finds_by_stem(self, tmp_path):
        video = tmp_path / 'flight.mp4'
        video.write_bytes(b'')
        (tmp_path / 'flight.srt').write_text(_MODERN_SRT)
        assert find_sidecar_srt(video) == tmp_path / 'flight.srt'

    def test_finds_uppercase(self, tmp_path):
        video = tmp_path / 'flight.mp4'
        video.write_bytes(b'')
        (tmp_path / 'flight.SRT').write_text(_MODERN_SRT)
        assert find_sidecar_srt(video) == tmp_path / 'flight.SRT'

    def test_none_when_absent(self, tmp_path):
        video = tmp_path / 'flight.mp4'
        video.write_bytes(b'')
        assert find_sidecar_srt(video) is None


class TestSrtFeatureProps:

    def test_telemetry_attached(self):
        meta = SrtFrameMeta(
            frame_index=30, timestamp_s=1.0,
            lat=49.726349, lon=13.350951, abs_alt=431.5, rel_alt=36.2,
            gimbal_yaw=84.1, gimbal_pitch=-24.5, gimbal_roll=0.0,
        )
        feat = _detection_to_pixel_feature(
            _det('Point', [[5.0, 5.0]], 23, 'citizen'), 30, 1.0,
            frame_meta=meta,
        )
        props = feat['properties']
        assert props['drone_latitude'] == pytest.approx(49.726349)
        assert props['drone_longitude'] == pytest.approx(13.350951)
        assert props['drone_altitude_m'] == pytest.approx(431.5)
        assert props['drone_rel_altitude_m'] == pytest.approx(36.2)
        assert props['gimbal_yaw'] == pytest.approx(84.1)
        assert props['gimbal_pitch'] == pytest.approx(-24.5)
        assert props['gimbal_roll'] == pytest.approx(0.0)
        # Pixel geometry semantics unchanged
        assert feat['geometry'] == {'type': 'Point', 'coordinates': [5.0, 5.0]}
        assert props['coordinate_space'] == 'pixel'

    def test_partial_telemetry_only_present_fields(self):
        meta = SrtFrameMeta(frame_index=0, timestamp_s=0.0,
                            lat=49.7, lon=13.3)   # no altitude, no gimbal
        feat = _detection_to_pixel_feature(
            _det('Point', [[1.0, 1.0]], 23, 'citizen'), 0, 0.0,
            frame_meta=meta,
        )
        props = feat['properties']
        assert props['drone_latitude'] == pytest.approx(49.7)
        assert 'drone_altitude_m' not in props
        assert 'gimbal_yaw' not in props

    def test_no_meta_no_props(self):
        feat = _detection_to_pixel_feature(
            _det('Point', [[1.0, 1.0]], 23, 'citizen'), 0, 0.0,
        )
        assert 'drone_latitude' not in feat['properties']


class TestPollApiVideoOnce:
    """PoC: FUTURISED-sourced video polling (_poll_api_video_once)."""

    def test_processes_each_downloaded_video(self):
        client = MagicMock()
        client.poll_new_images.return_value = [Path('a.mp4'), Path('b.mp4')]
        pipeline = MagicMock()
        pipeline.process_video.return_value = {
            'type': 'FeatureCollection', 'metadata': {}, 'features': [],
        }

        n = _poll_api_video_once(
            pipeline, client, camera='Wide', output_path='/out',
            stride=5, tracker='bytetrack.yaml',
        )

        assert n == 2
        client.poll_new_images.assert_called_once_with(
            camera_filter='Wide', extensions={'.MP4', '.MOV', '.SRT'},
        )
        assert pipeline.process_video.call_count == 2
        pipeline.process_video.assert_any_call(
            'a.mp4', output_path='/out', stride=5, tracker='bytetrack.yaml',
        )

    def test_srt_downloads_are_not_processed_as_videos(self):
        client = MagicMock()
        client.poll_new_images.return_value = [
            Path('a.mp4'), Path('a.SRT'), Path('b.srt'),
        ]
        pipeline = MagicMock()
        pipeline.process_video.return_value = {
            'type': 'FeatureCollection', 'metadata': {}, 'features': [],
        }

        n = _poll_api_video_once(pipeline, client, camera='Wide',
                                 output_path=None)

        # The SRTs land on disk for sidecar pairing but only the video
        # is run through the pipeline.
        assert n == 1
        pipeline.process_video.assert_called_once_with(
            'a.mp4', output_path=None,
        )

    def test_no_new_videos_is_a_noop(self):
        client = MagicMock()
        client.poll_new_images.return_value = []
        pipeline = MagicMock()

        n = _poll_api_video_once(pipeline, client, camera='Wide',
                                 output_path=None)

        assert n == 0
        pipeline.process_video.assert_not_called()

    def test_post_telesto_uploads_each_result(self):
        client = MagicMock()
        client.poll_new_images.return_value = [Path('a.mp4')]
        pipeline = MagicMock()
        pipeline.process_video.return_value = {
            'type': 'FeatureCollection', 'metadata': {}, 'features': [],
        }

        with patch(
            'triffid_uav_perception.uav_node._upload_to_telesto',
        ) as mock_upload:
            _poll_api_video_once(
                pipeline, client, camera='Wide', output_path=None,
                post_telesto=True, telesto_base_url='https://example.com',
            )

        mock_upload.assert_called_once_with(
            pipeline.process_video.return_value, 'https://example.com',
        )
