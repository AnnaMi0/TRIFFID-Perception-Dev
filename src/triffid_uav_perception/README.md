# TRIFFID UAV Perception

Standalone perception pipeline for the TRIFFID UAV platform (DJI Matrice M30T).  
Processes drone images with embedded XMP metadata, runs segmentation, projects detections to ground GPS coordinates, and publishes GeoJSON via MQTT.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Hardware Assumptions](#hardware-assumptions)
3. [Pipeline Steps](#pipeline-steps)
4. [Video Mode (pixel-space output for 3DGS raycasting)](#video-mode-pixel-space-output-for-3dgs-raycasting)
5. [FUTURISED API Integration](#futurised-api-integration)
6. [Geo-Projection](#geo-projection)
7. [GeoJSON Schema](#geojson-schema)
8. [Docker Setup](#docker-setup)
9. [Quick Start (`run_uav.sh`)](#quick-start-run_uavsh)
10. [Running Tests](#running-tests)
11. [Project Structure](#project-structure)
12. [Configuration](#configuration)
13. [Future Work](#future-work)

---

## Architecture Overview

Unlike the UGV pipeline (which uses ROS2), the UAV pipeline is a standalone Python application that communicates solely via MQTT. This keeps it lightweight and decoupled from the ROS2 ecosystem.

```
┌──────────────────────────────┐     ┌──────────────────────────────────┐
│  Local Image (JPEG/TIFF)     │     │  FUTURISED API (--poll-api)      │
│  --image / --batch / --watch │     │  dji.getfuturised.com            │
└──────────┬───────────────────┘     │  ┌ list media files             │
           │                         │  ├ download JPEG (temp S3 URL)  │
           │                         │  └ filter by camera (Wide/etc.) │
           │                         └──────────┬───────────────────────┘
           ▼                                    ▼
       ┌────────────────────────────────────────────┐
       │              uav_node.py                    │
       │                                            │
       │  1. Extract XMP metadata from image         │
       │  2. Validate RTK quality + LRF             │
       │  3. Run YOLO-seg on RGB                    │
       │  4. For each detection:                     │
       │     a. Get mask contour (pixels)            │
       │     b. Project pixels → ground GPS          │
       │        via gimbal angles + altitude         │
       │     c. Estimate object height               │
       │  5. Build GeoJSON FeatureCollection         │
       │  6. Publish to MQTT                         │
       └────────────────────┬───────────────────────┘
                            │
                            ▼
       ┌──────────────────────────┐
       │  MQTT Broker              │
       │  triffid/uav/geojson      │
       │  (Mosquitto, port 1883)   │
       └──────────────────────────┘
```

---

## Hardware Assumptions

| Property | Value |
|---|---|
| **Drone** | DJI Matrice 30T |
| **Camera** | Wide Camera (84° diagonal FoV, 12MP) |
| **GPS** | RTK-enabled (WGS-84 ellipsoidal altitude) |
| **LRF** | Laser rangefinder (distance + target GPS when status = Normal) |
| **Image format** | JPEG with embedded XMP metadata |

### DJI XMP Metadata Fields Used

| Field | Description | Usage |
|---|---|---|
| `GpsLatitude` / `GpsLongitude` | Drone body position (WGS-84) | Camera origin for ray-casting |
| `AbsoluteAltitude` | Ellipsoidal height (m) | Height above ground calculation |
| `GimbalYawDegree` | Absolute yaw from True North (°, clockwise) | Ray rotation in NED |
| `GimbalPitchDegree` | Pitch angle (°, negative = down) | Ray rotation in NED |
| `GimbalRollDegree` | Roll angle (°, usually ~0) | Ray rotation in NED |
| `RtkFlag` | RTK quality (50 = cm-level fixed) | Quality gating |
| `LRFStatus` | Rangefinder status | Depth reference validation |
| `LRFTargetAbsAlt` | Ground point altitude (m) | Ground plane height |

### RTK Quality Flags

| Flag | Meaning | Accuracy |
|---|---|---|
| 0 | No satellite signal | — |
| 15 | No position solution | — |
| 16 | Single-point solution | Metre-level |
| 34 | Float solution | Decimetre-level |
| 50 | Fixed integer solution | Centimetre-level |

### Gimbal Convention

The DJI gimbal angles are defined in an NED (North-East-Down) frame:
- **Yaw**: 0° = North, 90° = East, clockwise positive
- **Pitch**: 0° = horizontal, negative = looking down, -90° = nadir
- **Roll**: 0° = level (usually ~0 in flight)

`GimbalYawDegree` is **absolute** (relative to True North), not relative to the drone body. This means we don't need `FlightYawDegree` for computing the camera pointing direction.

---

## Pipeline Steps

### 1. Metadata Extraction (`metadata.py`)

Reads the XMP block embedded in JPEG/TIFF files using a regex match on the raw bytes. Parses the `drone-dji` XML namespace attributes into a typed `DJIMetadata` dataclass. No external EXIF library required.

### 2. YOLO Segmentation (`uav_node.py`)

Runs a YOLO segmentation model (default: `yolo11n-seg.pt` for PoC, swap in your trained model via `--model`). The model returns:
- 2D bounding boxes with class and confidence
- Per-instance binary segmentation masks

The same 63-class TRIFFID model used by the UGV works here. The `--model` flag accepts any ultralytics-compatible weights file.

### 3. Geo-Projection (`geo.py`)

Projects 2D image pixels to WGS-84 ground coordinates using:

1. **Pixel → camera ray**: Pinhole model with camera intrinsics
2. **Camera ray → NED ray**: Rotation by gimbal yaw/pitch/roll
3. **NED ray → ground intersection**: Ray-cast to horizontal plane at ground altitude
4. **Ground NED offset → GPS**: Equirectangular approximation

Ground altitude is determined (in priority order):
1. LRF target absolute altitude (when `LRFStatus = Normal`)
2. Drone absolute altitude minus relative altitude (fallback)
3. Explicit `ground_alt` parameter (override)

### 4. GeoJSON Output

Same schema as the UGV pipeline for consistency:
- `"source": "uav"` (vs `"ugv"` for the ground vehicle)
- Same properties: `class`, `id`, `confidence`, `category`, `detection_type`, `altitude_m`, `height_m`
- Same SimpleStyle: `marker-color`, `stroke`, `fill`, etc.
- Same geometry rules: Polygon for most classes, Point for persons, LineString for fences

### 5. MQTT Publishing

Publishes compact JSON to `triffid/uav/geojson` (QoS 0). Subscribe with:
```bash
mosquitto_sub -h localhost -t 'triffid/uav/geojson'
```

---

## Video Mode (pixel-space output for 3DGS raycasting)

Video mode is a **metadata-free** alternative to the image pipeline. The
image/batch/watch/poll-api modes require DJI XMP metadata and geo-project
each detection to WGS-84 GPS. Video mode instead runs detection **+ tracking**
over an ordinary video file (no XMP, no gimbal/GPS needed) and emits
**pixel-level coordinates only**. A downstream consumer raycasts those pixels
against a 3D Gaussian Splatting (3DGS) reconstruction to recover the real
3D/GPS coordinates — so the geo-projection step is intentionally skipped here.

By default the output is **geometry-aware**: each detection is reduced to a
small set of boundary pixel points whose count is decided by the class's
**GeoJSON Type** in `classes.txt`, and emission is **deduplicated per track**
(each track id written at most once per second). This keeps the file small and
polygon-ready — the downstream consumer raycasts the handful of points and
builds a Point/LineString/Polygon GeoJSON directly.

```bash
# Via the runner (recommended) — video under ./uav_videos, every 5th frame
# Runner video defaults: confidence 0.5, sample-seconds 1.0 (override with
# VIDEO_CONFIDENCE / SAMPLE_SECONDS env vars).
./run_uav.sh video uav_videos/clip.mp4 5

# Or directly (inside the container / with deps installed)
python -m triffid_uav_perception.uav_node \
    --video /app/videos/clip.mp4 \
    --model /app/best.pt \
    --stride 5 \
    --tracker bytetrack.yaml \
    --confidence 0.5 \
    --sample-seconds 1.0 \
    --output /app/samples
```

### How it works

- Runs the YOLO-seg model with ultralytics `model.track(persist=True)`, so
  **track IDs persist across frames** (ByteTrack by default; pass
  `--tracker botsort.yaml` to switch). This is independent from the
  per-image `_next_id` counter used by the GeoJSON path.
- Processes every `--stride`-th frame (default `5`). `--stride 1` processes
  every frame. Tracking always runs on every processed frame for ID stability.
- **Per-track dedup:** a given track id is *written* at most once every
  `--sample-seconds` (default `1.0`; `0` = every processed frame). This is what
  shrinks the output from hundreds of thousands of records to a few thousand.
- **Boundary points by geometry type** (`classes.txt` "GeoJSON Type"):

  | GeoJSON Type | Points | How |
  |---|---|---|
  | `Point` | 1 | mask centroid (bbox centre fallback) |
  | `Line` | 4 | `cv2.minAreaRect` corners — keeps the structure's height, not just its ground line |
  | `Polygon` (compact) | 4 | `cv2.minAreaRect` corners |
  | `Polygon` (large-area) | 8–12 | simplified contour (`cv2.approxPolyDP`) for water, debris, dirt road, road, green/dry/burnt grass, pavement, mud |

- `--full-mask` restores the legacy v2.3 record (full `mask_polygon` +
  `centroid`) instead of boundary points.
- `--classes id,label,...` restricts output to an allowlist (default: all).
- No MQTT, no GeoJSON, no metadata — output is a single JSON file.

### Output JSON

Written to `<output>/<video-stem>_detections.json`. Only frames with at least
one *emitted* detection are recorded. All coordinates are pixels in the
**original frame resolution**, origin top-left (`x` = column, `y` = row).

```json
{
  "video": "clip.mp4",
  "model": "/app/best.pt",
  "fps": 29.97,
  "frame_width": 3840,
  "frame_height": 2160,
  "total_frames": 21071,
  "stride": 5,
  "tracker": "bytetrack.yaml",
  "confidence": 0.5,
  "sample_seconds": 1.0,
  "detail": "boundary",
  "classes": "all",
  "geometry_source": "classes.txt",
  "points_per_geometry": {"Point": 1, "Line": 4, "Polygon": "4 (compact) or 8–12 (large-area classes)"},
  "processed_frames": 4215,
  "frames_with_detections": 1230,
  "total_detections": 5821,
  "coordinate_space": "pixels in original frame resolution, origin top-left (x = column, y = row)",
  "frames": [
    {
      "frame_index": 30,
      "timestamp_s": 1.001,
      "detections": [
        {
          "id": 7,
          "label": "building",
          "class_id": 14,
          "confidence": 0.8123,
          "geometry_type": "Polygon",
          "points": [[1825.0, 1310.0], [1980.0, 1330.0], [1972.0, 1700.0], [1817.0, 1680.0]],
          "bbox": [1820.4, 1304.1, 1992.7, 1710.6]
        }
      ]
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `id` | Persistent ByteTrack track ID (stable across frames) |
| `label` / `class_id` | TRIFFID class name / index |
| `confidence` | Detection confidence |
| `geometry_type` | `Point` / `Line` / `Polygon` from `classes.txt` |
| `points` | Boundary pixels (1 / 4 / 4 / 8–12 per the table above) |
| `bbox` | `[x1, y1, x2, y2]` pixels |

With `--full-mask`, `geometry_type`/`points` are replaced by `centroid`
(`[cx, cy]`) and `mask_polygon` (full `[x, y]` contour, or `null` if no mask).

### Requirements

Video mode needs a YOLO **segmentation** model for masks (the default
`best.pt` is seg). Tracking uses `lapx` (in `requirements.txt`). GPU is
strongly recommended for high-resolution footage — see
[Docker Setup](#docker-setup) for the NVIDIA runtime configuration.

---

## FUTURISED API Integration

The pipeline can fetch drone images directly from the FUTURISED cloud platform instead of reading local files. This uses two API layers:

### Media Files API (`dji.getfuturised.com`)

- **Auth**: `x-api-key` header
- **Purpose**: List uploaded media files (JPEG, MP4), get temporary S3 download URLs
- **Camera types**: Wide (`_W`), Zoom (`_Z`), Thermal (`_T`), Split (`_S`)
- **Default filter**: Wide camera JPGs only (configurable)

### Telemetry API (`api.getfuturised.com/getDJIData`)

- **Auth**: `Authorization: Bearer <token>`
- **Purpose**: Real-time drone state (position, heading, battery, gimbal target)
- **Note**: Coordinate values use inconsistent European number formatting; not used for geo-projection (XMP metadata from images is more reliable)

### Workflow

```
 ┌──────────────────────────┐
 │ FuturisedClient          │
 │  poll_new_images()       │
 │   ├ list_media()         │  ← GET /dji_media_files?uploaded_after=0
 │   ├ filter (camera, ext) │
 │   ├ skip already-seen    │
 │   └ download_image()     │  ← GET /dji_media_files/{id} → S3 URL → local JPEG
 └────────────┬─────────────┘
              │ local file path
              ▼
 ┌──────────────────────────┐
 │ UAVPipeline              │
 │  process_image()         │  ← existing pipeline (XMP → YOLO → GeoJSON → MQTT)
 └──────────────────────────┘
```

### Usage

```bash
# Set the API key (required)
export FUTURISED_MEDIA_API_KEY='your-media-api-key'

# Optional: telemetry token
export FUTURISED_TELEMETRY_TOKEN='your-bearer-token'

# Poll for new Wide camera images every 10 seconds
./run_uav.sh poll-api

# Or run directly:
python -m triffid_uav_perception.uav_node \
    --poll-api \
    --api-media-key "$FUTURISED_MEDIA_API_KEY" \
    --api-camera Wide \
    --api-poll-interval 10
```

### Environment Variables

| Variable | Required | Description |
|---|---|---|
| `FUTURISED_MEDIA_API_KEY` | Yes (for `--poll-api`) | Media Files API key (`x-api-key`) |
| `FUTURISED_ORG_ID` | No | Organisation UUID (has default) |
| `FUTURISED_TELEMETRY_TOKEN` | No | Telemetry API bearer token |
| `API_CAMERA` | No | Camera filter: `Wide`, `Zoom`, `Thermal`, or empty (default: `Wide`) |
| `API_POLL_INTERVAL` | No | Seconds between polls (default: `10`) |

---

## Geo-Projection

### Camera Model

The M30T Wide Camera is modelled as a pinhole camera:

| Resolution | fx | fy | cx | cy |
|---|---|---|---|---|
| 4000×3000 | 2850 | 2850 | 2000 | 1500 |
| 1920×1080 | 1370 | 1370 | 960 | 540 |

These are approximate defaults from the DJI specs (84° diagonal FoV). Override with calibrated values via the `CameraIntrinsics` class.

### Coordinate Frames

```
Camera frame (DJI optical):     NED world frame:
  X = right                       X = North
  Y = down                        Y = East
  Z = forward (out of lens)       Z = Down
```

The rotation matrix converts camera rays to NED, accounting for gimbal yaw, pitch, and roll.

### Projection Method

For each detection mask:
1. Find the mask contour using OpenCV
2. Sample contour points (adaptive step, minimum 4 points)
3. Project each contour point through the camera model → NED ray → ground intersection
4. Convert ground NED offsets to WGS-84 GPS coordinates
5. Close the polygon ring (RFC 7946)
6. Project the mask centroid for the feature centre coordinate

---

## GeoJSON Schema

Identical to the UGV output (see main [INTERFACE.md](../INTERFACE.md)):

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "id": "1",
      "geometry": {
        "type": "Polygon",
        "coordinates": [[ [lon,lat], [lon,lat], ... ]]
      },
      "properties": {
        "class": "Building",
        "id": "1",
        "confidence": 0.85,
        "category": "infrastructure",
        "detection_type": "seg",
        "source": "uav",
        "local_frame": false,
        "altitude_m": 409.1,
        "height_m": 16.5,
        "marker-color": "#708090",
        "marker-size": "medium",
        "marker-symbol": "building",
        "stroke": "#708090",
        "stroke-width": 2,
        "stroke-opacity": 1.0,
        "fill": "#708090",
        "fill-opacity": 0.25
      }
    }
  ]
}
```

The only difference from UGV output: `"source": "uav"`.

---

## Docker Setup

The UAV pipeline uses a separate Docker image (no ROS2). It ships with
CUDA-enabled PyTorch and is wired for the NVIDIA GPU runtime (needed for
video mode on high-resolution footage); the cu121 wheels also fall back to
CPU, so the image still runs on hosts without a GPU.

### Container Details

- **Image**: `triffid_uav_perception:latest`
- **Base**: Python 3.10 slim + CUDA PyTorch (cu121 wheels)
- **GPU**: NVIDIA (via `deploy.resources` in `docker-compose.uav.yml` +
  the `nvidia-container-toolkit`). Remove the `deploy` block to run CPU-only.
- **Network**: `host` mode (for MQTT access)
- **MQTT**: Mosquitto broker installed in image

### Volumes

| Host Path | Container Path | Purpose |
|---|---|---|
| `./src/triffid_uav_perception/` | `/app/src/triffid_uav_perception/` | Source code (editable) |
| `./uav_images/` | `/app/images/` | Input images |
| `./uav_data/` | `/app/uav_data/` | Additional input images |
| `./uav_videos/` | `/app/videos/` | Input videos (video mode) |
| `./uav_samples/` | `/app/samples/` | Output GeoJSON / detections JSON |
| `./best.pt` | `/app/best.pt` | YOLO model (read-only) |

---

## Quick Start (`run_uav.sh`)

```bash
cd ~/hua_ws

# Build the Docker image
./run_uav.sh build

# Process a single image (place it in uav_images/ first)
cp /path/to/drone_photo.jpg uav_images/
./run_uav.sh process drone_photo.jpg

# Process all images in a directory
./run_uav.sh batch

# Watch for new images (processes as they appear)
./run_uav.sh watch

# Process a video → pixel-space detections JSON (metadata-free, for 3DGS)
# Place the video under ./uav_videos first; optional 2nd arg = frame stride.
cp /path/to/clip.mp4 uav_videos/
./run_uav.sh video uav_videos/clip.mp4 5

# Poll FUTURISED API for new drone images
export FUTURISED_MEDIA_API_KEY='your-key'
./run_uav.sh poll-api

# Run unit tests
./run_uav.sh test

# Open a shell in the container
./run_uav.sh shell

# Stop the container
./run_uav.sh stop
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MODEL` | `/app/best.pt` | YOLO model path inside container |
| `CONFIDENCE` | `0.35` | Detection confidence threshold |
| `MQTT_HOST` | `localhost` | MQTT broker hostname |
| `MQTT_PORT` | `1883` | MQTT broker port |
| `MQTT_TOPIC` | `triffid/uav/geojson` | MQTT output topic |
| `IMGSZ` | `1280` | YOLO input resolution |

### Running Without Docker

```bash
cd ~/hua_ws
pip install -r src/triffid_uav_perception/requirements.txt
PYTHONPATH=src/triffid_uav_perception python3 -m triffid_uav_perception.uav_node \
    --image uav_images/photo.jpg \
    --model best.pt \
    --mqtt-host localhost
```

---

## Running Tests

```bash
# From host (no Docker needed):
cd ~/hua_ws
PYTHONPATH=src/triffid_uav_perception python3 -m pytest src/triffid_uav_perception/test/ -v

# From inside Docker:
./run_uav.sh test
```

---

## Project Structure

```
hua_ws/
├── docker-compose.uav.yml          # UAV container config
├── Dockerfile.uav                   # UAV image (Python 3.10 + deps)
├── run_uav.sh                       # All-in-one runner script
├── uav_images/                      # Input: drone images (host)
├── uav_samples/                     # Output: GeoJSON results (host)
│
├── docker-compose.yml               # UGV container (unchanged)
├── Dockerfile                       # UGV image (unchanged)
├── run.sh                           # UGV runner (unchanged)
│
└── src/
    ├── triffid_uav_perception/      # ← UAV package
    │   ├── requirements.txt
    │   ├── triffid_uav_perception/
    │   │   ├── __init__.py
    │   │   ├── api_client.py        # FUTURISED API client (media + telemetry)
    │   │   ├── metadata.py          # XMP metadata extraction
    │   │   ├── geo.py               # Geo-projection (pixel → GPS)
    │   │   └── uav_node.py          # Main pipeline + MQTT + API polling
    │   └── test/
    │       └── test_unit.py         # 50 unit tests
    │
    └── triffid_ugv_perception/      # UGV package (unchanged)
        └── ...
```

---

## Configuration

### Camera Intrinsics

The default intrinsics are approximate. For better accuracy, calibrate the M30T Wide Camera and pass custom values:

```python
from triffid_uav_perception.geo import CameraIntrinsics

custom = CameraIntrinsics(
    fx=2900, fy=2900, cx=2010, cy=1505,
    width=4000, height=3000,
)
pipeline = UAVPipeline(intrinsics=custom)
```

### Swapping the Model

The pipeline accepts any ultralytics-compatible model file. To use a SegFormer or other model later:

1. Export your model to a format ultralytics can load, or
2. Subclass `UAVPipeline` and override `_detect()` to call your model directly

For PoC, `yolo11n-seg.pt` (pretrained on COCO) works out of the box:
```bash
MODEL=yolo11n-seg.pt ./run_uav.sh batch
```

---

## Future Work

1. ~~**API integration**: When the DJI frame API is available, replace the file-based input with a streaming HTTP/WebSocket client~~ → **Done** (v2.1: `--poll-api` mode via FUTURISED Media Files API)
2. **RTMP streaming**: When FUTURISED switches to RTMP video streaming, add a frame-extraction front-end
3. **3DGS depth**: Replace LRF-based ground-plane projection with depth from 3D Gaussian Splatting
4. **SegFormer model**: Train and integrate the planned SegFormer model (override `_detect()`)
5. ~~**Tracking**: Add cross-frame tracking (IoU or feature-based) when processing video sequences~~ → **Done** (v2.3: `--video` mode uses ByteTrack persistent IDs via ultralytics `model.track`). Note this currently lives in the metadata-free, pixel-space video path; wiring persistent IDs into the GPS GeoJSON output remains future work.
6. **Thermal camera**: Extend metadata extraction to handle thermal (`ThermalCamera`) ImageSource
7. **GPU support**: Add NVIDIA runtime to `Dockerfile.uav` when GPU inference is needed for larger models
8. **Camera calibration**: Replace default intrinsics with factory-calibrated or self-calibrated values
