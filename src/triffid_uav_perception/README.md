# TRIFFID UAV Perception

Standalone (no ROS2) drone-video perception pipeline: **video in, pixel-space
GeoJSON out**. Runs a perception model over a whole video, reduces every
detection to a few boundary pixel points, and saves one GeoJSON
FeatureCollection per video. A downstream consumer raycasts those pixel
points against a **3D Gaussian Splatting (3DGS)** reconstruction to recover
real-world coordinates.

Two interchangeable model backends (`--backend`):

- **`segformer`** (default) — SegFormer-MiT-B4 (mmsegmentation) semantic
  segmentation over a ground-cover taxonomy (background + building /
  tree / pavement / road). Semantic segmentation has no notion of
  instance identity, so there's **no cross-frame tracking**: each
  processed frame's per-class mask is split into per-frame instances via
  connected-component labeling, and every detection is emitted (no
  per-track dedup — there's no track to dedup on).
- **`yolo`** — the legacy 63-class disaster-response YOLO-seg model with
  persistent ByteTrack/BoT-SORT track IDs across frames, and per-track
  emission throttling.

> **v3.0.0**: the previous image-based geo-projection pipeline (DJI XMP
> metadata, gimbal/GPS ray-casting, `--image/--batch/--watch/--poll-api`
> modes, MQTT publishing) has been removed. It lives in git history
> (`geo.py`, `metadata.py`, tag ≤ 2.4.0) should it ever be needed again.

## Table of Contents

- [Architecture](#architecture)
- [Quick Start](#quick-start-run_uavsh)
- [How It Works](#how-it-works)
- [Output GeoJSON](#output-geojson)
- [CLI Reference](#cli-reference)
- [TELESTO Upload (optional)](#telesto-upload-optional)
- [FUTURISED API Client (future video source)](#futurised-api-client-future-video-source)
- [Docker Setup](#docker-setup)
- [Testing](#testing)

## Architecture

```
 video file (offline recording; live FUTURISED stream planned)
      │
      ▼
 ┌───────────────────────────────────────────────┐
 │ UAVPipeline.process_video()                   │
 │   every Nth frame:                            │
 │     segformer: SegFormer-MiT-B4 semantic seg  │
 │       → per-class mask → connected components │
 │       → per-frame instances (no tracking)     │
 │     yolo: YOLO-seg + ByteTrack (persistent    │
 │       IDs) → per-track dedup (≤1/second)      │
 │     boundary points per geometry type         │
 │     → GeoJSON Feature (pixel coordinates)     │
 └───────────────────┬───────────────────────────┘
                     │ FeatureCollection
        ┌────────────┴──────────────┐
        ▼                           ▼
 <stem>_detections.geojson    --post-telesto (optional, off by default;
 (always written to disk)      PUT per feature to the TELESTO backend —
                               meaningful only once coordinates are
                               geographic, i.e. after 3DGS raycasting)
```

**`--backend segformer`** (default): SegFormer-MiT-B4, config at
`triffid_uav_perception/configs/segformer_mit_b4_groundcover.py`, checkpoint
fine-tuned on 5 ground-cover classes (background + building/tree/
pavement/road — *not* the 63-class taxonomy below). The class-id→label
mapping is read from the checkpoint's own `dataset_meta` when present,
falling back to a built-in default (override with `--seg-classes` if it's
wrong for your checkpoint).

**`--backend yolo`**: the same 63-class disaster-response YOLOv11-seg used
by the UGV pipeline (`best.pt` at the repo root). Class → geometry-type
mapping comes from `classes.txt` (repo root), the single source of truth;
the unit suite asserts the in-code tables match it.

## Quick Start (`run_uav.sh`)

```bash
# Build the Docker image (CUDA torch; falls back to CPU without a GPU)
./run_uav.sh build

# Process a video (place it under ./uav_videos/), every 5th frame —
# defaults to --backend segformer, needs segformer_mit_b4_groundcover.pth
# at the repo root (see docker-compose.uav.yml for the bind mount)
./run_uav.sh video uav_videos/clip.mp4 5
# → ./uav_samples/clip_detections.geojson

# Legacy YOLO-seg backend instead
BACKEND=yolo ./run_uav.sh video uav_videos/clip.mp4 5

# Unit tests / shell / status / stop
./run_uav.sh test
./run_uav.sh shell
./run_uav.sh status
./run_uav.sh stop
```

Environment variables (see `./run_uav.sh help`):

| Variable | Default | Meaning |
|---|---|---|
| `BACKEND` | `segformer` | `segformer` or `yolo` |
| `MODEL` | `/app/segformer_mit_b4_groundcover.pth` (`/app/best.pt` if `BACKEND=yolo`) | Model checkpoint path inside the container |
| `CONFIDENCE` | `0.5` | Detection confidence threshold |
| `IMGSZ` | `1280` | YOLO input size, `BACKEND=yolo` only |
| `SAMPLE_SECONDS` | `1.0` | Min seconds between emissions of the same track id, `BACKEND=yolo` only (`0` = every processed frame) |
| `TRACKER` | `bytetrack.yaml` | Ultralytics tracker config, `BACKEND=yolo` only (`botsort.yaml` alternative) |
| `SEG_CONFIG` | *(bundled config)* | mmseg config path, `BACKEND=segformer` only |
| `SEG_DEVICE` | `auto` | `cuda:0` / `cpu` / `auto`, `BACKEND=segformer` only |
| `SEG_CLASSES` | *(checkpoint or built-in default)* | Override class-id→label mapping, e.g. `"0:background,1:building,2:tree,3:pavement,4:road"` |
| `SEG_MIN_AREA` | `96` | Min connected-component pixel area for a segformer blob to become a detection |
| `CLASSES` | *(all)* | Comma-separated class ids/labels allowlist |
| `POST_TELESTO` | `0` | `1` = upload the result to the TELESTO backend |
| `TELESTO_BASE_URL` | *(built-in)* | TELESTO API base URL override |

## How It Works

### `--backend segformer` (default)

- Runs SegFormer-MiT-B4 (`mmseg.apis.inference_model`) per processed frame —
  one class index per pixel, no instance identity.
- Each non-background class's mask is split into per-frame instances via
  8-connectivity connected-component labeling (`cv2.connectedComponents`);
  blobs smaller than `--seg-min-area` px are dropped, as are blobs whose
  mean per-pixel softmax confidence is below `--confidence`.
- **No cross-frame tracking and no per-track dedup** — semantic
  segmentation has nothing to track. Every processed frame's blobs are all
  emitted; `id`/`properties.id` is synthesized per blob
  (`"{frame_index}-{class_id}-{component_id}"`) so features stay unique
  without implying persistent identity across frames.
- All ground-cover classes are treated as large/irregular regions: boundary
  points always come from the simplified 8–12 point contour
  (`cv2.approxPolyDP`), never a 4-corner rect.
- **Approximate geo-dedup** (`--geo-dedup-radius-m`, default `4.0`; see
  `geo_dedup.py`): because there's no tracking, a static object visible
  across many processed frames — the common case for survey footage that
  revisits the same site — is independently re-detected in every one of
  them (e.g. one building seen in 40 different processed frames = 40
  detections). Genuinely collapsing that needs to know where a detection
  *is*, not just its pixel position (the same building sits at a different
  pixel location every frame as the drone moves), so this ray-casts each
  detection's pixel centroid onto an assumed flat ground plane — using the
  SRT sidecar's drone GPS/altitude/gimbal telemetry and a guessed camera
  field of view (`--camera-hfov-deg`, default `70`) — then clusters
  same-class detections within the radius and keeps only the
  highest-confidence one. It's **approximate** (flat terrain, guessed FOV,
  no laser-rangefinder depth) and only runs on features that carry SRT
  telemetry; surviving features get `approx_ground_lon`/`approx_ground_lat`
  properties recording where it thinks they are (clearly separate from the
  pixel-space `geometry`, which never changes). Keep the radius
  conservative — ground-cover classes like pavement/road/tree stands can
  legitimately have multiple distinct patches within a few metres of each
  other, unlike the discrete point objects (vehicles, people) this
  technique was originally built for in the UGV pipeline. Set `<= 0` to
  disable. Off by default for `--backend yolo`, which already dedups via
  persistent track ids.

### `--backend yolo` (legacy)

- Runs the YOLO-seg model with ultralytics `model.track(persist=True)`, so
  **track IDs persist across frames** (ByteTrack by default).
- Processes every `--stride`-th frame (default `5`); tracking always runs on
  every processed frame so IDs stay stable.
- **Per-track dedup:** a given track id is *emitted* at most once every
  `--sample-seconds` (default `1.0`). This is what shrinks the output from
  hundreds of thousands of records to a few thousand.
- **Sample point count by classes.txt "GeoJSON Type"** — this only controls
  *how many* independent pixel points get sampled per detection; it does
  **not** describe a shape. There is no outline, no implied ordering or
  connectivity between the points, and rings are never closed — each point
  is meant to be raycast independently against the 3DGS reconstruction, so
  forcing them into a polygon boundary would misrepresent what they are
  (and can actively hurt raycasting if a consumer treats them as an edge).

  | classes.txt Type | Points | How |
  |---|---|---|
  | `Point` | 1 | mask centroid (bbox centre fallback) |
  | `Line` | 4 | `cv2.minAreaRect` corners — spread across the structure's height, not just its ground line |
  | `Polygon` (compact) | 4 | `cv2.minAreaRect` corners |
  | `Polygon` (large-area) | 8–12 | simplified contour (`cv2.approxPolyDP`) for water, debris, dirt road, road, green/dry/burnt grass, pavement, mud — more samples across a bigger/irregular area |

- `--classes id,label,...` restricts output to an allowlist (default: all).

## Output GeoJSON

Written to `<output>/<video-stem>_detections.geojson` (default: next to the
input video; the runner always uses `./uav_samples/`). One RFC-7946
FeatureCollection per video with a top-level `metadata` foreign member
(permitted by RFC 7946 §6.1) carrying the run parameters.

**Coordinates are pixels** in the original frame resolution, origin top-left
(`x` = column, `y` = row) — flagged per feature via
`properties.coordinate_space: "pixel"`. Geometry is always **`Point`** (1
position) or **`MultiPoint`** (several independent positions, no closure,
no implied shape) — never `LineString`/`Polygon` — since these are raw
raycasting samples, not a detection outline.

```json
{
  "type": "FeatureCollection",
  "metadata": {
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
    "classes": "all",
    "geometry_source": "classes.txt",
    "processed_frames": 4215,
    "total_detections": 5821,
    "coordinate_space": "pixels in original frame resolution, origin top-left (x = column, y = row)",
    "generated_at": "2026-07-17T12:00:00+00:00"
  },
  "features": [
    {
      "type": "Feature",
      "id": "7",
      "geometry": {
        "type": "MultiPoint",
        "coordinates": [[1825.0, 1310.0], [1980.0, 1330.0],
                        [1972.0, 1700.0], [1817.0, 1680.0]]
      },
      "properties": {
        "class": "building",
        "class_id": 14,
        "id": "7",
        "confidence": 0.8123,
        "frame_index": 30,
        "timestamp_s": 1.001,
        "category": "infrastructure",
        "detection_type": "seg",
        "source": "uav",
        "coordinate_space": "pixel",
        "classes_txt_geometry": "Polygon",
        "marker-color": "#708090",
        "marker-size": "medium",
        "marker-symbol": "building"
      }
    }
  ]
}
```

| Property | Meaning |
|---|---|
| `id` (feature + property) | Persistent ByteTrack track ID (stable across frames; the same object emitted in a later window shares the id) |
| `class` / `class_id` | TRIFFID class name / index |
| `frame_index` / `timestamp_s` | Where in the video this emission happened |
| `coordinate_space` | Always `"pixel"` until the 3DGS raycast replaces coordinates |
| `classes_txt_geometry` | The original `classes.txt` classification (`Point`/`Line`/`Polygon`) — informational only, kept for traceability of *why* this detection got N points; does **not** describe `geometry.type` |
| `marker-*` | SimpleStyle marker styling, identical scheme to the UGV `geojson_bridge` output |

`geometry.type` is `Point` for single-sample classes, `MultiPoint` for
everything else — the point count still follows `classes.txt` (see table
above), it's just never packaged as an outline.

The example above is `--backend yolo` output. `--backend segformer`
(default) differs in a few properties, reflecting that there's no
persistent instance identity:

- `id` / `properties.id` is `"{frame_index}-{class_id}-{component_id}"`
  (e.g. `"120-1-3"`) instead of a ByteTrack track id — unique per emitted
  feature, but **not** stable across frames; the same physical building
  gets a different id in every processed frame.
- `properties.detection_type` is `"semantic-seg"` instead of `"seg"`.
- `properties.class` is one of `building` / `tree` / `pavement` /
  `road` (`background` is never emitted).
- `metadata.tracker` and `metadata.sample_seconds` are `null` (no tracker,
  no per-track dedup — every processed frame's blobs are all emitted).
- `metadata.geometry_source` is `"segformer ground-cover taxonomy"`.
- With approximate geo-dedup on (the default — see above), surviving
  features carry `approx_ground_lon`/`approx_ground_lat`, and
  `metadata.geo_dedup_radius_m`/`metadata.geo_dedup_removed` record the
  radius used and how many features it collapsed.

## CLI Reference

```bash
python -m triffid_uav_perception.uav_node VIDEO [options]
python -m triffid_uav_perception.uav_node --poll-api [options]   # PoC, see below
```

| Option | Default | Meaning |
|---|---|---|
| `--backend` | `segformer` | `segformer` (SegFormer-MiT-B4) or `yolo` (legacy YOLO-seg) |
| `--model` | `segformer_mit_b4_groundcover.pth` (`best.pt` for `--backend yolo`) | Model checkpoint path |
| `--confidence` | `0.5` | Confidence threshold |
| `--imgsz` | `1280` | YOLO input size, `--backend yolo` only |
| `--stride` | `5` | Process every Nth frame |
| `--tracker` | `bytetrack.yaml` | Ultralytics tracker config, `--backend yolo` only |
| `--sample-seconds` | `1.0` | Per-track emission throttle, `--backend yolo` only (`0` = off; segformer has no track to throttle) |
| `--seg-config` | *(bundled config)* | mmseg config file, `--backend segformer` only |
| `--seg-device` | `auto` | `cuda:0` / `cpu` / `auto`, `--backend segformer` only |
| `--seg-classes` | *(checkpoint or built-in default)* | Override class-id→label mapping, e.g. `"0:background,1:building,..."` |
| `--seg-min-area` | `96` | Min connected-component pixel area, `--backend segformer` only |
| `--geo-dedup-radius-m` | `4.0` (`0.0`/off for `--backend yolo`) | Approximate ground-position dedup radius in metres (see `geo_dedup.py`); `<= 0` disables. No effect without an SRT sidecar |
| `--camera-hfov-deg` | `70.0` | Guessed camera horizontal field of view, used only by `--geo-dedup-radius-m` |
| `--classes` | *(all)* | Comma-separated class ids and/or labels |
| `--output` | *(video dir)* | Output directory for the GeoJSON |
| `--srt` | *(auto-detect)* | DJI SRT telemetry sidecar (default: `<video-stem>.srt` next to the video) |
| `--post-telesto` | off | Upload the collection to TELESTO after each video |
| `--telesto-base-url` | env `TELESTO_BASE_URL` / built-in | Backend override |
| `--poll-api` | off | Poll FUTURISED for new video uploads instead of a local file (PoC — see below) |
| `--api-media-key` | env `FUTURISED_MEDIA_API_KEY` | Media Files API key (required with `--poll-api`) |
| `--api-camera` | `Wide` | Camera filter: `Wide`/`Zoom`/`Thermal`/empty |
| `--api-poll-interval` | `30` | Seconds between polls |
| `--api-download-dir` | `./uav_videos` | Where downloaded videos land |
| `-v` | | Debug logging |

Exactly one of a positional `VIDEO` or `--poll-api` is required.

## SRT Telemetry Sidecar

FUTURISED delivers each drone video as an **MP4 + a sidecar `.SRT` file**
carrying per-frame telemetry (DJI drones write one subtitle block per
frame). When an SRT is available — `--srt path.srt`, or auto-detected as
`<video-stem>.srt`/`.SRT` next to the video — the pipeline joins it to
frames by frame number (nearest-timestamp fallback for lower-rate SRTs)
and attaches the **drone/camera** telemetry to every emitted feature:

| Property | Source (modern DJI SRT key) |
|---|---|
| `drone_latitude` / `drone_longitude` | `latitude` / `longitude` (or legacy `GPS(lon,lat,alt)`) |
| `drone_altitude_m` | `abs_alt` |
| `drone_rel_altitude_m` | `rel_alt` (or legacy `H <n>m`) |
| `gimbal_yaw` / `gimbal_pitch` / `gimbal_roll` | `gb_yaw` / `gb_pitch` / `gb_roll` |

These describe **where the camera was**, not where the detection is — the
detection geometry stays pixel-space. Together they give the downstream
3DGS raycast both halves of the problem: the pixel samples *and* the
camera pose per frame. Only fields actually present in the SRT are
attached; without an SRT the output is unchanged. The collection
`metadata` records `srt_file` and `srt_frames`.

Both known DJI SRT flavours are parsed (`srt_metadata.py`, stdlib-only):
the modern bracketed format (`FrameCnt: N`, `[latitude: …] [gb_yaw: …]`,
`<font>`-wrapped) and the legacy `GPS(lon,lat,alt)` format. Parsing is
tolerant — unknown keys ignored, telemetry-free blocks skipped.
**Caveat:** the parser is validated against synthetic samples of the two
known formats; the real FUTURISED SRT hasn't been seen yet, so regexes
may need a touch-up when the first real file arrives. Some DJI models
embed telemetry as a subtitle stream *inside* the MP4 instead of a
sidecar — extracting that needs ffmpeg (`ffmpeg -i in.mp4 -map 0:s:0
out.srt`), which is not in the image; only sidecar files are handled.

In `--poll-api` mode, `.SRT` files are polled and downloaded alongside
`.MP4`/`.MOV` into the same directory, where sidecar auto-detection pairs
them by basename. PoC limitation: an SRT that appears *after* its video
was already processed does not trigger reprocessing.

## TELESTO Upload (optional)

`--post-telesto` (or `POST_TELESTO=1` with the runner) PUTs every feature to
the TELESTO Map Manager REST API via `triffid_telesto.telesto_client` after
each video finishes. It is **off by default** and documented as
future-facing: the backend expects `[longitude, latitude]` coordinates, so
uploading makes sense only once the pixel coordinates have been converted
through the 3DGS raycast. The UGV↔TELESTO MQTT bridge is unaffected — the
UAV pipeline no longer publishes MQTT at all.

## FUTURISED Video-Poll Mode (`--poll-api`, PoC)

FUTURISED's Media Files API serves **uploaded files**, not a continuous
video stream — there's no true "live" feed to connect to yet, todo.txt
notes this may change. What `--poll-api` does today: repeatedly call
`FuturisedClient.poll_new_images(extensions={'.mp4', '.mov'})` (the same
polling mechanism the old still-image mode used, just pointed at video
extensions instead of image ones), download each newly-uploaded video, and
run the normal `process_video()` pipeline on it — same output, same flags,
same optional `--post-telesto`, one GeoJSON per video.

```bash
export FUTURISED_MEDIA_API_KEY='your-media-api-key'
python -m triffid_uav_perception.uav_node --poll-api \
    --api-camera Wide --api-poll-interval 30 --output ./uav_samples
```

This is a **proof of concept**: it hasn't been exercised against a real
FUTURISED account, and whether the platform actually serves `.mp4`/`.mov`
files through this endpoint yet is unconfirmed. If it doesn't, `list_media()`
will simply return no matching candidates each poll — nothing breaks, it
just never finds anything to download.

- **Media Files API** (`dji.getfuturised.com`) — `x-api-key` auth; lists
  uploaded media and returns temporary S3 download URLs. Camera suffixes:
  Wide (`_W`), Zoom (`_Z`), Thermal (`_T`), Split (`_S`).
- **Telemetry API** (`api.getfuturised.com/getDJIData`) — bearer-token auth;
  real-time drone state, not used by `--poll-api` (kept in `api_client.py`
  for future use). Coordinate values use inconsistent European number
  formatting (`parse_telemetry_coord` handles the known variants).

`api_client.py` has no third-party dependencies (stdlib `urllib`) and is
fully unit-tested, including the poll+process loop (`TestPollApiVideoOnce`
in `test/test_unit.py`).

## Docker Setup

Separate image from the UGV (no ROS2): Python 3.10 slim + CUDA PyTorch
(cu121 wheels — they fall back to CPU on hosts without a GPU). GPU access is
wired via `deploy.resources` in `docker-compose.uav.yml` and the
`nvidia-container-toolkit`; remove the `deploy` block to run CPU-only.

| Host Path | Container Path | Purpose |
|---|---|---|
| `./src/triffid_uav_perception/` | `/app/src/triffid_uav_perception/` | Source code (editable) |
| `./src/triffid_telesto/` | `/app/src/triffid_telesto/` | TELESTO REST client (for `--post-telesto`) |
| `./uav_videos/` | `/app/videos/` | Input videos |
| `./uav_data/` | `/app/uav_data/` | Additional input media |
| `./uav_samples/` | `/app/samples/` | Output GeoJSON |
| `./segformer_mit_b4_groundcover.pth` | `/app/segformer_mit_b4_groundcover.pth` | SegFormer checkpoint (read-only; default backend — mount is commented out in `docker-compose.uav.yml` until the file exists) |
| `./best.pt` | `/app/best.pt` | YOLO model, `--backend yolo` (read-only) |
| `./classes.txt` | `/app/classes.txt` | Class table (consistency test, `--backend yolo`) |

## Testing

```bash
./run_uav.sh test          # pytest inside the container
# or on the host (needs numpy/opencv/pytest; no GPU/YOLO/mmseg required —
# the model backends are exercised through mocks/fakes):
cd src/triffid_uav_perception && python3 -m pytest test/ -v
```

The suite covers the boundary-point reduction, pixel-GeoJSON feature building
(including polygon ring closure), per-track dedup (yolo backend) and the
always-emit no-tracking path (segformer backend), the segformer
connected-component blob extraction (against a fake mmseg result — no real
checkpoint needed), the approximate geo-dedup projection math and spatial
clustering (`geo_dedup.py` — closed-form geometry checks, no telemetry file
needed), the class-filter parsers, the `classes.txt` ↔ in-code table
consistency, and the FUTURISED API client.
