#!/usr/bin/env bash
# =============================================================
# TRIFFID UAV Perception – All-in-one runner
# =============================================================
# HELP-START
# Usage:
#   ./run_uav.sh build              # Build Docker image
#   ./run_uav.sh video <vid> [N]    # Process video → pixel-space GeoJSON (every Nth frame, default 5)
#   ./run_uav.sh stop               # Stop container
#   ./run_uav.sh shell              # Open bash inside the container
#   ./run_uav.sh test               # Run unit tests
#   ./run_uav.sh status             # Show container status
#   ./run_uav.sh help               # Show this help
#
# Environment variables:
#   MODEL             YOLO model path inside container (default: /app/best.pt)
#   CONFIDENCE        Detection threshold              (default: 0.5)
#   IMGSZ             YOLO input size                  (default: 1280)
#   SAMPLE_SECONDS    Min seconds between emissions of the same track id
#                                                      (default: 1.0, 0 = every frame)
#   TRACKER           Ultralytics tracker config       (default: bytetrack.yaml)
#   CLASSES           Comma-separated class ids/labels allowlist (default: all)
#   POST_TELESTO      1 = upload result to the TELESTO backend (default: 0;
#                     only meaningful once coordinates are geographic)
#   TELESTO_BASE_URL  TELESTO API base URL override    (default: built-in)
# HELP-END
# =============================================================
set -euo pipefail
cd "$(dirname "$0")"

# Load .env if present (never committed — see .env.example)
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

CONTAINER=triffid_uav_perception
COMPOSE_FILE=docker-compose.uav.yml
MODEL="${MODEL:-/app/best.pt}"
CONFIDENCE="${CONFIDENCE:-0.5}"
IMGSZ="${IMGSZ:-1280}"
SAMPLE_SECONDS="${SAMPLE_SECONDS:-1.0}"
TRACKER="${TRACKER:-bytetrack.yaml}"
CLASSES="${CLASSES:-}"
POST_TELESTO="${POST_TELESTO:-0}"

# Common Python command prefix
PY_ENV="PYTHONPATH=/app/src/triffid_uav_perception:/app/src"
PY_CMD="python -m triffid_uav_perception.uav_node"
PY_ARGS="--model $MODEL --confidence $CONFIDENCE --imgsz $IMGSZ"

# ── helpers ──────────────────────────────────────────────────

_running() { docker ps -q -f name="$CONTAINER" 2>/dev/null | grep -q .; }

_to_container_path() {
    # Map common host paths to mounted container paths.
    # Accepts either container paths (/app/...) or host-relative paths.
    local p="$1"
    if [[ "$p" == /app/* ]]; then
        echo "$p"
        return 0
    fi

    local clean="${p#./}"
    if [[ "$clean" == uav_samples* ]]; then
        echo "/app/samples${clean#uav_samples}"
        return 0
    fi
    if [[ "$clean" == uav_videos* ]]; then
        echo "/app/videos${clean#uav_videos}"
        return 0
    fi
    if [[ "$clean" == uav_data* ]]; then
        echo "/app/uav_data${clean#uav_data}"
        return 0
    fi

    # Fallback: keep original input; caller may intentionally provide
    # a container-visible path.
    echo "$p"
}

_ensure_running() {
    if ! _running; then
        echo "▸ Starting container..."
        docker compose -f "$COMPOSE_FILE" up -d
        sleep 2
    fi
}

# ── commands ─────────────────────────────────────────────────

cmd_build() {
    echo "▸ Building UAV Docker image..."
    docker compose -f "$COMPOSE_FILE" build
    echo "✓ Build complete."
}

cmd_video() {
    local vid="${1:?Usage: ./run_uav.sh video <video_path> [stride]}"
    local stride="${2:-5}"
    _ensure_running

    local container_path
    container_path="$(_to_container_path "$vid")"

    if ! docker exec "$CONTAINER" test -f "$container_path"; then
        echo "✗ Video not found inside container: $container_path"
        echo "  Place it under ./uav_videos (or ./uav_data) and retry."
        return 1
    fi

    local extra_args=""
    [[ -n "$CLASSES" ]] && extra_args="$extra_args --classes $CLASSES"
    [[ "$POST_TELESTO" == "1" ]] && extra_args="$extra_args --post-telesto"

    echo "▸ Processing video: $vid → $container_path (every ${stride} frame, " \
         "conf=${CONFIDENCE}, sample=${SAMPLE_SECONDS}s)"
    docker exec -e "TELESTO_BASE_URL=${TELESTO_BASE_URL:-}" "$CONTAINER" bash -c \
        "$PY_ENV $PY_CMD $container_path $PY_ARGS --stride $stride --tracker $TRACKER --sample-seconds $SAMPLE_SECONDS --output /app/samples$extra_args"
    echo "✓ Done. GeoJSON in ./uav_samples/"
}

cmd_stop() {
    echo "▸ Stopping UAV container..."
    docker rm -f "$CONTAINER" 2>/dev/null || true
    echo "✓ Stopped."
}

cmd_shell() {
    _ensure_running
    echo "▸ Opening shell in $CONTAINER..."
    docker exec -it "$CONTAINER" bash -c "$PY_ENV exec bash"
}

cmd_test() {
    _ensure_running
    echo "▸ Running unit tests..."
    docker exec "$CONTAINER" bash -c \
        "cd /app && $PY_ENV python -m pytest src/triffid_uav_perception/test/ -v"
}

cmd_status() {
    if _running; then
        echo "✓ Container $CONTAINER is running."
        docker exec "$CONTAINER" bash -c "ps aux | grep python | grep -v grep" 2>/dev/null || true
    else
        echo "✗ Container $CONTAINER is not running."
    fi
}

cmd_help() {
    sed -n '/^# HELP-START/,/^# HELP-END/p' "$0" | sed '1d;$d;s/^# \{0,1\}//'
}

# ── dispatch ─────────────────────────────────────────────────

case "${1:-help}" in
    build)    cmd_build ;;
    video)    cmd_video "${2:-}" "${3:-}" ;;
    stop)     cmd_stop ;;
    shell)    cmd_shell ;;
    test)     cmd_test ;;
    status)   cmd_status ;;
    help|*)   cmd_help ;;
esac
