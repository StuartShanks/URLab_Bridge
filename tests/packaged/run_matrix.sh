#!/usr/bin/env bash
# Current typed packaged acceptance. Usage:
#   tests/packaged/run_matrix.sh /abs/fresh/StagedBuilds/Linux/URLabTest.sh [pytest args]
set -euo pipefail

BINARY="${1:-}"
[[ -n "$BINARY" ]] || { echo "usage: $0 /abs/path/to/URLabTest.sh [pytest args]" >&2; exit 2; }
shift
[[ "$BINARY" = /* ]] || { echo "packaged launcher must be an absolute path: $BINARY" >&2; exit 2; }
[[ -x "$BINARY" ]] || { echo "packaged launcher is not executable: $BINARY" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIDGE="$(cd "$HERE/../.." && pwd)"
WORKSPACE="$(cd "$BRIDGE/.." && pwd)"
PY="${PYTHON:-$BRIDGE/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "python not found: $PY" >&2; exit 2; }
export URLAB_RENDER_SERVER="$BINARY" URLAB_RENDER_TARGET=packaged URLAB_LIVE=1
export URLAB_CAMERA_MONITOR="${URLAB_CAMERA_MONITOR:-1}"
RESULTS_INPUT="${URLAB_PACKAGED_RESULTS_DIR:-$WORKSPACE/audit_docs/implementation_runs/packaged_$(date +%Y%m%d_%H%M%S)_$$}"
mkdir -p "$RESULTS_INPUT"
RESULTS_DIR="$(cd "$RESULTS_INPUT" && pwd)"
export URLAB_PACKAGED_RESULTS_DIR="$RESULTS_DIR"

run() {
  local label="$1"
  shift
  echo
  echo "==> [$label] $*"
  set +e
  "$@" 2>&1 | tee "$RESULTS_DIR/$label.log"
  local command_status="${PIPESTATUS[0]}"
  set -e
  if (( command_status != 0 )); then
    echo "FAILED [$label] exit=$command_status log=$RESULTS_DIR/$label.log" >&2
  fi
  return "$command_status"
}

echo "Packaged acceptance results: $RESULTS_DIR"

# Render is the only gRPC cell. The test's existing parameters are exactly
# gRPC/network, ZMQ/network, and ZMQ/SHM and cover XML+assets, MJB, MJZ,
# RGB/depth/segmentation/history/overrides plus the packaged editor boundary.
run render "$PY" -m pytest -q -s \
  "$BRIDGE/tests/integration/test_typed_render_smoke.py" \
  "$BRIDGE/tests/integration/test_typed_neutral_render_smoke.py" \
  --basetemp "$RESULTS_DIR/render-pytest" "$@"

# Simulation remains ZMQ-only, once per selected data policy.
for data in network shm; do
  run "simulation-$data" "$PY" "$WORKSPACE/audit_docs/implementation_runs/production_control/live_production_control_smoke.py" \
    --packaged "$BINARY" --data "$data" --output-dir "$RESULTS_DIR/simulation-$data"
done

# Viewer camera output plus independent-reader/source lifecycle.
for data in network shm; do
  run "live-camera-$data" "$PY" "$WORKSPACE/audit_docs/implementation_runs/live_camera_20260922/run_live_camera_gate.py" "$data"
  run "two-viewer-$data" "$PY" "$WORKSPACE/audit_docs/implementation_runs/live_camera_20260922/run_two_viewer_lifecycle_gate.py" "$data"
done

# Parallel pool, worker death, and fresh replacement pool.
run pool "$PY" -m pytest -q -s \
  "$BRIDGE/tests/integration/test_typed_render_pool_smoke.py" \
  --basetemp "$RESULTS_DIR/pool-pytest" "$@"
