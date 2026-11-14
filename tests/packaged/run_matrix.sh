#!/usr/bin/env bash
# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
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
PY="${PYTHON:-$BRIDGE/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "python not found: $PY" >&2; exit 2; }
export URLAB_RENDER_SERVER="$BINARY" URLAB_RENDER_TARGET=packaged URLAB_LIVE=1
export URLAB_CAMERA_MONITOR="${URLAB_CAMERA_MONITOR:-1}"
RESULTS_INPUT="${URLAB_PACKAGED_RESULTS_DIR:-${TMPDIR:-/tmp}/urlab_packaged_$(date +%Y%m%d_%H%M%S)_$$}"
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

# Parallel pool, worker death, and fresh replacement pool.
run pool "$PY" -m pytest -q -s \
  "$BRIDGE/tests/integration/test_typed_render_pool_smoke.py" \
  --basetemp "$RESULTS_DIR/pool-pytest" "$@"

# Simulation workflow over ZMQ/network and ZMQ/SHM: native source manifest,
# exclusive control claim/refusal/handoff, ctrl write and stepping checked
# against local MuJoCo, and a camera stream tracking simulation time.
run simulation "$PY" -m pytest -q -s \
  "$BRIDGE/tests/integration/test_typed_simulation_smoke.py" \
  --basetemp "$RESULTS_DIR/simulation-pytest" "$@"

# Two independent viewers over ZMQ/network and ZMQ/SHM: concurrent camera
# readers, reader close, and source replacement forcing an isolated reopen.
run viewer-lifecycle "$PY" -m pytest -q -s \
  "$BRIDGE/tests/integration/test_typed_viewer_lifecycle_smoke.py" \
  --basetemp "$RESULTS_DIR/viewer-lifecycle-pytest" "$@"
