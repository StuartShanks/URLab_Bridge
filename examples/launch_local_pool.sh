#!/usr/bin/env bash
# Launch current packaged render workers and capture typed frames.
# Usage: URLAB_SERVER_LAUNCHER=/path/to/URLabTest.sh bash examples/launch_local_pool.sh [workers] [scene.xml] [camera]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BRIDGE="$(cd "$HERE/.." && pwd)"
WORKERS="${1:-2}"
SCENE="${2:-$BRIDGE/tests/fixtures/robot_workbench.xml}"
CAMERA="${3:-hero}"
SERVER="${URLAB_SERVER_LAUNCHER:-}"

if [[ ! "$WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  echo "workers must be a positive integer" >&2
  exit 2
fi
if [[ -z "$SERVER" || ! -x "$SERVER" ]]; then
  echo "set URLAB_SERVER_LAUNCHER to an executable current packaged URLabTest.sh" >&2
  exit 2
fi
if [[ ! -f "$SCENE" ]]; then
  echo "scene not found: $SCENE" >&2
  exit 2
fi

PYTHON="${URLAB_PYTHON:-$BRIDGE/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment not found: $PYTHON; set URLAB_PYTHON" >&2
  exit 2
fi

export PYTHONPATH="$BRIDGE/src${PYTHONPATH:+:$PYTHONPATH}"
export URLAB_POOL_WORKERS="$WORKERS" URLAB_POOL_SCENE="$SCENE" URLAB_POOL_CAMERA="$CAMERA"
"$PYTHON" - <<'PY'
import os
import subprocess
import sys
from pathlib import Path

from urlab_client import RenderServer

bridge = Path(os.environ["PYTHONPATH"].split(":", 1)[0]).parent
with RenderServer.launch_pool(
    int(os.environ["URLAB_POOL_WORKERS"]),
    binary=os.environ["URLAB_SERVER_LAUNCHER"],
    target="packaged",
    command="zmq",
    data="network",
    auto_port=True,
) as farm:
    subprocess.run(
        [sys.executable, str(bridge / "examples" / "render_pool_example.py"),
         "--xml", os.environ["URLAB_POOL_SCENE"], "--endpoints", ",".join(farm.endpoints),
         "--cameras", os.environ["URLAB_POOL_CAMERA"]],
        check=True,
    )
PY
