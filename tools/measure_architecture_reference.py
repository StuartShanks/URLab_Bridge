#!/usr/bin/env python3
"""Measure the I00 MuJoCo architecture reference fixture.

This is a local CPU/model-state baseline only.  It does not launch Unreal,
render an image, measure latency, or make cross-version checkpoint claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = ROOT / "tests" / "fixtures" / "architecture_reference.xml"


def _cpu_identifier() -> str:
    """Return a small best-effort CPU label without adding a platform dependency."""
    processor = platform.processor().strip()
    if processor and processor.lower() not in {"x86_64", "amd64", "aarch64", "arm64"}:
        return processor
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip().lower() in {"model name", "hardware"}:
                return value.strip()
    return "unavailable"


def _file_identity(path: Path) -> dict[str, str]:
    contents = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(contents).hexdigest()}


def _model_binary(model: mujoco.MjModel) -> bytes:
    """Serialize the compiled model so its reported hash is model, not XML, identity."""
    with tempfile.TemporaryDirectory(prefix="urlab-architecture-reference-") as directory:
        path = Path(directory) / "model.mjb"
        mujoco.mj_saveModel(model, str(path))
        return path.read_bytes()


def _state_vector(model: mujoco.MjModel, data: mujoco.MjData, signature: int) -> np.ndarray:
    values = np.empty(mujoco.mj_stateSize(model, signature), dtype=np.float64)
    mujoco.mj_getState(model, data, values, signature)
    return values


def measure(fixture: Path, *, steps: int, continuation_steps: int,
            image_width: int, image_height: int) -> dict[str, Any]:
    if steps <= 0 or continuation_steps <= 0:
        raise ValueError("--steps and --continuation-steps must be positive")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("--image-width and --image-height must be positive")

    fixture = fixture.resolve()
    mesh_asset = fixture.parent / "architecture_reference_mesh.obj"
    model = mujoco.MjModel.from_xml_path(str(fixture))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    model_binary = _model_binary(model)
    signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)

    sensor_before = data.sensordata.copy()
    if model.nu:
        data.ctrl[0] = 0.65
    started = perf_counter()
    mujoco.mj_step(model, data, nstep=steps)
    finite_step_cpu_s = perf_counter() - started
    sensor_after = data.sensordata.copy()

    checkpoint = _state_vector(model, data, signature)
    restored = mujoco.MjData(model)
    mujoco.mj_setState(model, restored, checkpoint, signature)
    # Refresh derived fields for the restored data. This fixture has no control
    # callback; this script does not generalise that behaviour to other models.
    mujoco.mj_forward(model, restored)
    mujoco.mj_step(model, data, nstep=continuation_steps)
    mujoco.mj_step(model, restored, nstep=continuation_steps)
    continued = _state_vector(model, data, signature)
    restored_continued = _state_vector(model, restored, signature)
    difference = np.abs(continued - restored_continued)
    finite_state = bool(np.isfinite(checkpoint).all() and np.isfinite(continued).all()
                        and np.isfinite(restored_continued).all())
    finite_sensors = bool(np.isfinite(sensor_before).all() and np.isfinite(sensor_after).all())

    body_pose_f64_bytes = int(model.nbody) * (3 + 4) * np.dtype(np.float64).itemsize
    camera_pose_f64_bytes = int(model.ncam) * (3 + 4) * np.dtype(np.float64).itemsize
    configured_rgba8_bytes = image_width * image_height * 4
    return {
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu": _cpu_identifier(),
            "logical_cpu_count": os.cpu_count(),
        },
        "fixture": {
            "xml": _file_identity(fixture),
            "assets": [_file_identity(mesh_asset)],
        },
        "mujoco": {
            "python_version": mujoco.__version__,
            "native_version": mujoco.mj_versionString(),
        },
        "model": {
            "sha256": hashlib.sha256(model_binary).hexdigest(),
            "compiled_bytes": len(model_binary),
            "dims": {
                "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
                "na": int(model.na), "nbody": int(model.nbody), "ngeom": int(model.ngeom),
                "ncam": int(model.ncam), "nsensor": int(model.nsensor),
                "nsensordata": int(model.nsensordata),
            },
            "timestep_s": float(model.opt.timestep),
        },
        "native_integration_state": {
            "signature": signature,
            "elements": int(checkpoint.size),
            "bytes": int(checkpoint.nbytes),
            "dtype": str(checkpoint.dtype),
        },
        "cartesian_payload_estimates": {
            "body_pose_f64_bytes": body_pose_f64_bytes,
            "camera_pose_f64_bytes": camera_pose_f64_bytes,
            "combined_f64_bytes": body_pose_f64_bytes + camera_pose_f64_bytes,
            "excludes": "names, object IDs, scene/frame metadata, and encoding overhead",
        },
        "configured_image_bytes": {
            "width": image_width,
            "height": image_height,
            "format": "rgba8",
            "bytes": configured_rgba8_bytes,
            "note": "configured buffer size only; this runner performs no rendering",
        },
        "finite_step_cpu_measurement": {
            "steps": steps,
            "elapsed_s": finite_step_cpu_s,
            "per_step_s": finite_step_cpu_s / steps,
            "note": "local CPU measurement; not an Unreal, GPU, transport, or latency baseline",
        },
        "sensor_change": {
            "before": sensor_before.tolist(),
            "after": sensor_after.tolist(),
            "changed": bool(not np.array_equal(sensor_before, sensor_after)),
        },
        "finite_state_check": {
            "integration_state_finite": finite_state,
            "sensor_values_finite": finite_sensors,
            "all_finite": finite_state and finite_sensors,
        },
        "checkpoint_continuation": {
            "same_model_same_native_version": True,
            "continuation_steps": continuation_steps,
            "exact_match": bool(np.array_equal(continued, restored_continued)),
            "max_absolute_difference": float(difference.max(initial=0.0)),
            "scope": "comparison is only for this in-process model and native MuJoCo version",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--continuation-steps", type=int, default=24)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--output", type=Path, help="write JSON to this file as well as stdout")
    args = parser.parse_args()

    report = measure(
        args.fixture.resolve(), steps=args.steps,
        continuation_steps=args.continuation_steps,
        image_width=args.image_width, image_height=args.image_height,
    )
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    checks = report["checkpoint_continuation"]["exact_match"]
    checks = checks and report["sensor_change"]["changed"]
    checks = checks and report["finite_state_check"]["all_finite"]
    return 0 if checks else 2


if __name__ == "__main__":
    raise SystemExit(main())
