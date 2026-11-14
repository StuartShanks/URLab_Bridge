"""Exact MessagePack codec for completed live camera frames."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import msgpack

_ENCODING_BPP = {"rgba8": 4, "depth_f32le": 4, "seg_i32x2le": 8}


def validate_camera_stream_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    expected = {"kind", "schema_version", "producer_boot_id", "stream_id",
                "stream_generation", "source_revision", "camera_name",
                "camera_configuration_revision", "encoding", "width", "height",
                "stride_bytes"}
    if set(result) != expected or result.get("kind") != "camera_frame" or result.get("schema_version") != 1:
        raise ValueError("stream identity does not match the camera-frame schema")
    for name in ("producer_boot_id", "stream_id", "source_revision", "camera_name"):
        _nonempty(result[name], name)
    _positive_i64(result["stream_generation"], "stream_generation")
    _positive_i64(result["camera_configuration_revision"], "camera_configuration_revision")
    _image_layout(result)
    return result


def decode_camera_frame(encoded: bytes, *, max_pixel_bytes: int | None = None) -> dict[str, Any]:
    if type(encoded) is not bytes or not encoded:
        raise ValueError("encoded frame must be non-empty bytes")
    try:
        value = msgpack.unpackb(encoded, raw=False, strict_map_key=True)
    except Exception as exc:
        raise ValueError(f"invalid camera frame MessagePack: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("camera frame must be a map")
    has_time = value.get("has_source_time")
    expected = {"producer_boot_id", "stream_id", "stream_generation", "source_revision",
                "sequence", "camera_name", "scene_revision", "frame_id", "clock_epoch",
                "has_source_time", "acquisition_unix_time", "encoding", "width", "height",
                "stride_bytes", "camera_configuration_revision", "capture_serial", "pixels"}
    if has_time is True: expected.add("source_time")
    if type(has_time) is not bool or set(value) != expected:
        raise ValueError("camera frame fields or source_time presence are invalid")
    for name in ("producer_boot_id", "stream_id", "source_revision", "camera_name", "scene_revision"):
        _nonempty(value[name], name)
    if value["scene_revision"] != value["source_revision"]:
        raise ValueError("camera frame scene/source revision mismatch")
    for name in ("stream_generation", "sequence", "camera_configuration_revision", "capture_serial"):
        _positive_i64(value[name], name)
    for name in ("frame_id", "clock_epoch"):
        _nonnegative_i64(value[name], name)
    if has_time:
        if not _finite(value["source_time"]): raise ValueError("source_time must be finite")
        value["source_time"] = float(value["source_time"])
    if not _finite(value["acquisition_unix_time"]) or float(value["acquisition_unix_time"]) < 0:
        raise ValueError("acquisition_unix_time must be finite and nonnegative")
    value["acquisition_unix_time"] = float(value["acquisition_unix_time"])
    _image_layout(value)
    pixels = value["pixels"]
    if type(pixels) is not bytes or len(pixels) != value["stride_bytes"] * value["height"]:
        raise ValueError("camera pixels do not match the image layout")
    if max_pixel_bytes is not None and (type(max_pixel_bytes) is not int or max_pixel_bytes < 0 or len(pixels) > max_pixel_bytes):
        raise ValueError("camera pixels exceed the decode bound")
    return value


def _image_layout(value: Mapping[str, Any]) -> None:
    encoding = value.get("encoding")
    if encoding not in _ENCODING_BPP: raise ValueError("unsupported camera encoding")
    for name in ("width", "height", "stride_bytes"): _positive_i64(value.get(name), name)
    if value["stride_bytes"] != value["width"] * _ENCODING_BPP[encoding]:
        raise ValueError("camera stride is not canonical")

def _nonempty(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value: raise ValueError(f"{name} must be non-empty")

def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))

def _positive_i64(value: Any, name: str) -> None:
    if type(value) is not int or not 0 < value <= (1 << 63) - 1: raise ValueError(f"{name} must be positive signed64")

def _nonnegative_i64(value: Any, name: str) -> None:
    if type(value) is not int or not 0 <= value <= (1 << 63) - 1: raise ValueError(f"{name} must be nonnegative signed64")
