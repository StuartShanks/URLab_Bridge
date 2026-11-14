"""Exact descriptor and MessagePack Cartesian-pose stream codec."""
from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import msgpack

STREAM_KIND = "cartesian_pose"
PAYLOAD_FORMAT = "dense_rh_m_wxyz_f64le_dynamic_mesh_v1"
_FRAME_FIELDS = {"producer_boot_id", "stream_id", "stream_generation", "source_revision", "sequence", "frame_id", "has_source_time", "clock_epoch", "payload"}


def validate_stream_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    expected = {"kind", "schema_version", "producer_boot_id", "stream_id", "stream_generation", "source_revision", "payload_format"}
    if set(result) != expected or result.get("kind") != STREAM_KIND or result.get("schema_version") != 2 or result.get("payload_format") != PAYLOAD_FORMAT:
        raise ValueError("stream identity does not match the Cartesian pose schema")
    for name in ("producer_boot_id", "stream_id", "source_revision"):
        if not isinstance(result[name], str) or not result[name]: raise ValueError(f"{name} must be non-empty")
    _positive_i64(result["stream_generation"], "stream_generation")
    return result


def _validate_visualization(value: Mapping[str, Any]) -> dict[str, Any]:
    import struct
    if not isinstance(value, Mapping) or set(value) - {"deformables", "debug_meshes"} or not value:
        raise ValueError("visualization must contain deformables and/or debug_meshes")
    total = 0
    result: dict[str, Any] = {}
    for field in ("deformables", "debug_meshes"):
        rows = value.get(field, ())
        if not isinstance(rows, (list, tuple)) or len(rows) > 4096:
            raise ValueError(f"visualization.{field} must be a bounded sequence")
        converted, names = [], set()
        for row in rows:
            if not isinstance(row, Mapping): raise TypeError(f"visualization.{field} entries must be mappings")
            required = {"name", "vertex_positions_cm"} if field == "deformables" else {"name", "rgba", "positions_cm", "triangles"}
            allowed = required | ({"vertex_normals"} if field == "deformables" else set())
            if set(row) - allowed or not required <= set(row): raise ValueError(f"visualization.{field} entry has invalid fields")
            name = row["name"]
            if (not isinstance(name, str) or not name or len(name.encode("utf-8")) > 1024
                    or name in names):
                raise ValueError("dynamic mesh names must be unique, non-empty, and at most 1024 UTF-8 bytes")
            names.add(name); item = dict(row)
            if field == "deformables":
                positions, normals = item["vertex_positions_cm"], item.get("vertex_normals")
                if type(positions) is not bytes or len(positions) < 36 or len(positions) % 12: raise ValueError("deformable positions must be packed f32le xyz")
                if normals is not None and (type(normals) is not bytes or len(normals) != len(positions)): raise ValueError("deformable normals must match packed positions")
                for block in (positions, normals):
                    if block is not None and any(not math.isfinite(x) for (x,) in struct.iter_unpack("<f", block)): raise ValueError("deformable data contains non-finite values")
                total += len(positions) + (len(normals) if normals else 0)
            else:
                color = item["rgba"]
                if not isinstance(color, (tuple, list)) or len(color) != 4 or any(isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(float(x)) or not 0 <= x <= 1 for x in color): raise ValueError("debug mesh rgba must contain four finite [0,1] values")
                positions, triangles = item["positions_cm"], item["triangles"]
                if type(positions) is not bytes or len(positions) < 36 or len(positions) % 12: raise ValueError("debug positions must be packed f32le xyz")
                if type(triangles) is not bytes or len(triangles) < 12 or len(triangles) % 12: raise ValueError("debug triangles must be packed u32le triples")
                vertices = len(positions) // 12
                if any(not math.isfinite(x) for (x,) in struct.iter_unpack("<f", positions)): raise ValueError("debug positions contain non-finite values")
                if any(index >= vertices for (index,) in struct.iter_unpack("<I", triangles)): raise ValueError("debug triangle index is out of range")
                item["rgba"] = [float(x) for x in color]; total += len(positions) + len(triangles)
            if total > 128 * 1024 * 1024: raise ValueError("visualization exceeds 128 MiB")
            converted.append(item)
        if converted: result[field] = converted
    return result


def encode_pose_frame(header: Mapping[str, Any], payload: bytes,
                      visualization: Mapping[str, Any] | None = None) -> bytes:
    value = dict(header)
    if type(payload) is not bytes or not payload or len(payload) % 56:
        raise ValueError("payload must be non-empty whole 7*f64le transforms")
    has_time = value.get("has_source_time")
    expected = _FRAME_FIELDS | ({"source_time"} if has_time is True else set())
    if set(value) != expected - {"payload"} or type(has_time) is not bool:
        raise ValueError("frame header fields or source_time presence are invalid")
    for name in ("producer_boot_id", "stream_id", "source_revision"):
        if not isinstance(value[name], str) or not value[name]: raise ValueError(f"{name} must be non-empty")
    _positive_i64(value["stream_generation"], "stream_generation")
    _positive_i64(value["sequence"], "sequence")
    _nonnegative_i64(value["frame_id"], "frame_id")
    _nonnegative_i64(value["clock_epoch"], "clock_epoch")
    if has_time and (type(value["source_time"]) not in (int, float) or not math.isfinite(float(value["source_time"]))):
        raise ValueError("source_time must be finite")
    if has_time: value["source_time"] = float(value["source_time"])
    value["payload"] = payload
    if visualization is not None: value["visualization"] = _validate_visualization(visualization)
    return msgpack.packb(value, use_bin_type=True)


def decode_pose_frame(encoded: bytes, *, expected_payload_bytes: int | None = None) -> dict[str, Any]:
    if type(encoded) is not bytes or not encoded: raise ValueError("encoded frame must be non-empty bytes")
    try: value = msgpack.unpackb(encoded, raw=False, strict_map_key=True)
    except Exception as exc: raise ValueError(f"invalid pose frame MessagePack: {exc}") from exc
    if not isinstance(value, dict): raise ValueError("pose frame must be a map")
    payload = value.pop("payload", None)
    visualization = value.pop("visualization", None)
    # Encoding performs every identity/type/presence validation.
    encode_pose_frame(value, payload, visualization)
    if value.get("has_source_time") is True: value["source_time"] = float(value["source_time"])
    if expected_payload_bytes is not None and len(payload) != expected_payload_bytes:
        raise ValueError("pose payload length does not match the installed source")
    value["payload"] = payload
    if visualization is not None: value["visualization"] = _validate_visualization(visualization)
    return value


def _positive_i64(value: Any, name: str) -> None:
    if type(value) is not int or not 0 < value <= (1 << 63) - 1: raise ValueError(f"{name} must be positive signed64")

def _nonnegative_i64(value: Any, name: str) -> None:
    if type(value) is not int or not 0 <= value <= (1 << 63) - 1: raise ValueError(f"{name} must be nonnegative signed64")


def pack_dynamic_visualization(*, deformables: Sequence[Mapping[str, Any]] = (),
                               debug_meshes: Sequence[Mapping[str, Any]] = (),
                               max_bytes: int = 128 * 1024 * 1024) -> dict[str, Any]:
    """Pack caller-provided centimeter positions and triangle indices for the pose stream."""
    if type(max_bytes) is not int or max_bytes < 0 or max_bytes > 128 * 1024 * 1024:
        raise ValueError("dynamic visualization byte budget is invalid")
    if len(deformables) > 4096 or len(debug_meshes) > 4096:
        raise ValueError("dynamic mesh count exceeds limit")
    remaining = max_bytes
    def vertices(value: Any, name: str) -> bytes:
        nonlocal remaining
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or len(value) < 3:
            raise ValueError(f"{name} must be a sequence of at least three xyz rows")
        size = len(value) * 12
        if size > remaining: raise ValueError("dynamic visualization exceeds byte budget")
        remaining -= size
        flat: list[float] = []
        for row in value:
            if not isinstance(row, Sequence) or len(row) != 3: raise ValueError(f"{name} rows must have three coordinates")
            for x in row:
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                    raise ValueError(f"{name} coordinates must be finite")
                flat.append(float(x))
        return struct.pack(f"<{len(flat)}f", *flat)

    result: dict[str, Any] = {}
    if deformables:
        rows = []
        for row in deformables:
            if not isinstance(row, Mapping) or set(row) - {"name", "positions_cm", "normals"} or not {"name", "positions_cm"} <= set(row):
                raise ValueError("deformables need name, positions_cm, and optional normals")
            item = {"name": row["name"], "vertex_positions_cm": vertices(row["positions_cm"], "positions_cm")}
            if "normals" in row: item["vertex_normals"] = vertices(row["normals"], "normals")
            rows.append(item)
        result["deformables"] = rows
    if debug_meshes:
        rows = []
        for row in debug_meshes:
            if not isinstance(row, Mapping) or set(row) != {"name", "positions_cm", "triangles", "rgba"}:
                raise ValueError("debug meshes need name, positions_cm, triangles, and rgba")
            positions = vertices(row["positions_cm"], "positions_cm")
            triangle_rows = row["triangles"]
            if not isinstance(triangle_rows, Sequence) or len(triangle_rows) < 1:
                raise ValueError("triangles must be a non-empty sequence of index triples")
            triangle_bytes = len(triangle_rows) * 12
            if triangle_bytes > remaining: raise ValueError("dynamic visualization exceeds byte budget")
            remaining -= triangle_bytes
            indices: list[int] = []
            for triangle in triangle_rows:
                if not isinstance(triangle, Sequence) or len(triangle) != 3: raise ValueError("triangles must contain index triples")
                for index in triangle:
                    if type(index) is not int or index < 0 or index >= len(positions) // 12: raise ValueError("triangle index is out of range")
                    indices.append(index)
            rgba = row["rgba"]
            if not isinstance(rgba, Sequence) or len(rgba) != 4 or any(isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(float(x)) or not 0 <= x <= 1 for x in rgba): raise ValueError("rgba must contain four finite values in [0,1]")
            rows.append({"name": row["name"], "rgba": [float(x) for x in rgba], "positions_cm": positions,
                         "triangles": struct.pack(f"<{len(indices)}I", *indices)})
        result["debug_meshes"] = rows
    return _validate_visualization(result)
