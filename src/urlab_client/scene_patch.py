"""Validation helpers for persistent, owner-authorized render scene patches."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


_PATCH_KEYS = {
    "materials", "geom_surfaces", "lights", "cameras", "geom_poses",
    "environment", "visualization_features",
}
_FEATURES = {
    "collision", "sites", "com", "inertia", "contact_points", "contact_forces",
    "contact_split", "perturbation", "camera_markers", "light_markers", "actuators",
    "tendons", "rangefinders", "constraints", "static_bodies", "auto_connect", "wrenches",
}


def _mapping(value: Any, name: str, allowed: set[str], target: str | None = None) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result = dict(value)
    unknown = result.keys() - allowed
    if unknown:
        raise ValueError(f"{name} has unknown fields: {', '.join(sorted(unknown))}")
    if target is not None and target not in result:
        raise ValueError(f"{name}.{target} is required")
    return result


def _finite(value: Any, name: str, *, minimum: float | None = None,
            maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum) or (
        maximum is not None and result > maximum
    ):
        raise ValueError(f"{name} is outside its valid range")
    return result


def _array(value: Any, name: str, size: int, *, minimum: float | None = None,
           maximum: float | None = None) -> list[float]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of {size} finite numbers")
    if len(value) != size:
        raise ValueError(f"{name} must contain exactly {size} numbers")
    return [_finite(item, f"{name}[{i}]", minimum=minimum, maximum=maximum)
            for i, item in enumerate(value)]


def _index(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _entries(value: Any, name: str, fields: Mapping[str, int | None], target: str,
             *, allow_empty: bool = False) -> list[dict[str, Any]]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence")
    seen: set[Any] = set()
    result: list[dict[str, Any]] = []
    for i, item in enumerate(value):
        entry = _mapping(item, f"{name}[{i}]", set(fields) | {target}, target)
        key = entry[target]
        if target.endswith("_index"):
            key = _index(key, f"{name}[{i}].{target}")
        elif not isinstance(key, str) or not key:
            raise ValueError(f"{name}[{i}].{target} must be a non-empty string")
        if key in seen:
            raise ValueError(f"{name} contains duplicate {target} {key!r}")
        seen.add(key)
        if not allow_empty and len(entry) == 1:
            raise ValueError(f"{name}[{i}] must change at least one property")
        for field, width in fields.items():
            if field not in entry:
                continue
            if width is None:
                if type(entry[field]) is not bool:
                    raise TypeError(f"{name}[{i}].{field} must be bool")
            elif width == 0:
                entry[field] = _finite(entry[field], f"{name}[{i}].{field}", minimum=0.0)
            else:
                entry[field] = _array(entry[field], f"{name}[{i}].{field}", width)
        result.append(entry)
    if not result:
        raise ValueError(f"{name} must be non-empty")
    return result


def validate_scene_patch(patch: Mapping[str, Any]) -> dict[str, Any]:
    """Return a validated JSON-ready patch; native validation remains authoritative."""
    result = dict(_mapping(patch, "patch", _PATCH_KEYS))
    if not any(key in result for key in _PATCH_KEYS):
        raise ValueError("patch must contain at least one supported change")
    for key, fields, target in (
        ("materials", {"rgba": 4, "texrepeat": 2, "emission": 0,
                        "specular": 0, "shininess": 0, "reflectance": 0,
                        "metallic": 0, "roughness": 0, "texuniform": None}, "material_index"),
        ("geom_surfaces", {"rgba": 4, "texuniform_scale": 2}, "geom_index"),
        ("lights", {"color_rgba": 4, "intensity": 0, "range_m": 0,
                    "source_radius_m": 0, "inner_cone_degrees": 0,
                    "outer_cone_degrees": 0, "enabled": None,
                    "cast_shadows": None}, "name"),
        ("geom_poses", {"position_m": 3, "quaternion_wxyz": 4}, "geom_index"),
    ):
        if key not in result:
            continue
        converted = []
        for entry in _entries(result[key], key, fields, target):
            if "quaternion_wxyz" in entry:
                q = entry["quaternion_wxyz"]
                norm = math.sqrt(sum(x * x for x in q))
                if not math.isfinite(norm) or norm < 1e-8:
                    raise ValueError("geom pose quaternion must be non-zero")
                entry["quaternion_wxyz"] = [x / norm for x in q]
            for field in ("rgba", "color_rgba"):
                if field in entry:
                    entry[field] = _array(entry[field], f"{key}.{field}", 4,
                                          minimum=0.0, maximum=1.0)
            converted.append(entry)
        result[key] = converted

    if "geom_surfaces" in result:
        for i, entry in enumerate(result["geom_surfaces"]):
            if "material_index" in entry:
                entry["material_index"] = _index(entry["material_index"], f"geom_surfaces[{i}].material_index")
    if "cameras" in result:
        raw_cameras = result["cameras"]
        if isinstance(raw_cameras, (str, bytes, bytearray)) or not isinstance(raw_cameras, Sequence) or not raw_cameras:
            raise ValueError("cameras must be a non-empty sequence")
        result["cameras"] = []
        seen_cameras: set[str] = set()
        camera_fields = {"name", "mode", "optics", "depth_near_m", "depth_far_m"}
        for i, raw_camera in enumerate(raw_cameras):
            camera = _mapping(raw_camera, f"cameras[{i}]", camera_fields, "name")
            name = camera["name"]
            if not isinstance(name, str) or not name:
                raise ValueError(f"cameras[{i}].name must be a non-empty string")
            if name in seen_cameras:
                raise ValueError(f"cameras contains duplicate name {name!r}")
            seen_cameras.add(name)
            if len(camera) == 1:
                raise ValueError(f"cameras[{i}] must change at least one property")
            if "mode" in camera and camera["mode"] not in {"real", "depth", "semantic", "instance"}:
                raise ValueError(f"cameras[{i}].mode is unsupported")
            if "optics" in camera:
                optics = _mapping(camera["optics"], f"cameras[{i}].optics",
                                  {"resolution", "projection", "vertical_fov_degrees",
                                   "orthographic_width_m", "intrinsics", "clip_near_m",
                                   "clip_far_m"})
                required_optics = {"resolution", "projection", "vertical_fov_degrees",
                                   "orthographic_width_m", "clip_near_m", "clip_far_m"}
                if not required_optics.issubset(optics):
                    raise ValueError(f"cameras[{i}].optics must contain a complete optics configuration")
                resolution = _mapping(optics["resolution"], f"cameras[{i}].optics.resolution",
                                      {"width", "height"})
                if set(resolution) != {"width", "height"} or any(type(resolution.get(x)) is not int for x in ("width", "height")) or min(resolution["width"], resolution["height"]) <= 0:
                    raise ValueError(f"cameras[{i}].optics.resolution must contain positive integer dimensions")
                if optics.get("projection") not in {"perspective", "orthographic"}:
                    raise ValueError(f"cameras[{i}].optics.projection is unsupported")
                for field in ("vertical_fov_degrees", "orthographic_width_m", "clip_near_m", "clip_far_m"):
                    optics[field] = _finite(optics[field], f"cameras[{i}].optics.{field}", minimum=0.0)
                if "intrinsics" in optics:
                    intr = _mapping(optics["intrinsics"], f"cameras[{i}].optics.intrinsics",
                                    {"fx", "fy", "cx", "cy"})
                    if set(intr) != {"fx", "fy", "cx", "cy"}:
                        raise ValueError(f"cameras[{i}].optics.intrinsics must contain fx, fy, cx, cy")
                    optics["intrinsics"] = {k: _finite(v, f"cameras[{i}].optics.intrinsics.{k}") for k, v in intr.items()}
                if optics["clip_far_m"] <= optics["clip_near_m"]:
                    raise ValueError(f"cameras[{i}].optics clip_far_m must exceed clip_near_m")
                camera["optics"] = optics
            for field in ("depth_near_m", "depth_far_m"):
                if field in camera:
                    camera[field] = _finite(camera[field], f"cameras[{i}].{field}", minimum=0.0)
            if ("depth_near_m" in camera) != ("depth_far_m" in camera):
                raise ValueError(f"cameras[{i}] must provide both depth range values")
            if "depth_far_m" in camera and camera["depth_far_m"] <= camera["depth_near_m"]:
                raise ValueError(f"cameras[{i}].depth_far_m must exceed depth_near_m")
            result["cameras"].append(camera)

    if "environment" in result:
        fields = {"ambient_color_rgba": 4, "ambient_intensity": 0,
                  "sky_top_rgba": 4, "sky_bottom_rgba": 4,
                  "skybox_enabled": None, "headlight_enabled": None,
                  "headlight_color_rgba": 4, "headlight_intensity": 0}
        env = dict(_mapping(result["environment"], "environment", set(fields)))
        if not env:
            raise ValueError("environment patch must change at least one property")
        for field, width in fields.items():
            if field not in env:
                continue
            if width == 4:
                env[field] = _array(env[field], f"environment.{field}", width, minimum=0.0, maximum=1.0)
            elif width == 0:
                env[field] = _finite(env[field], f"environment.{field}", minimum=0.0)
            elif type(env[field]) is not bool:
                raise TypeError(f"environment.{field} must be bool")
        result["environment"] = env

    if "visualization_features" in result:
        features = result["visualization_features"]
        if isinstance(features, (str, bytes, bytearray)) or not isinstance(features, Sequence):
            raise TypeError("visualization_features must be a sequence of feature names")
        if any(not isinstance(x, str) or x not in _FEATURES for x in features):
            raise ValueError("visualization_features contains an unsupported feature")
        if len(set(features)) != len(features):
            raise ValueError("visualization_features contains duplicates")
        result["visualization_features"] = list(features)
    return result


def validate_frame_visualization(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate payload references for Cartesian deformable/debug frame data."""
    allowed = {"deformables", "debug_meshes"}
    result = dict(_mapping(value, "visualization", allowed))
    if not result:
        raise ValueError("visualization must contain at least one frame payload")

    def view(raw: Any, name: str) -> dict[str, Any]:
        item = _mapping(raw, name, {"payload", "byte_offset", "byte_length"}, "payload")
        payload = _mapping(item["payload"], f"{name}.payload", {"blob_id", "sha256"})
        if set(payload) != {"blob_id", "sha256"} or any(not isinstance(x, str) or not x for x in payload.values()):
            raise ValueError(f"{name}.payload must contain blob_id and sha256")
        offset, length = item.get("byte_offset"), item.get("byte_length")
        if type(offset) is not int or offset < 0 or type(length) is not int or length <= 0:
            raise ValueError(f"{name} requires a non-negative offset and positive byte length")
        return {"payload": payload, "byte_offset": offset, "byte_length": length}

    for field in allowed:
        if field not in result:
            continue
        rows = result[field]
        if isinstance(rows, (str, bytes, bytearray)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError(f"visualization.{field} must be a non-empty sequence")
        converted = []
        names: set[str] = set()
        for index, row in enumerate(rows):
            name = f"visualization.{field}[{index}]"
            if field == "deformables":
                item = _mapping(row, name, {"name", "vertex_positions_cm", "vertex_normals"}, "name")
                required = {"name", "vertex_positions_cm"}
                if not required.issubset(item):
                    raise ValueError(f"{name} requires a name and vertex_positions_cm")
                item["vertex_positions_cm"] = view(item["vertex_positions_cm"], f"{name}.vertex_positions_cm")
                if "vertex_normals" in item:
                    item["vertex_normals"] = view(item["vertex_normals"], f"{name}.vertex_normals")
            else:
                item = _mapping(row, name, {"name", "rgba", "positions_cm", "triangles"}, "name")
                if set(item) != {"name", "rgba", "positions_cm", "triangles"}:
                    raise ValueError(f"{name} requires name, rgba, positions_cm, and triangles")
                item["rgba"] = _array(item["rgba"], f"{name}.rgba", 4, minimum=0.0, maximum=1.0)
                item["positions_cm"] = view(item["positions_cm"], f"{name}.positions_cm")
                item["triangles"] = view(item["triangles"], f"{name}.triangles")
            if not isinstance(item["name"], str) or not item["name"] or item["name"] in names:
                raise ValueError(f"{name}.name must be unique and non-empty within its frame group")
            names.add(item["name"])
            converted.append(item)
        result[field] = converted
    return result
