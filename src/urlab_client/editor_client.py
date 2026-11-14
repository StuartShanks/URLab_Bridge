"""Explicit typed client for URLab's editor-only authoring service."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .connection import Connection, PendingResult

EditorReply = Mapping[str, Any] | PendingResult


class EditorClient:
    """Passive facade over the retained scene, PIE, and outliner operations."""

    __slots__ = ("_boot_id", "_connection", "_session_id", "outliner", "pie", "scene")

    def __init__(self, connection: Connection) -> None:
        if connection.closed:
            raise RuntimeError("connection is closed")
        metadata = connection.metadata
        if "editor" not in metadata.services:
            raise RuntimeError("connection does not advertise the editor service")
        if "accept_editor_commands" not in metadata.permissions:
            raise PermissionError("connection was not granted accept_editor_commands")
        self._connection = connection
        self._boot_id = metadata.boot_id
        self._session_id = metadata.session_id
        self.scene = EditorScene(self)
        self.pie = EditorPIE(self)
        self.outliner = EditorOutliner(self)

    @property
    def connection(self) -> Connection:
        return self._connection

    def collect(self, pending: PendingResult) -> EditorReply:
        if not isinstance(pending, PendingResult) or not pending.ticket.op.startswith("editor_"):
            raise ValueError("pending must belong to an editor operation")
        self._validate()
        return self._connection.execute(pending.ticket)

    def _rpc(self, operation: str, body: Mapping[str, Any]) -> EditorReply:
        self._validate()
        return self._connection.rpc(f"editor_{operation}", body)

    def _validate(self) -> None:
        if self._connection.closed:
            raise RuntimeError("connection is closed")
        metadata = self._connection.metadata
        if (metadata.boot_id, metadata.session_id) != (self._boot_id, self._session_id):
            raise RuntimeError("Connection identity changed; create a new EditorClient")
        if "editor" not in metadata.services:
            raise RuntimeError("Connection no longer advertises editor")
        if "accept_editor_commands" not in metadata.permissions:
            raise PermissionError("Connection no longer grants accept_editor_commands")


class EditorScene:
    __slots__ = ("_client",)

    def __init__(self, client: EditorClient) -> None: self._client = client

    def create_level(self, name: str, *, force_overwrite: bool = False) -> EditorReply:
        return self._client._rpc("create_level", {"name": name, "force_overwrite": force_overwrite})

    def current_level(self) -> EditorReply: return self._client._rpc("current_level", {})
    def destroy_asset(self, asset_path: str) -> EditorReply: return self._client._rpc("destroy_asset", {"asset_path": asset_path})
    def snapshot(self) -> EditorReply: return self._client._rpc("snapshot", {})

    def duplicate_actor(self, target: str, new_actor_id: str, *, target_by: str | None = None,
                        location: Sequence[float] | None = None) -> EditorReply:
        body = {"target": target, "new_actor_id": new_actor_id}
        _optional(body, "target_by", target_by); _optional_vector(body, "location", location)
        return self._client._rpc("duplicate_actor", body)

    def actor_hierarchy(self, target: str, *, target_by: str | None = None) -> EditorReply:
        body = {"target": target}; _optional(body, "target_by", target_by)
        return self._client._rpc("actor_hierarchy", body)

    def ensure_manager(self) -> EditorReply: return self._client._rpc("ensure_manager", {})
    def load_level(self, level_path: str) -> EditorReply: return self._client._rpc("load_level", {"level_path": level_path})
    def save_level(self) -> EditorReply: return self._client._rpc("save_level", {})

    def import_xml(self, path: str, *, force_reimport: bool = False) -> EditorReply:
        return self._client._rpc("import_xml", {"path": path, "force_reimport": force_reimport})

    def spawn_actor(self, blueprint: str, actor_id: str, *, location: Sequence[float] = (0, 0, 0),
                    scale: Sequence[float] = (1, 1, 1), rotation_quat: Sequence[float] | None = None,
                    rotation_euler: Sequence[float] | None = None) -> EditorReply:
        body = {"blueprint": blueprint, "actor_id": actor_id, "location": _vector(location), "scale": _vector(scale)}
        _rotation(body, rotation_quat, rotation_euler)
        return self._client._rpc("spawn_actor", body)

    def spawn_grid(self, blueprint: str, base_actor_id: str, count_x: int, count_y: int, *,
                   spacing: Sequence[float], origin: Sequence[float] = (0, 0, 0),
                   scale: Sequence[float] = (1, 1, 1), rotation_quat: Sequence[float] | None = None,
                   rotation_euler: Sequence[float] | None = None) -> EditorReply:
        body = {"blueprint": blueprint, "base_actor_id": base_actor_id, "count_x": count_x,
                "count_y": count_y, "spacing": _vector(spacing), "origin": _vector(origin), "scale": _vector(scale)}
        _rotation(body, rotation_quat, rotation_euler)
        return self._client._rpc("spawn_grid", body)

    def spawn_light(self, kind: str, actor_id: str, *, location: Sequence[float] = (0, 0, 0),
                    rotation_euler: Sequence[float] = (0, 0, 0), scale: Sequence[float] = (1, 1, 1),
                    intensity: float = 1000.0, color: Sequence[float] = (1, 1, 1)) -> EditorReply:
        return self._client._rpc("spawn_light", {"kind": kind, "actor_id": actor_id,
            "location": _vector(location), "rotation_euler": _vector(rotation_euler), "scale": _vector(scale),
            "intensity": float(intensity), "color": _vector(color)})

    def remove_actor(self, target: str, *, target_by: str | None = None) -> EditorReply:
        body = {"target": target}; _optional(body, "target_by", target_by)
        return self._client._rpc("remove_actor", body)

    def set_actor_transform(self, target: str, *, target_by: str | None = None,
                            location: Sequence[float] | None = None,
                            rotation_quat: Sequence[float] | None = None,
                            rotation_euler: Sequence[float] | None = None) -> EditorReply:
        body = {"target": target}; _optional(body, "target_by", target_by)
        _optional_vector(body, "location", location); _rotation(body, rotation_quat, rotation_euler)
        return self._client._rpc("set_actor_transform", body)


class EditorPIE:
    __slots__ = ("_client",)
    def __init__(self, client: EditorClient) -> None: self._client = client
    def begin(self, *, level_path: str | None = None, timeout_s: float = 30.0) -> EditorReply:
        body: dict[str, Any] = {"timeout_s": float(timeout_s)}; _optional(body, "level_path", level_path)
        return self._client._rpc("begin_pie", body)
    def stop(self) -> EditorReply: return self._client._rpc("stop_pie", {})
    def status(self) -> EditorReply: return self._client._rpc("pie_status", {})


class EditorOutliner:
    __slots__ = ("_client",)
    def __init__(self, client: EditorClient) -> None: self._client = client
    def list_actors(self) -> EditorReply: return self._client._rpc("list_actors", {})
    def find_actors(self, *, class_filter: str | None = None, tag: str | None = None,
                    name_prefix: str | None = None, in_pie: bool | None = None) -> EditorReply:
        body: dict[str, Any] = {}
        for key, value in (("class_filter", class_filter), ("tag", tag), ("name_prefix", name_prefix), ("in_pie", in_pie)):
            _optional(body, key, value)
        return self._client._rpc("find_actors", body)
    def get_actor_bounds(self, target: str, *, target_by: str | None = None,
                         components_only: bool = False) -> EditorReply:
        body = {"target": target, "components_only": components_only}; _optional(body, "target_by", target_by)
        return self._client._rpc("get_actor_bounds", body)
    def list_blueprints(self) -> EditorReply: return self._client._rpc("list_blueprints", {})
    def select_actor(self, target: str, *, target_by: str | None = None) -> EditorReply:
        body = {"target": target}; _optional(body, "target_by", target_by)
        return self._client._rpc("select_actor", body)
    def add_quick_convert(self, target: str, *, target_by: str | None = None, static: bool = False,
                          complex_mesh: bool = False, coacd_threshold: float = 0.05,
                          driven_by_unreal: bool = False, friction: Sequence[float] = (1, 0.005, 0.0001)) -> EditorReply:
        body = {"target": target, "static": static, "complex_mesh": complex_mesh,
                "coacd_threshold": float(coacd_threshold), "driven_by_unreal": driven_by_unreal,
                "friction": _vector(friction)}; _optional(body, "target_by", target_by)
        return self._client._rpc("add_quick_convert", body)
    def remove_quick_convert(self, target: str, *, target_by: str | None = None) -> EditorReply:
        body = {"target": target}; _optional(body, "target_by", target_by)
        return self._client._rpc("remove_quick_convert", body)


def _optional(body: dict[str, Any], key: str, value: Any) -> None:
    if value is not None: body[key] = value

def _optional_vector(body: dict[str, Any], key: str, value: Sequence[float] | None) -> None:
    if value is not None: body[key] = _vector(value)

def _vector(value: Sequence[float]) -> list[float]:
    return [float(item) for item in value]

def _rotation(body: dict[str, Any], quat: Sequence[float] | None, euler: Sequence[float] | None) -> None:
    if quat is not None and euler is not None: raise ValueError("rotation_quat and rotation_euler are mutually exclusive")
    _optional_vector(body, "rotation_quat", quat); _optional_vector(body, "rotation_euler", euler)
