"""Passive typed client for the manager-free viewer command service."""
from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from .connection import Connection, PendingResult
from .connection_endpoint import CommandEndpoint
from .data_client import DataClient, PayloadDescriptor
from .errors import URLabTimeoutError
from .render_client import RenderOwnerClaim, RenderOwnerHandle
from .scene_patch import validate_scene_patch
from .interaction import InteractionAppliedFrame, InteractionGrant, InteractionWrench

ViewerReply = Mapping[str, Any] | PendingResult


class ViewerClient:
    """Viewer owner, source, stream, camera and scene patch operations."""

    __slots__ = ("_connection", "_data", "_boot_id", "_session_id")

    def __init__(self, connection: Connection, data_client: DataClient | None = None) -> None:
        if connection.closed:
            raise RuntimeError("connection is closed")
        metadata = connection.metadata
        if "viewer" not in metadata.services:
            raise RuntimeError("Connection does not advertise the viewer service")
        self._connection = connection
        self._data = data_client or DataClient(connection)
        if self._data.connection is not connection:
            raise ValueError("data_client belongs to a different Connection")
        self._boot_id, self._session_id = metadata.boot_id, metadata.session_id

    @property
    def connection(self) -> Connection: return self._connection

    @property
    def data(self) -> DataClient: return self._data

    def owner_status(self) -> ViewerReply:
        return self._rpc("viewer_owner_status", {})

    def attach_owner(self, ttl_s: float = 30.0) -> RenderOwnerClaim | PendingResult:
        reply = self._rpc("viewer_owner_attach", {"ttl_s": _positive(ttl_s, "ttl_s")})
        return reply if isinstance(reply, PendingResult) else self._claim(reply)

    def collect_attach(self, pending: PendingResult) -> RenderOwnerClaim | PendingResult:
        if not isinstance(pending, PendingResult) or pending.ticket.op != "viewer_owner_attach":
            raise ValueError("pending must be viewer_owner_attach")
        self._validate()
        reply = self._connection.execute(pending.ticket)
        return reply if isinstance(reply, PendingResult) else self._claim(reply)

    def renew_owner(self, owner: RenderOwnerHandle, ttl_s: float = 30.0) -> ViewerReply:
        body = self._owner_body(owner); body["ttl_s"] = _positive(ttl_s, "ttl_s")
        return self._rpc("viewer_owner_renew", body)

    def release_owner(self, owner: RenderOwnerHandle) -> ViewerReply:
        return self._rpc("viewer_owner_release", self._owner_body(owner))

    def install_mjb(self, owner: RenderOwnerHandle, expected_revision: str, data: bytes, *, label: str = "", visible_group_mask: int = 7, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        return self._install_bytes(owner, expected_revision, "mjb", data, label, (), visible_group_mask, wait_timeout_s)

    def install_mjz(self, owner: RenderOwnerHandle, expected_revision: str, data: bytes, *, label: str = "", visible_group_mask: int = 7, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        return self._install_bytes(owner, expected_revision, "mjz", data, label, (), visible_group_mask, wait_timeout_s)

    def install_xml(self, owner: RenderOwnerHandle, expected_revision: str, xml: bytes | str, *, assets: Mapping[str, bytes] | None = None, label: str = "", visible_group_mask: int = 7, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        primary = xml.encode() if isinstance(xml, str) else _bytes(xml, "xml")
        values = tuple((name, _bytes(value, f"assets[{name!r}]")) for name, value in (assets or {}).items())
        if any(not isinstance(name, str) or not name for name, _ in values):
            raise ValueError("asset names must be non-empty strings")
        return self._install_bytes(owner, expected_revision, "xml", primary, label, values, visible_group_mask, wait_timeout_s)

    def install_neutral(self, owner: RenderOwnerHandle, expected_revision: str, source: Mapping[str, Any], *, visible_group_mask: int = 7) -> ViewerReply:
        value = dict(source)
        if value.get("format") != "neutral":
            raise ValueError("neutral source must have format='neutral'")
        return self.install_source(owner, expected_revision, value, visible_group_mask=visible_group_mask)

    def install_source(self, owner: RenderOwnerHandle, expected_revision: str, source: Mapping[str, Any], *, visible_group_mask: int = 7) -> ViewerReply:
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision", True), source=dict(source), options={"visible_group_mask": _nonnegative(visible_group_mask, "visible_group_mask")})
        return self._rpc("viewer_source_install", body)

    def patch_scene(self, owner: RenderOwnerHandle, expected_revision: str,
                    patch: Mapping[str, Any]) -> ViewerReply:
        """Atomically patch the locally installed viewer scene as its owner.

        The upstream producer revision remains independent from the local scene
        revision returned by this operation.
        """
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision"),
                    patch=validate_scene_patch(patch))
        return self._rpc("viewer_scene_patch", body)

    def bind_stream(self, owner: RenderOwnerHandle, expected_revision: str,
                    stream: Mapping[str, Any], *, command_uri: str,
                    data: str = "auto") -> ViewerReply:
        value = dict(stream)
        expected = {"kind", "schema_version", "producer_boot_id", "stream_id", "stream_generation", "source_revision", "payload_format"}
        if set(value) != expected or value.get("kind") != "cartesian_pose" or value.get("schema_version") != 2 or value.get("payload_format") != "dense_rh_m_wxyz_f64le_dynamic_mesh_v1":
            raise ValueError("stream must be the exact cartesian pose descriptor")
        for name in ("producer_boot_id", "stream_id", "source_revision"):
            _string(value[name], f"stream.{name}")
        _positive_int(value["stream_generation"], "stream.stream_generation")
        endpoint = CommandEndpoint.parse(command_uri)
        if endpoint.scheme != "tcp":
            raise ValueError("producer command_uri must be an explicit tcp URI")
        if data not in {"network", "auto", "shm"}:
            raise ValueError("producer data must be network, auto, or shm")
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision"),
                    stream=value,
                    producer_connection={"command_uri": command_uri, "data": data})
        return self._rpc("viewer_stream_bind", body)

    def configure_camera_stream(self, owner: RenderOwnerHandle,
                                expected_revision: str, camera_name: str, *,
                                enabled: bool, rate_hz: float | None = None) -> ViewerReply:
        """Explicitly configure one baseline installed viewer camera output."""
        if type(enabled) is not bool:
            raise ValueError("enabled must be bool")
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision"),
                    camera_name=_string(camera_name, "camera_name"), enabled=enabled)
        if rate_hz is not None:
            body["rate_hz"] = _positive(rate_hz, "rate_hz")
        return self._rpc("viewer_camera_stream_configure", body)

    def submit_interaction(self, owner: RenderOwnerHandle, expected_revision: str,
                           grant: InteractionGrant, wrench: InteractionWrench
                           ) -> InteractionAppliedFrame | PendingResult:
        if not isinstance(grant, InteractionGrant) or not isinstance(wrench, InteractionWrench):
            raise TypeError("grant and wrench must be typed interaction values")
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision"),
                    grant=grant.to_wire(), wrench=wrench.to_wire())
        reply = self._rpc("viewer_interaction_submit", body)
        return reply if isinstance(reply, PendingResult) else InteractionAppliedFrame.from_wire(reply)

    def collect_interaction(self, pending: PendingResult) -> InteractionAppliedFrame | PendingResult:
        if not isinstance(pending, PendingResult) or pending.ticket.op != "viewer_interaction_submit":
            raise ValueError("pending must be viewer_interaction_submit")
        self._validate(); reply = self._connection.execute(pending.ticket)
        return reply if isinstance(reply, PendingResult) else InteractionAppliedFrame.from_wire(reply)

    def _install_bytes(self, owner: RenderOwnerHandle, revision: str, kind: str, primary: bytes, label: str, assets: Sequence[tuple[str, bytes]], mask: int, timeout: float) -> Mapping[str, Any]:
        deadline = time.monotonic() + _positive(timeout, "wait_timeout_s")
        uploaded: list[PayloadDescriptor] = []
        main = self._upload(_bytes(primary, "data"), deadline); uploaded.append(main)
        source: dict[str, Any] = {"format": kind, "primary": self._blob(main), "label": label}
        if kind == "xml":
            source["assets"] = []
            for name, value in assets:
                item = self._upload(value, deadline); uploaded.append(item)
                source["assets"].append({"name": name, "payload": self._blob(item)})
        result = self._wait(self.install_source(owner, revision, source, visible_group_mask=mask), deadline)
        for item in uploaded: self._wait_data(self._data.release(item), deadline)
        return result

    def _upload(self, data: bytes, deadline: float) -> PayloadDescriptor:
        upload = self._wait_data(self._data.begin_bytes(data), deadline)
        chunk = min(self._data.limits.max_chunk_bytes, getattr(upload, "max_chunk_bytes", self._data.limits.max_chunk_bytes))
        for offset in range(0, len(data), chunk): self._wait_data(self._data.write(upload, offset, data[offset:offset + chunk]), deadline)
        return self._wait_data(self._data.commit(upload), deadline)

    def _wait(self, value: Any, deadline: float) -> Any:
        while isinstance(value, PendingResult):
            if time.monotonic() >= deadline: raise URLabTimeoutError("viewer command remained pending", waited_s=0, op=value.ticket.op)
            value = self._connection.execute(value.ticket)
        return value

    def _wait_data(self, value: Any, deadline: float) -> Any:
        while isinstance(value, PendingResult):
            if time.monotonic() >= deadline: raise URLabTimeoutError("payload operation remained pending", waited_s=0, op=value.ticket.op)
            value = self._data.collect(value)
        return value

    def _owner_body(self, owner: RenderOwnerHandle) -> dict[str, Any]:
        if not isinstance(owner, RenderOwnerHandle) or owner._connection is not self._connection:
            raise ValueError("owner belongs to a different Connection")
        self._validate()
        if (owner._boot_id, owner._session_id) != (self._boot_id, self._session_id):
            raise ValueError("owner identity does not match this session")
        return {"generation": owner.generation, "owner_token": owner._token}

    def _claim(self, reply: Mapping[str, Any]) -> RenderOwnerClaim:
        raw, status = reply.get("owner"), reply.get("status")
        if not isinstance(raw, Mapping) or not isinstance(status, Mapping): raise ValueError("attach returned invalid owner/status")
        owner = RenderOwnerHandle(_positive_int(raw.get("generation"), "owner.generation"), _string(raw.get("token"), "owner.token"), self._connection, self._boot_id, self._session_id)
        return RenderOwnerClaim(owner, dict(status))

    def _rpc(self, op: str, body: Mapping[str, Any]) -> ViewerReply:
        self._validate(); return self._connection.rpc(op, body)

    def _validate(self) -> None:
        if self._connection.closed: raise RuntimeError("connection is closed")
        metadata = self._connection.metadata
        if (metadata.boot_id, metadata.session_id) != (self._boot_id, self._session_id): raise RuntimeError("Connection identity changed; create a new ViewerClient")
        if "viewer" not in metadata.services: raise RuntimeError("Connection no longer advertises viewer")

    @staticmethod
    def _blob(payload: PayloadDescriptor) -> dict[str, str]: return {"blob_id": payload.blob_id, "sha256": payload.sha256}


def _positive(value: Any, name: str) -> float:
    number = float(value)
    if number <= 0: raise ValueError(f"{name} must be positive")
    return number

def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0: raise ValueError(f"{name} must be a positive integer")
    return value

def _nonnegative(value: Any, name: str) -> int:
    if type(value) is not int or value < 0: raise ValueError(f"{name} must be a nonnegative integer")
    return value

def _string(value: Any, name: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value): raise ValueError(f"{name} must be a string")
    return value

def _bytes(value: Any, name: str) -> bytes:
    if type(value) is not bytes or not value: raise ValueError(f"{name} must be non-empty bytes")
    return value
