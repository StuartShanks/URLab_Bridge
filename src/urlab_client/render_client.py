"""Passive typed client for an already-connected render service."""
from __future__ import annotations

import math, struct, time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .connection import Connection, PendingResult
from .data_client import DataClient, NetworkPayloadDescriptor, PayloadDescriptor, ShmPayloadDescriptor
from .errors import URLabTimeoutError
from .scene_patch import validate_frame_visualization, validate_scene_patch

RenderReply = Mapping[str, Any] | PendingResult
USER_CAMERA = "user"
UserPose = tuple[Sequence[float], Sequence[float], Sequence[float]]

def _direction_quaternion(direction: Any, mujoco: Any, np: Any) -> Any:
    """Return wxyz for a rigid frame whose local +X follows a RH direction."""
    forward = np.asarray(direction, np.float64)
    norm = float(np.linalg.norm(forward))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("light direction must be finite and nonzero")
    forward = forward / norm
    reference = np.array([0.0, 0.0, 1.0] if abs(float(forward[2])) < 0.9
                         else [0.0, 1.0, 0.0], np.float64)
    lateral = np.cross(reference, forward)
    lateral /= np.linalg.norm(lateral)
    matrix = np.column_stack((forward, lateral, np.cross(forward, lateral)))
    quaternion = np.empty(4, np.float64)
    mujoco.mju_mat2Quat(quaternion, matrix.reshape(-1))
    return quaternion

def poses_from_mjdata(model: Any, data: Any, *, sync_geoms: bool = False, refresh_kinematics: bool = True) -> dict[str, Any]:
    """Legacy MuJoCo extraction helper retained for the pending pool migration."""
    import numpy as np
    import mujoco
    if refresh_kinematics:
        mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data); mujoco.mj_camlight(model, data)
    matrices = np.asarray(data.cam_xmat, np.float64).reshape(int(model.ncam), 9)
    camera_quaternions = np.empty(int(model.ncam) * 4, np.float64)
    temporary = np.zeros(4)
    for index, matrix in enumerate(matrices):
        mujoco.mju_mat2Quat(temporary, matrix); camera_quaternions[index * 4:index * 4 + 4] = temporary
    light_quaternions = np.empty(int(model.nlight) * 4, np.float64)
    for index, direction in enumerate(np.asarray(data.light_xdir, np.float64)):
        light_quaternions[index * 4:index * 4 + 4] = _direction_quaternion(
            direction, mujoco, np)
    result = {"bxpos": np.asarray(data.xpos, np.float64).reshape(-1), "bxquat": np.asarray(data.xquat, np.float64).reshape(-1), "cxpos": np.asarray(data.cam_xpos, np.float64).reshape(-1), "cxquat": camera_quaternions, "lxpos": np.asarray(data.light_xpos, np.float64).reshape(-1), "lxquat": light_quaternions}
    if sync_geoms:
        result.update(geom_pos=np.asarray(model.geom_pos, np.float64).reshape(-1), geom_quat=np.asarray(model.geom_quat, np.float64).reshape(-1))
    return result

@dataclass(slots=True)
class CameraFrame:
    """Legacy image value retained while ``Renderer`` migrates to payload descriptors."""
    name: str
    width: int
    height: int
    dtype: str
    frame_id: int
    sim_time: float
    data: bytes
    channels: int = 0

    def to_array(self):
        import numpy as np
        dtypes = {"bgra8": np.uint8, "rgba8": np.uint8, "float32": np.dtype("<f4"), "int32": np.dtype("<i4")}
        channels = self.channels or {"bgra8": 4, "rgba8": 4, "float32": 1, "int32": 2}.get(self.dtype, 4)
        values = np.frombuffer(self.data, dtypes.get(self.dtype, np.uint8))
        expected = self.width * self.height * channels
        if values.size != expected: raise ValueError(f"camera {self.name!r} payload has {values.size} values; expected {expected}")
        return values.reshape(self.height, self.width) if channels == 1 else values.reshape(self.height, self.width, channels)

    def to_rgb(self):
        import numpy as np
        pixels = self.to_array()
        return np.ascontiguousarray(pixels[:, :, :3] if self.dtype == "rgba8" else pixels[:, :, 2::-1])

    def to_bgr(self):
        import numpy as np
        pixels = self.to_array()
        return np.ascontiguousarray(pixels[:, :, 2::-1] if self.dtype == "rgba8" else pixels[:, :, :3])

@dataclass(frozen=True, slots=True)
class RenderOwnerHandle:
    generation: int
    _token: str = field(repr=False)
    _connection: object = field(repr=False, compare=False)
    _boot_id: str = field(repr=False)
    _session_id: str = field(repr=False)

@dataclass(frozen=True, slots=True)
class RenderOwnerClaim:
    owner: RenderOwnerHandle
    status: Mapping[str, Any]

@dataclass(frozen=True, slots=True)
class RenderCaptureHandle:
    job_id: str
    frame: Mapping[str, Any]
    geometry_configuration_id: str
    _owner: RenderOwnerHandle = field(repr=False, compare=False)

class RenderClient:
    """Render operations over one caller-owned ``Connection``.

    Construction is inert. Authority, source installation, and jobs are explicit.
    Byte conveniences wait only for payload ingestion and command acknowledgement;
    they never wait for rendering.
    """
    __slots__ = ("_connection", "_data", "_boot_id", "_session_id")

    def __init__(self, connection: Connection, data_client: DataClient | None = None) -> None:
        if connection.closed: raise RuntimeError("connection is closed")
        metadata = connection.metadata
        if "render" not in metadata.services: raise RuntimeError("Connection does not advertise the render service")
        self._connection = connection
        self._data = data_client or DataClient(connection)
        if self._data.connection is not connection: raise ValueError("data_client belongs to a different Connection")
        self._boot_id, self._session_id = metadata.boot_id, metadata.session_id

    @property
    def connection(self) -> Connection: return self._connection
    @property
    def data(self) -> DataClient: return self._data

    def owner_status(self) -> RenderReply: return self._rpc("render_owner_status", {})

    def attach_owner(self, ttl_s: float = 30.0) -> RenderOwnerClaim | PendingResult:
        reply = self._rpc("render_owner_attach", {"ttl_s": _positive(ttl_s, "ttl_s")})
        return reply if isinstance(reply, PendingResult) else self._claim(reply)

    def collect_attach(self, pending: PendingResult) -> RenderOwnerClaim | PendingResult:
        if not isinstance(pending, PendingResult) or pending.ticket.op != "render_owner_attach": raise ValueError("pending must be render_owner_attach")
        self._validate()
        reply = self._connection.execute(pending.ticket)
        return reply if isinstance(reply, PendingResult) else self._claim(reply)

    def renew_owner(self, owner: RenderOwnerHandle, ttl_s: float = 30.0) -> RenderReply:
        body = self._owner_body(owner); body["ttl_s"] = _positive(ttl_s, "ttl_s")
        return self._rpc("render_owner_renew", body)

    def release_owner(self, owner: RenderOwnerHandle) -> RenderReply:
        return self._rpc("render_owner_release", self._owner_body(owner))

    def install_mjb(self, owner: RenderOwnerHandle, expected_revision: str, data: bytes, *, label: str = "", visible_group_mask: int = 7, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        return self._install_bytes(owner, expected_revision, "mjb", data, label, (), visible_group_mask, wait_timeout_s)

    def install_mjz(self, owner: RenderOwnerHandle, expected_revision: str, data: bytes, *, label: str = "", visible_group_mask: int = 7, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        return self._install_bytes(owner, expected_revision, "mjz", data, label, (), visible_group_mask, wait_timeout_s)

    def install_xml(self, owner: RenderOwnerHandle, expected_revision: str, xml: bytes | str, *, assets: Mapping[str, bytes] | None = None, label: str = "", visible_group_mask: int = 7, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        primary = xml.encode() if isinstance(xml, str) else _bytes(xml, "xml")
        values = tuple((name, _bytes(value, f"assets[{name!r}]")) for name, value in (assets or {}).items())
        if any(not isinstance(name, str) or not name for name, _ in values): raise ValueError("asset names must be non-empty strings")
        return self._install_bytes(owner, expected_revision, "xml", primary, label, values, visible_group_mask, wait_timeout_s)

    def _install_bytes(self, owner: RenderOwnerHandle, revision: str, kind: str, primary: bytes, label: str, assets: Sequence[tuple[str, bytes]], mask: int, timeout: float) -> Mapping[str, Any]:
        deadline = time.monotonic() + _positive(timeout, "wait_timeout_s")
        uploaded: list[PayloadDescriptor] = []
        primary_descriptor = self._upload(_bytes(primary, "data"), deadline); uploaded.append(primary_descriptor)
        wire: dict[str, Any] = {"format": kind, "primary": self._blob(primary_descriptor), "label": label}
        if kind == "xml":
            wire["assets"] = []
            for name, value in assets:
                descriptor = self._upload(value, deadline); uploaded.append(descriptor)
                wire["assets"].append({"name": name, "payload": self._blob(descriptor)})
        result = self._wait(self.install_source(owner, revision, wire, visible_group_mask=mask), deadline)
        for descriptor in uploaded: self._wait(self._data.release(descriptor), deadline)
        return result

    def install_neutral(self, owner: RenderOwnerHandle, expected_revision: str, source: Mapping[str, Any], *, visible_group_mask: int = 7) -> RenderReply:
        value = dict(source)
        if value.get("format") != "neutral": raise ValueError("neutral source must have format='neutral'")
        return self.install_source(owner, expected_revision, value, visible_group_mask=visible_group_mask)

    def install_source(self, owner: RenderOwnerHandle, expected_revision: str, source: Mapping[str, Any], *, visible_group_mask: int = 7) -> RenderReply:
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision", allow_empty=True), source=dict(source), options={"visible_group_mask": _nonnegative(visible_group_mask, "visible_group_mask")})
        return self._rpc("render_source_install", body)

    def describe_scene(self, owner: RenderOwnerHandle, expected_revision: str) -> RenderReply:
        body = self._owner_body(owner); body["expected_revision"] = _string(expected_revision, "expected_revision")
        return self._rpc("render_scene_describe", body)

    def patch_scene(self, owner: RenderOwnerHandle, expected_revision: str,
                    patch: Mapping[str, Any]) -> RenderReply:
        """Atomically change supported properties of the owner's installed scene.

        The successful reply carries a new scene revision. Calls and captures pinned
        to the previous revision cannot observe the updated configuration.
        """
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision"),
                    patch=validate_scene_patch(patch))
        return self._rpc("render_scene_patch", body)

    def submit_qpos(self, owner: RenderOwnerHandle, expected_revision: str, qpos: Iterable[float], *, cameras: Sequence[Mapping[str, Any]], geom_overrides: Sequence[Mapping[str, Any]] = (), frame_id: int, clock_epoch: int = 0, source_time: float | None = None, timeout_s: float = 30.0, wait_timeout_s: float = 30.0) -> RenderCaptureHandle:
        values = _finite_values(qpos, "qpos"); deadline = time.monotonic() + _positive(wait_timeout_s, "wait_timeout_s")
        pose: dict[str, Any] = {"kind": "qpos"}; descriptor = None
        if values:
            descriptor = self._upload(struct.pack(f"<{len(values)}d", *values), deadline); pose["payload"] = self._blob(descriptor)
        result = self._wait(self._submit(owner, expected_revision, cameras, geom_overrides, frame_id, clock_epoch, source_time, timeout_s, pose), deadline)
        if descriptor is not None: self._wait(self._data.release(descriptor), deadline)
        return result if isinstance(result, RenderCaptureHandle) else self._capture_handle(result, owner)

    def submit_cartesian(self, owner: RenderOwnerHandle, expected_revision: str, poses: Iterable[Iterable[float]], *, cameras: Sequence[Mapping[str, Any]], geom_overrides: Sequence[Mapping[str, Any]] = (), visualization: Mapping[str, Any] | None = None, frame_id: int, clock_epoch: int = 0, source_time: float | None = None, timeout_s: float = 30.0, wait_timeout_s: float = 30.0) -> RenderCaptureHandle:
        flat: list[float] = []
        for index, pose in enumerate(poses):
            row = _finite_values(pose, f"poses[{index}]")
            if len(row) != 7: raise ValueError("each Cartesian pose must contain xyz and wxyz")
            flat.extend(row)
        if not flat: raise ValueError("poses must be non-empty")
        deadline = time.monotonic() + _positive(wait_timeout_s, "wait_timeout_s")
        descriptor = self._upload(struct.pack(f"<{len(flat)}d", *flat), deadline)
        pose_value: dict[str, Any] = {"kind": "cartesian", "payload": self._blob(descriptor)}
        if visualization is not None:
            pose_value["visualization"] = validate_frame_visualization(visualization)
        result = self._wait(self._submit(owner, expected_revision, cameras, geom_overrides, frame_id, clock_epoch, source_time, timeout_s, pose_value), deadline)
        self._wait(self._data.release(descriptor), deadline)
        return result if isinstance(result, RenderCaptureHandle) else self._capture_handle(result, owner)

    def query_capture_history(self, owner: RenderOwnerHandle, expected_revision: str, *,
                              geometry_configuration_id: str,
                              cameras: Sequence[Mapping[str, Any]], target_time: float,
                              clock_epoch: int = 0) -> RenderCaptureHandle | PendingResult:
        selections: list[dict[str, str]] = []
        for index, camera in enumerate(cameras):
            if not isinstance(camera, Mapping):
                raise TypeError(f"cameras[{index}] must be a mapping")
            selections.append({"name": _string(camera.get("name"), f"cameras[{index}].name"),
                               "configuration_id": _string(camera.get("configuration_id"),
                                                           f"cameras[{index}].configuration_id")})
        if not selections: raise ValueError("cameras must be non-empty")
        target = float(target_time)
        if not math.isfinite(target): raise ValueError("target_time must be finite")
        body = self._owner_body(owner)
        body.update(expected_revision=_string(expected_revision, "expected_revision"),
                    geometry_configuration_id=_string(
                        geometry_configuration_id, "geometry_configuration_id"),
                    cameras=selections,
                    selector={"domain": "source", "target_time": target,
                              "clock_epoch": _nonnegative(clock_epoch, "clock_epoch")})
        reply = self._rpc("render_capture_history_query", body)
        if isinstance(reply, PendingResult): return reply
        requested = reply.get("requested")
        if not isinstance(requested, Mapping): raise ValueError("history query returned no selector")
        return RenderCaptureHandle(_string(reply.get("job_id"), "job_id"),
                                   MappingProxyType(dict(requested)),
                                   _string(reply.get("geometry_configuration_id"),
                                           "geometry_configuration_id"), owner)

    def collect_capture_handle(self, pending: PendingResult,
                               owner: RenderOwnerHandle) -> RenderCaptureHandle | PendingResult:
        if (not isinstance(pending,PendingResult) or pending.ticket.op not in
                {"render_capture_submit","render_capture_history_query"}):
            raise ValueError("pending must be a render capture submission or history query")
        self._owner_body(owner); reply=self._connection.execute(pending.ticket)
        if isinstance(reply,PendingResult): return reply
        if pending.ticket.op == "render_capture_history_query":
            requested=reply.get("requested")
            if not isinstance(requested,Mapping): raise ValueError("history query returned no selector")
            return RenderCaptureHandle(_string(reply.get("job_id"),"job_id"),
                MappingProxyType(dict(requested)),
                _string(reply.get("geometry_configuration_id"),"geometry_configuration_id"),owner)
        return self._capture_handle(reply,owner)

    def poll_capture(self, handle: RenderCaptureHandle) -> RenderReply: return self._rpc("render_capture_poll", self._job_body(handle))
    def cancel_capture(self, handle: RenderCaptureHandle) -> RenderReply: return self._rpc("render_capture_cancel", self._job_body(handle))
    def release_capture(self, handle: RenderCaptureHandle) -> RenderReply: return self._rpc("render_capture_release", self._job_body(handle))

    def wait_capture(self, handle: RenderCaptureHandle, *, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        deadline = time.monotonic() + _positive(wait_timeout_s, "wait_timeout_s")
        while True:
            result = self._wait(self.poll_capture(handle), deadline)
            if result.get("state") in {"succeeded", "failed", "cancelled"}: return result
            if time.monotonic() >= deadline: raise URLabTimeoutError("render capture remained pending", waited_s=wait_timeout_s, op="render_capture_poll")
            time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))

    def read_capture_payload(self, result: Mapping[str, Any], *, wait_timeout_s: float = 30.0) -> bytes:
        deadline = time.monotonic() + _positive(wait_timeout_s, "wait_timeout_s")
        descriptor = self._capture_descriptor(result)
        chunks: list[bytes] = []
        limit = self._data.limits.max_chunk_bytes
        for offset in range(0, descriptor.byte_length, limit):
            value = self._wait_data(self._data.read(descriptor, offset, min(limit, descriptor.byte_length - offset)), deadline)
            chunks.append(value)
        return b"".join(chunks)

    def release_capture_payload(self, result: Mapping[str, Any], *, wait_timeout_s: float = 30.0) -> Mapping[str, Any]:
        value = self._wait_data(self._data.release(self._capture_descriptor(result)), time.monotonic() + _positive(wait_timeout_s, "wait_timeout_s"))
        if not isinstance(value, Mapping): raise ValueError("payload release returned an invalid result")
        return value

    def _submit(self, owner: RenderOwnerHandle, revision: str, cameras: Sequence[Mapping[str, Any]], geom_overrides: Sequence[Mapping[str, Any]], frame_id: int, epoch: int, source_time: float | None, timeout: float, pose: Mapping[str, Any]) -> RenderCaptureHandle | PendingResult:
        body = self._owner_body(owner); body.update(self._capture_request(revision, cameras, geom_overrides, frame_id, epoch, source_time, timeout, pose))
        reply = self._rpc("render_capture_submit", body)
        if isinstance(reply, PendingResult): return reply
        return self._capture_handle(reply, owner)

    @staticmethod
    def _capture_handle(reply: Mapping[str, Any], owner: RenderOwnerHandle) -> RenderCaptureHandle:
        frame = reply.get("frame")
        if not isinstance(frame, Mapping): raise ValueError("capture submit returned no frame")
        return RenderCaptureHandle(_string(reply.get("job_id"), "job_id"),
                                   MappingProxyType(dict(frame)),
                                   _string(reply.get("geometry_configuration_id"),
                                           "geometry_configuration_id"), owner)

    @staticmethod
    def _capture_request(revision: str, cameras: Sequence[Mapping[str, Any]], geom_overrides: Sequence[Mapping[str, Any]], frame_id: int, epoch: int, source_time: float | None, timeout: float, pose: Mapping[str, Any]) -> dict[str, Any]:
        selections: list[dict[str, Any]] = []
        for index, camera in enumerate(cameras):
            if not isinstance(camera, Mapping): raise TypeError(f"cameras[{index}] must be a mapping")
            selection = dict(camera)
            _string(selection.get("name"), f"cameras[{index}].name")
            override = selection.get("override")
            if override is not None and not isinstance(override, Mapping): raise TypeError(f"cameras[{index}].override must be a mapping")
            if override is not None: selection["override"] = dict(override)
            selections.append(selection)
        if not selections: raise ValueError("cameras must be non-empty")
        frame: dict[str, Any] = {"frame_id": _nonnegative(frame_id, "frame_id"), "clock_epoch": _nonnegative(epoch, "clock_epoch"), "has_source_time": source_time is not None}
        if source_time is not None: frame["source_time"] = _finite(source_time, "source_time")
        result = {"expected_revision": _string(revision, "expected_revision"), "cameras": selections, "timeout_s": _positive(timeout, "timeout_s"), "frame": frame, "pose": dict(pose)}
        overrides = _geom_pose_overrides(geom_overrides)
        if overrides: result["geom_overrides"] = overrides
        return result

    def _upload(self, data: bytes, deadline: float) -> PayloadDescriptor:
        upload = self._wait_data(self._data.begin_bytes(data), deadline)
        chunk = min(self._data.limits.max_chunk_bytes, getattr(upload, "max_chunk_bytes", self._data.limits.max_chunk_bytes))
        for offset in range(0, len(data), chunk): self._wait_data(self._data.write(upload, offset, data[offset:offset + chunk]), deadline)
        return self._wait_data(self._data.commit(upload), deadline)

    def _wait_data(self, result: Any, deadline: float) -> Any:
        while isinstance(result, PendingResult):
            if time.monotonic() >= deadline: raise _timeout(result, "payload operation")
            time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
            result = self._data.collect(result)
        return result

    def _wait(self, result: Any, deadline: float) -> Any:
        while isinstance(result, PendingResult):
            if time.monotonic() >= deadline: raise _timeout(result, result.ticket.op)
            time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
            result = self._connection.execute(result.ticket)
        return result

    @staticmethod
    def _blob(payload: PayloadDescriptor) -> dict[str, str]: return {"blob_id": payload.blob_id, "sha256": payload.sha256}

    def _job_body(self, handle: RenderCaptureHandle) -> dict[str, Any]:
        if not isinstance(handle, RenderCaptureHandle): raise TypeError("handle must be RenderCaptureHandle")
        body = self._owner_body(handle._owner); body["job_id"] = handle.job_id; return body

    def _capture_descriptor(self, result: Mapping[str, Any]) -> PayloadDescriptor:
        material = result.get("materialization")
        if not isinstance(material, Mapping) or material.get("state") != "succeeded": raise ValueError("capture materialization has no succeeded payload")
        value = material.get("payload")
        if not isinstance(value, Mapping): raise ValueError("capture materialization payload is invalid")
        boot, session = _string(value.get("boot_id"), "payload.boot_id"), _string(value.get("session_id"), "payload.session_id")
        if (boot, session) != (self._boot_id, self._session_id): raise ValueError("capture payload belongs to a different session")
        common = dict(blob_id=_string(value.get("blob_id"), "payload.blob_id"), boot_id=boot, session_id=session,
            byte_length=_positive_int(value.get("byte_length"), "payload.byte_length"), sha256=_string(value.get("sha256"), "payload.sha256"),
            expires_in_s=_positive(value.get("expires_in_s"), "payload.expires_in_s"), _connection=self._connection)
        common["_expires_at_monotonic"] = time.monotonic() + common["expires_in_s"]
        if value.get("transfer") == "network": return NetworkPayloadDescriptor(**common)
        if value.get("transfer") != "shm": raise ValueError("capture payload transfer is invalid")
        return ShmPayloadDescriptor(**common, region_id=_string(value.get("region_id"), "payload.region_id"),
            region_generation=_positive_int(value.get("region_generation"), "payload.region_generation"),
            object_name=_string(value.get("object_name"), "payload.object_name"))

    def _owner_body(self, owner: RenderOwnerHandle) -> dict[str, Any]:
        if not isinstance(owner, RenderOwnerHandle) or owner._connection is not self._connection: raise ValueError("owner belongs to a different Connection")
        self._validate()
        if (owner._boot_id, owner._session_id) != (self._boot_id, self._session_id): raise ValueError("owner identity does not match this session")
        return {"generation": owner.generation, "owner_token": owner._token}

    def _claim(self, reply: Mapping[str, Any]) -> RenderOwnerClaim:
        raw, status = reply.get("owner"), reply.get("status")
        if not isinstance(raw, Mapping) or not isinstance(status, Mapping): raise ValueError("attach returned invalid owner/status")
        owner = RenderOwnerHandle(_positive_int(raw.get("generation"), "owner.generation"), _string(raw.get("token"), "owner.token"), self._connection, self._boot_id, self._session_id)
        return RenderOwnerClaim(owner, MappingProxyType(dict(status)))

    def _rpc(self, op: str, body: Mapping[str, Any]) -> RenderReply: self._validate(); return self._connection.rpc(op, body)
    def _validate(self) -> None:
        if self._connection.closed: raise RuntimeError("connection is closed")
        metadata = self._connection.metadata
        if (metadata.boot_id, metadata.session_id) != (self._boot_id, self._session_id): raise RuntimeError("Connection identity changed; create a new RenderClient")
        if "render" not in metadata.services: raise RuntimeError("Connection no longer advertises render")

def _timeout(pending: PendingResult, op: str) -> URLabTimeoutError:
    error = URLabTimeoutError(f"{op} remained pending", waited_s=max(0.0, time.monotonic() - pending.ticket.started_at_monotonic), op=pending.ticket.op)
    error.ticket = pending.ticket
    return error
def _bytes(value: Any, name: str) -> bytes:
    if type(value) is not bytes or not value: raise ValueError(f"{name} must be non-empty bytes")
    return value
def _string(value: Any, name: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value): raise ValueError(f"{name} must be a string")
    return value
def _nonnegative(value: Any, name: str) -> int:
    if type(value) is not int or not 0 <= value <= (1 << 63) - 1: raise ValueError(f"{name} must be nonnegative")
    return value
def _positive_int(value: Any, name: str) -> int:
    result = _nonnegative(value, name)
    if result == 0: raise ValueError(f"{name} must be positive")
    return result
def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value): raise ValueError(f"{name} must be finite")
    return float(value)
def _positive(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result <= 0: raise ValueError(f"{name} must be positive")
    return result
def _finite_values(values: Iterable[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)): raise TypeError(f"{name} must be numeric")
    return [_finite(value, name) for value in values]

def _geom_pose_overrides(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(values, (str, bytes)):
        raise TypeError("geom_overrides must be a sequence of mappings")
    result: list[dict[str, Any]] = []
    for index, value in enumerate(values):
        if not isinstance(value, Mapping):
            raise TypeError(f"geom_overrides[{index}] must be a mapping")
        position = _finite_values(value.get("position_m", ()),
                                  f"geom_overrides[{index}].position_m")
        quaternion = _finite_values(value.get("quaternion_wxyz", ()),
                                    f"geom_overrides[{index}].quaternion_wxyz")
        if len(position) != 3: raise ValueError("geometry override position_m must have length 3")
        if len(quaternion) != 4: raise ValueError("geometry override quaternion_wxyz must have length 4")
        norm2 = sum(component * component for component in quaternion)
        if not math.isclose(norm2, 1.0, rel_tol=0.0, abs_tol=1e-4):
            raise ValueError("geometry override quaternion_wxyz must be unit length")
        result.append({"geom_index": _nonnegative(value.get("geom_index"),
                                                    f"geom_overrides[{index}].geom_index"),
                       "position_m": position, "quaternion_wxyz": quaternion})
    return result

__all__ = ["RenderClient", "RenderOwnerHandle", "RenderOwnerClaim", "RenderCaptureHandle", "RenderReply", "CameraFrame", "USER_CAMERA", "UserPose", "poses_from_mjdata"]
