"""Passive exact Cartesian pose-stream reader for a caller-owned session."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

from .connection import Connection, PendingResult
from .data_client import DataClient
from .locked_latest_frame import LockedLatestFrameReader
from .pose_stream_codec import decode_pose_frame, validate_stream_identity
from .camera_stream_codec import decode_camera_frame, validate_camera_stream_identity


class OutputReaderError(RuntimeError):
    pass


class StreamReopenRequired(OutputReaderError):
    pass


@dataclass(frozen=True, slots=True)
class PoseStreamFrame:
    producer_boot_id: str
    stream_id: str
    stream_generation: int
    source_revision: str
    sequence: int
    frame_id: int
    has_source_time: bool
    source_time: float | None
    clock_epoch: int
    payload: bytes
    visualization: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CameraStreamFrame:
    producer_boot_id: str
    stream_id: str
    stream_generation: int
    source_revision: str
    sequence: int
    camera_name: str
    scene_revision: str
    frame_id: int
    clock_epoch: int
    has_source_time: bool
    source_time: float | None
    acquisition_unix_time: float
    encoding: str
    width: int
    height: int
    stride_bytes: int
    camera_configuration_revision: int
    capture_serial: int
    pixels: bytes


class OutputReader:
    """Reads one explicitly described stream without owning its command session."""

    def __init__(self, connection: Connection, data_client: DataClient | None = None) -> None:
        if data_client is not None and data_client.connection is not connection:
            raise ValueError("data_client belongs to a different Connection")
        self._connection, self._data_client = connection, data_client
        self._identity: dict[str, Any] | None = None
        self._thread_id: int | None = None
        self._socket = self._context = self._shm_reader = self._live = None
        self._last_sequence = 0
        self._max_pixel_bytes: int | None = None
        self._kind = "pose"

    @property
    def identity(self) -> dict[str, Any]:
        if self._identity is None: raise RuntimeError("output reader is not open")
        return dict(self._identity)

    def open(self, *, timeout_ms: int | float | None = None) -> dict[str, Any]:
        return self._open_described("pose_stream_describe", {}, validate_stream_identity,
                                    "pose", timeout_ms)

    def open_camera(self, camera_name: str, *,
                    timeout_ms: int | float | None = None) -> dict[str, Any]:
        if not isinstance(camera_name, str) or not camera_name:
            raise ValueError("camera_name must be a non-empty string")
        return self._open_described("camera_stream_describe", {"camera_name": camera_name},
                                    validate_camera_stream_identity, "camera", timeout_ms)

    def _open_described(self, op: str, body: dict[str, Any], validator: Any,
                        kind_name: str, timeout_ms: int | float | None) -> dict[str, Any]:
        if self._identity is not None: raise RuntimeError("output reader is already open")
        self._thread_id = threading.get_ident()
        ticket = self._connection.prepare(op, body)
        described = self._connection.execute(ticket, timeout_ms=timeout_ms)
        deadline = time.monotonic() + (5.0 if timeout_ms is None else float(timeout_ms) / 1000.0)
        while isinstance(described, PendingResult):
            if time.monotonic() >= deadline:
                raise OutputReaderError(f"{op} remained pending")
            described = self._connection.execute(ticket, timeout_ms=timeout_ms)
        identity = validator(described["stream"])
        selected = self._connection.selected_data
        kind = "shm_latest" if selected == "shm" else "zmq" if selected == "network" else None
        if kind_name == "camera":
            delivery = described["selected_delivery"]
            if kind is None or delivery.get("kind") != kind:
                raise OutputReaderError("producer selected a delivery incompatible with the session")
        else:
            deliveries = [item for item in described["deliveries"] if item.get("kind") == kind]
            if kind is None or len(deliveries) != 1:
                raise OutputReaderError("producer did not advertise exactly one selected delivery")
            delivery = deliveries[0]
        if kind == "zmq": self._open_zmq(delivery)
        else: self._open_shm(delivery)
        self._identity, self._kind = identity, kind_name
        self._max_pixel_bytes = (
            identity["stride_bytes"] * identity["height"]
            if kind_name == "camera" else None
        )
        return dict(identity)

    def _open_zmq(self, delivery: dict[str, Any]) -> None:
        import zmq
        endpoint, topic = delivery.get("endpoint"), delivery.get("topic")
        if not isinstance(endpoint, str) or not endpoint.startswith("tcp://") or not isinstance(topic, bytes) or not topic:
            raise OutputReaderError("advertised ZMQ delivery is invalid")
        self._context = zmq.Context(); self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0); self._socket.setsockopt(zmq.RCVHWM, 1)
        self._socket.setsockopt(zmq.SUBSCRIBE, topic); self._socket.connect(endpoint)
        self._topic = topic

    def _open_shm(self, delivery: dict[str, Any]) -> None:
        if delivery.get("layout_version") != 1:
            raise OutputReaderError("advertised SHM layout is unsupported")
        capacity = delivery.get("max_payload_bytes")
        if type(capacity) is not int or capacity <= 0:
            raise OutputReaderError("advertised SHM capacity is invalid")
        descriptor = {"region_id":delivery.get("region_id"),
            "region_generation":delivery.get("region_generation"),
            "object_name":delivery.get("object_name"), "byte_length":48 + capacity}
        access = self._connection._selected_shm_access()
        self._live = access.open_live_object(descriptor)
        self._shm_reader = LockedLatestFrameReader(self._live, capacity)

    def read_latest(self, *, timeout_ms: int = 0) -> PoseStreamFrame | CameraStreamFrame | None:
        if self._identity is None: raise RuntimeError("output reader is not open")
        self._check_thread()
        if self._connection.closed:
            raise OutputReaderError("producer command session is disconnected")
        encoded = self._read_zmq(timeout_ms) if self._socket is not None else self._shm_reader.read_latest()
        if encoded is None: return None
        value = (decode_camera_frame(encoded, max_pixel_bytes=self._max_pixel_bytes)
                 if self._kind == "camera" else decode_pose_frame(encoded))
        for field in ("producer_boot_id", "stream_id", "stream_generation", "source_revision"):
            if value[field] != self._identity[field]:
                raise StreamReopenRequired("producer stream identity changed; explicitly reopen the reader")
        if value["sequence"] <= self._last_sequence: return None
        self._last_sequence = value["sequence"]
        if self._kind == "camera":
            for field in ("camera_name", "camera_configuration_revision", "encoding",
                          "width", "height", "stride_bytes"):
                if value[field] != self._identity[field]:
                    raise StreamReopenRequired("camera stream configuration changed; explicitly reopen the reader")
            return CameraStreamFrame(value["producer_boot_id"], value["stream_id"],
                value["stream_generation"], value["source_revision"], value["sequence"],
                value["camera_name"], value["scene_revision"], value["frame_id"],
                value["clock_epoch"], value["has_source_time"], value.get("source_time"),
                value["acquisition_unix_time"], value["encoding"], value["width"],
                value["height"], value["stride_bytes"], value["camera_configuration_revision"],
                value["capture_serial"], value["pixels"])
        return PoseStreamFrame(value["producer_boot_id"], value["stream_id"],
            value["stream_generation"], value["source_revision"], value["sequence"],
            value["frame_id"], value["has_source_time"],
            value.get("source_time"), value["clock_epoch"], value["payload"],
            value.get("visualization"))

    def _read_zmq(self, timeout_ms: int) -> bytes | None:
        import zmq
        if type(timeout_ms) is not int or timeout_ms < 0: raise ValueError("timeout_ms must be nonnegative int")
        if not self._socket.poll(timeout_ms, zmq.POLLIN): return None
        latest = None
        while True:
            parts = self._socket.recv_multipart()
            if len(parts) != 2 or parts[0] != self._topic:
                raise OutputReaderError("producer sent malformed ZMQ stream multipart")
            latest = bytes(parts[1])
            if not self._socket.poll(0, zmq.POLLIN): return latest

    def close(self) -> None:
        if self._thread_id is not None and threading.get_ident() != self._thread_id:
            raise RuntimeError("output reader must close on its opening thread")
        if self._shm_reader is not None: self._shm_reader.close()
        if self._live is not None: self._live.close()
        if self._socket is not None: self._socket.close(0)
        if self._context is not None: self._context.term()
        self._socket = self._context = self._shm_reader = self._live = None
        self._identity = None; self._thread_id = None; self._last_sequence = 0
        self._max_pixel_bytes = None; self._kind = "pose"

    def _check_thread(self) -> None:
        if self._thread_id is None or threading.get_ident() != self._thread_id:
            raise RuntimeError("output reader use must remain on its opening thread")
