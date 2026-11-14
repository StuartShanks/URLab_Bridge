"""Passive exact Cartesian pose-stream reader for a caller-owned session."""
from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from .connection import Connection, PendingResult
from .data_client import DataClient
from .locked_latest_frame import LATEST_FRAME_LAYOUT_VERSION, LockedLatestFrameReader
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


_LIVENESS_CHECK_INTERVAL_S = 0.25
_SHM_POLL_MIN_S = 0.0002
_SHM_POLL_MAX_S = 0.002


class OutputReader:
    """Reads one explicitly described stream without owning its command session.

    ``read_latest`` returns the newest frame this reader has not returned yet, or
    ``None``. A freshly opened reader yields the producer's current frame: at once
    over SHM, and within the producer's one-second idle repeat over ZMQ. Frames from
    an older generation of the opened stream are skipped; a newer generation or a
    different producer raises :class:`StreamReopenRequired`.
    """

    def __init__(self, connection: Connection, data_client: DataClient | None = None) -> None:
        if data_client is not None and data_client.connection is not connection:
            raise ValueError("data_client belongs to a different Connection")
        self._connection, self._data_client = connection, data_client
        self._identity: dict[str, Any] | None = None
        self._thread_id: int | None = None
        self._socket = self._context = self._shm_reader = self._live = None
        self._liveness_fd: int | None = None
        self._next_liveness_check = 0.0
        self._last_sequence = 0
        self._last_frame: PoseStreamFrame | CameraStreamFrame | None = None
        self._max_pixel_bytes: int | None = None
        self._kind = "pose"

    @property
    def identity(self) -> dict[str, Any]:
        if self._identity is None: raise RuntimeError("output reader is not open")
        return dict(self._identity)

    @property
    def last_frame(self) -> PoseStreamFrame | CameraStreamFrame | None:
        """The most recent frame returned by ``read_latest`` since ``open``."""
        return self._last_frame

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
        try:
            ticket = self._connection.prepare(op, body)
            described = self._connection.execute(ticket, timeout_ms=timeout_ms)
            deadline = time.monotonic() + (5.0 if timeout_ms is None else float(timeout_ms) / 1000.0)
            while isinstance(described, PendingResult):
                if time.monotonic() >= deadline:
                    raise OutputReaderError(f"{op} remained pending")
                described = self._connection.execute(ticket, timeout_ms=timeout_ms)
            try: identity = validator(described["stream"])
            except (KeyError, TypeError, ValueError) as exc:
                raise OutputReaderError(f"{op} returned an invalid stream identity: {exc}") from exc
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
        except BaseException:
            self.close()
            raise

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
        if delivery.get("layout_version") != LATEST_FRAME_LAYOUT_VERSION:
            raise OutputReaderError("advertised SHM layout is unsupported")
        capacity = delivery.get("max_payload_bytes")
        if type(capacity) is not int or capacity <= 0:
            raise OutputReaderError("advertised SHM capacity is invalid")
        descriptor = {"region_id":delivery.get("region_id"),
            "region_generation":delivery.get("region_generation"),
            "object_name":delivery.get("object_name"), "byte_length":48 + capacity}
        access = self._connection._selected_shm_access()
        try: self._live = access.open_live_object(descriptor)
        except ValueError as exc:
            raise OutputReaderError(
                f"advertised SHM stream of {capacity} bytes cannot be opened ({exc}); raise "
                "payload_max_blob_bytes or select network data") from exc
        self._shm_reader = LockedLatestFrameReader(self._live, capacity)
        self._liveness_fd = self._live.duplicate_fd()
        self._next_liveness_check = 0.0

    def read_latest(self, *, timeout_ms: int = 0) -> PoseStreamFrame | CameraStreamFrame | None:
        """Return the next unseen frame, waiting up to ``timeout_ms`` for one."""
        if self._identity is None: raise RuntimeError("output reader is not open")
        self._check_thread()
        if type(timeout_ms) is not int or timeout_ms < 0: raise ValueError("timeout_ms must be nonnegative int")
        deadline = time.monotonic() + timeout_ms / 1000.0
        delay = _SHM_POLL_MIN_S
        while True:
            if self._connection.closed:
                raise OutputReaderError("producer command session is disconnected")
            if self._socket is not None:
                remaining_ms = max(0, math.ceil((deadline - time.monotonic()) * 1000.0))
                encoded = self._read_zmq(remaining_ms)
            else:
                encoded = self._read_shm()
            frame = self._accept(encoded) if encoded is not None else None
            if frame is not None:
                self._last_frame = frame
                return frame
            remaining = deadline - time.monotonic()
            if remaining <= 0: return None
            if self._socket is None:
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, _SHM_POLL_MAX_S)

    def _read_shm(self) -> bytes | None:
        try: encoded = self._shm_reader.read_latest()
        except (OSError, ValueError) as exc:
            raise OutputReaderError(f"latest-frame read failed: {exc}") from exc
        if encoded is None: self._check_retired()
        return encoded

    def _check_retired(self) -> None:
        now = time.monotonic()
        if self._liveness_fd is None or now < self._next_liveness_check: return
        self._next_liveness_check = now + _LIVENESS_CHECK_INTERVAL_S
        if os.fstat(self._liveness_fd).st_nlink == 0:
            raise StreamReopenRequired("producer retired the stream object; explicitly reopen the reader")

    def _accept(self, encoded: bytes) -> PoseStreamFrame | CameraStreamFrame | None:
        try:
            value = (decode_camera_frame(encoded, max_pixel_bytes=self._max_pixel_bytes)
                     if self._kind == "camera" else decode_pose_frame(encoded))
        except ValueError as exc:
            raise OutputReaderError(f"producer sent an undecodable {self._kind} frame: {exc}") from exc
        identity = self._identity
        if (value["producer_boot_id"] != identity["producer_boot_id"]
                or value["stream_id"] != identity["stream_id"]):
            raise StreamReopenRequired("producer stream identity changed; explicitly reopen the reader")
        if value["stream_generation"] < identity["stream_generation"]: return None
        if (value["stream_generation"] > identity["stream_generation"]
                or value["source_revision"] != identity["source_revision"]):
            raise StreamReopenRequired("producer stream generation changed; explicitly reopen the reader")
        if self._kind == "camera":
            for field in ("camera_name", "camera_configuration_revision", "encoding",
                          "width", "height", "stride_bytes"):
                if value[field] != identity[field]:
                    raise StreamReopenRequired("camera stream configuration changed; explicitly reopen the reader")
        if value["sequence"] <= self._last_sequence: return None
        self._last_sequence = value["sequence"]
        if self._kind == "camera":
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
        if self._liveness_fd is not None: os.close(self._liveness_fd)
        if self._live is not None: self._live.close()
        if self._socket is not None: self._socket.close(0)
        if self._context is not None: self._context.term()
        self._socket = self._context = self._shm_reader = self._live = None
        self._liveness_fd = None; self._last_frame = None
        self._identity = None; self._thread_id = None; self._last_sequence = 0
        self._max_pixel_bytes = None; self._kind = "pose"

    def _check_thread(self) -> None:
        if self._thread_id is None or threading.get_ident() != self._thread_id:
            raise RuntimeError("output reader use must remain on its opening thread")
