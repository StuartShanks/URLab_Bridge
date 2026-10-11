# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Command transports for ``URLabClient`` over ZMQ or gRPC."""

from __future__ import annotations

import math
import struct
from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, Optional, Tuple
from urllib.parse import urlparse


# Hosts that mean "bind on every interface" on the server side. A SUB/REQ
# socket cannot connect to any of these; they must be rewritten to the host
# the RPC channel actually reached the server on.
_BIND_WILDCARD_HOSTS = frozenset({"0.0.0.0", "*", "::", ""})


def resolve_endpoint(advertised: str, rpc_address: str) -> str:
    """Rewrite a server-advertised bind endpoint into a connectable one.

    UE advertises camera / stream endpoints in *bind* form (``tcp://0.0.0.0:NNNN``
    or ``tcp://*:NNNN``), which a subscriber cannot connect to. Substitute the
    host the RPC channel is already talking to (``rpc_address``), keeping the
    advertised port. An endpoint that already names a concrete host is returned
    unchanged, so this is safe to apply unconditionally in tooling.

    ``rpc_address`` is the ``tcp://host`` (optionally with a port) the client
    used for its RPC socket; only its host is used.
    """
    if not advertised:
        return advertised
    adv = urlparse(advertised.replace("tcp://", "http://", 1))
    host = adv.hostname
    port = adv.port
    if port is None:
        # No parseable port -- take the trailing ":NNNN" and treat the rest as host.
        head, _, tail = advertised.rpartition(":")
        try:
            port = int(tail)
        except ValueError:
            return advertised
        host = head.replace("tcp://", "", 1)
    if host is not None and host not in _BIND_WILDCARD_HOSTS:
        return advertised
    rpc = urlparse(rpc_address.replace("tcp://", "http://", 1))
    rpc_host = rpc.hostname or rpc_address.replace("tcp://", "", 1).split(":", 1)[0]
    return f"tcp://{rpc_host}:{port}"


SnapshotCallback = Callable[[Mapping[str, Any]], None]
# (pixels, frame_id, sim_time, capture_time). capture_time is Unix-epoch
# seconds the frame was captured. Camera streams require the current metadata
# header; malformed frames are dropped by the stream reader.
FrameCallback = Callable[
    [bytes, Optional[int], Optional[float], Optional[float]], None]

# Per-frame metadata header prepended to streamed camera pixels on BOTH the
# ZMQ and SHM transports. Must match FMjCameraFrameMeta on the UE side, which
# is one struct at version 2 with a static_assert on its 40-byte size.
#   (40B): magic(u32) version(u32) frame_id(u64) sim_time(f64) width(u32)
#          height(u32) capture_unix_time(f64)
CAMERA_META_MAGIC = 0x314D4355  # 'UCM1' little-endian
CAMERA_META_STRUCT_V2 = struct.Struct("<IIQdIId")    # 40


def parse_camera_frame(
    payload: bytes,
) -> Tuple[bytes, Optional[int], Optional[float], Optional[float]]:
    """Split a streamed camera payload into (pixels, frame_id, sim_time,
    capture_time).

    The payload is ``[FMjCameraFrameMeta][pixels]`` with the current 40-byte
    version-2 header. A camera stream must carry this header: missing magic,
    malformed, truncated, unknown-version, or metadata/payload-inconsistent
    frames raise ``ValueError``.

    Both producer pixel formats currently have four bytes per pixel
    (``FColor`` and float32), so dimensions must account for exactly that
    many payload bytes.
    """
    if len(payload) < 4 or struct.unpack_from("<I", payload, 0)[0] != CAMERA_META_MAGIC:
        raise ValueError("camera frame metadata magic is missing or invalid")
    if len(payload) < 8:
        raise ValueError("truncated camera frame metadata header")
    version = struct.unpack_from("<I", payload, 4)[0]
    if version != 2:
        raise ValueError(f"unsupported camera frame metadata version {version}")
    if len(payload) < CAMERA_META_STRUCT_V2.size:
        raise ValueError(
            "truncated camera frame metadata header for version 2"
        )

    fields = CAMERA_META_STRUCT_V2.unpack_from(payload, 0)
    _, _, frame_id, sim_time, width, height = fields[:6]
    capture = fields[6]
    if width == 0 or height == 0:
        raise ValueError("camera frame metadata has zero dimensions")
    if not math.isfinite(sim_time) or (capture is not None and not math.isfinite(capture)):
        raise ValueError("camera frame metadata has a non-finite timestamp")

    pixels = payload[CAMERA_META_STRUCT_V2.size:]
    expected_bytes = int(width) * int(height) * 4
    if len(pixels) != expected_bytes:
        raise ValueError(
            f"camera frame pixel payload has {len(pixels)} bytes; "
            f"expected {expected_bytes} for {width}x{height}"
        )
    return pixels, int(frame_id), float(sim_time), float(capture)


class Transport(ABC):
    """Abstract wire transport for URLabClient.

    Implementations must be safe to call `rpc()` from the main thread
    while `start_state_stream` / `start_camera_stream` callbacks fire on
    background threads. The transport owns its own threads and sockets;
    URLabClient never touches them directly.
    """

    @abstractmethod
    def rpc(
        self,
        request: Mapping[str, Any],
        *,
        recv_timeout_ms: Optional[int] = None,
    ) -> Mapping[str, Any]:
        """Send one msgpack-serialisable dict, return one dict reply.

        The transport is responsible for any encoding / decoding glue
        (msgpack on ZMQ or the render gRPC extension). Raises a transport
        exception on connection / parse failure; URLab error replies are
        returned as-is so the caller can branch on `reply["op"] == "error"`.

        ``recv_timeout_ms`` overrides the constructor-default recv timeout
        for this single call, then resets. Used for ops that legitimately
        block (e.g. ``begin_pie`` waiting on UE compile). Implementations
        that have no notion of a per-call timeout (in-process queues, etc.)
        may ignore the kwarg.
        """

    # Optional-feature negotiation. Not every transport carries every kind of
    # traffic: the dm_env_rpc transport has request/reply and a render
    # subscription but no state or camera streams. Callers must ask before
    # using one, rather than discovering it as a NotImplementedError from deep
    # inside connect().
    FEATURES: frozenset[str] = frozenset({"rpc", "state_stream", "camera_stream"})

    def supports(self, feature: str) -> bool:
        """True when this transport carries ``feature``.

        Known features: ``rpc``, ``state_stream``, ``camera_stream``.
        Implementations narrow this by overriding :attr:`FEATURES`.
        """
        return feature in self.FEATURES

    @abstractmethod
    def start_state_stream(self, on_snapshot: SnapshotCallback) -> None:
        """Spin up the state-snapshot stream. Idempotent. The callback is
        invoked from the transport's worker thread once per inbound
        snapshot.

        Only call this when :meth:`supports` says ``state_stream``."""

    @abstractmethod
    def stop_state_stream(self) -> None:
        """Tear the state stream down. Idempotent."""

    @abstractmethod
    def start_camera_stream(
        self,
        prefix: str,
        name: str,
        endpoint: str,
        topic: str,
        on_frame: FrameCallback,
        *,
        shm_file_name: Optional[str] = None,
    ) -> None:
        """Spin up a single camera stream. Idempotent per (prefix, name).

        ``shm_file_name`` is the server-advertised name of this camera's
        shared-memory ring (the hello's per-camera ``shm_file_name``), relative
        to the session directory. Command transports ignore it; explicit
        latest-buffer readers consume it independently.
        """

    @abstractmethod
    def stop_camera_streams(self) -> None:
        """Tear down every active camera stream. Idempotent."""

    @abstractmethod
    def close(self) -> None:
        """Stop all streams and close the RPC channel. Idempotent."""


def make_transport(
    name: str,
    address: str,
    *,
    step_port: int = 5559,
    state_port: int = 5555,
    recv_timeout_ms: int = 5000,
) -> Transport:
    """Pluggable transport factory. `name` is either a bare backend name
    (`"zmq"`, `"grpc"`) or a full endpoint URI whose scheme selects
    the backend:

        tcp://host:port   -> ZMQ   (port = step/RPC port)
        grpc://host:port  -> gRPC  (port = gRPC listen port)
    ``shm://`` is reserved for explicit latest-stream subscription readers and
    is rejected as a command endpoint.
    """
    # A full endpoint URI is the one selector: parse the scheme, fold the
    # authority/path onto the matching keyword, then fall through to the same
    # per-backend construction bare names use. Bare names never contain "://",
    # so this leaves the existing name paths untouched.
    if "://" in name:
        parsed = urlparse(name)
        scheme = parsed.scheme
        if scheme == "tcp":
            if parsed.hostname:
                address = f"tcp://{parsed.hostname}"
            if parsed.port is not None:
                step_port = parsed.port
            name = "zmq"
        elif scheme == "grpc":
            if parsed.hostname:
                address = f"tcp://{parsed.hostname}"
            if parsed.port is not None:
                step_port = parsed.port
            name = "grpc"
        else:
            raise ValueError(
                f"unknown endpoint scheme {scheme!r} in {name!r}; expected "
                "'tcp://' or 'grpc://'"
            )
    # Lazy imports so users can swap transports without dragging zmq/mmap
    # into a deployment that won't use them.
    if name == "zmq":
        from .zmq import ZmqTransport
        return ZmqTransport(
            address,
            step_port=step_port,
            state_port=state_port,
            recv_timeout_ms=recv_timeout_ms,
        )
    if name == "grpc":
        # dm_env_rpc backend: `step_port` is the gRPC listen port (UE ListenPort,
        # default 50051), not the ZMQ step port. Callers targeting the render
        # server over gRPC pass the gRPC port explicitly.
        from .grpc import GrpcTransport
        return GrpcTransport(
            address,
            step_port=step_port,
            recv_timeout_ms=recv_timeout_ms,
        )
    raise ValueError(
        f"unknown transport name {name!r}; expected one of 'zmq', 'grpc'"
    )


__all__ = [
    "CAMERA_META_MAGIC",
    "CAMERA_META_STRUCT_V2",
    "FrameCallback",
    "SnapshotCallback",
    "Transport",
    "make_transport",
    "parse_camera_frame",
    "resolve_endpoint",
]
