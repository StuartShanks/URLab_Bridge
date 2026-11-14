"""Explicit, session-scoped URLab command connections.

The command socket is deliberately confined to one worker thread. Apart from
making ZeroMQ's thread-affinity rule easy to audit, this lets a single
monotonic deadline cover time waiting in the queue, sending, and receiving.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from ._exact_shm import ExactShmAccessError, ExactShmRegionAccess
from .connection_endpoint import CommandEndpoint
from ._wire import generated as wire_generated
from ._wire.operation_schema import validate_request_body
from ._wire.request_envelope import (
    DEFAULT_LIMITS,
    ConnectReply,
    ConnectRequest,
    DisconnectReply,
    DisconnectRequest,
    Execution,
    ReplyEnvelope,
    ReplyKind,
    RequestEnvelope,
    RequestEnvelopeError,
    ShmDataNegotiation,
    WireMap,
    decode_connect_reply,
    decode_disconnect_reply,
    decode_protocol_error,
    decode_reply,
    decode_request,
    encode_connect_request,
    encode_disconnect_request,
    encode_request,
)
from .errors import (
    SESSION_LOST_CODES,
    URLabOutcomeUnknownError,
    URLabRPCError,
    URLabSessionLostError,
    URLabTimeoutError,
)


_PROTOCOL_VERSION = 2
_POLL_INTERVAL_MS = 50
_DISCONNECT_BUDGET_S = 0.1
_MAX_ENVELOPE_BYTES = DEFAULT_LIMITS.max_input_bytes
_MAX_INLINE_REPLY_BYTES = int(wire_generated.CONNECT_LIMITS["max_inline_reply_bytes"])
# gRPC limits apply to the complete protobuf message. The URLab payload is nested
# inside UrlabPacket and google.protobuf.Any, so reserve a small, fixed allowance
# for their tags, lengths, type URL, operation identifier and sequence.
_GRPC_OUTER_ALLOWANCE_BYTES = 1024
_MAX_GRPC_REQUEST_BYTES = _MAX_ENVELOPE_BYTES + _GRPC_OUTER_ALLOWANCE_BYTES
_MAX_GRPC_REPLY_BYTES = _MAX_INLINE_REPLY_BYTES + _GRPC_OUTER_ALLOWANCE_BYTES


@dataclass(slots=True)
class _TicketState:
    """Logical outcome knowledge shared by every attempt of one ticket."""

    _started_at_monotonic: float = field(default_factory=time.monotonic, init=False)
    lock: threading.Lock = field(default_factory=threading.Lock)
    outcome_unknown: bool = False

    @property
    def started_at_monotonic(self) -> float:
        return self._started_at_monotonic


@dataclass(frozen=True, slots=True)
class RequestTicket:
    """One immutable logical request, bound to its originating session."""

    protocol_version: int
    boot_id: str
    session_id: str
    request_id: int
    op: str
    payload: bytes
    _owner: object = field(repr=False, compare=False)
    _state: _TicketState = field(repr=False, compare=False)

    @property
    def started_at_monotonic(self) -> float:
        """Local creation time retained by every attempt of this logical request."""

        return self._state.started_at_monotonic

    def expires_at_monotonic(self, expires_in_s: int | float) -> float:
        """Anchor a relative retained-result lifetime to this ticket's start."""

        if (
            isinstance(expires_in_s, bool)
            or not isinstance(expires_in_s, (int, float))
            or not math.isfinite(float(expires_in_s))
            or expires_in_s <= 0
        ):
            raise ValueError("expires_in_s must be a positive finite number")
        deadline = self.started_at_monotonic + float(expires_in_s)
        if not math.isfinite(deadline):
            raise ValueError("expires_in_s exceeds the local monotonic range")
        return deadline


@dataclass(frozen=True, slots=True)
class PendingResult:
    """The server accepted a request whose terminal result is not ready."""

    ticket: RequestTicket


@dataclass(frozen=True, slots=True)
class ConnectionMetadata:
    """Immutable identity and capability data returned by ``connect``."""

    protocol_version: int
    instance_id: str
    boot_id: str
    session_id: str
    urlab_version: str
    command_endpoints: tuple[str, ...]
    services: tuple[str, ...]
    permissions: tuple[str, ...]
    data_offers: tuple[str, ...]
    limits: Mapping[str, Any]
    max_sessions: int
    session_idle_timeout_s: float


@dataclass(frozen=True, slots=True)
class _PublishedSession:
    metadata: ConnectionMetadata
    selected_data: str
    shm_access: ExactShmRegionAccess | None


@dataclass(slots=True)
class _WorkStatus:
    """Completion state shared by a caller and the socket worker."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    done: threading.Event = field(default_factory=threading.Event)
    sent: bool = False
    finished: bool = False
    reply: Any = None
    error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class _QueuedWork:
    """A frozen wire request plus its absolute monotonic deadline."""

    payload: bytes
    op: str
    deadline: float
    timeout_s: float
    status: _WorkStatus
    decoder: Callable[[bytes], Any]
    ticket_state: _TicketState | None = None


class _GrpcBeforeEnqueueTimeout(Exception):
    """The call deadline expired before its stream accepted the request."""


class _GrpcOutcomeUnknown(ConnectionError):
    """A gRPC stream failed after accepting a request without a safe reply."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.request_sent = True
        self.outcome_unknown = True


class _GrpcAfterEnqueueTimeout(_GrpcOutcomeUnknown):
    """The deadline expired after the gRPC stream accepted the request."""


class _GrpcCommandBackend:
    """Worker-owned dm_env_rpc stream and its one bounded response reader."""

    def __init__(self, endpoint: CommandEndpoint, modules: tuple[Any, ...]) -> None:
        (
            self.grpc,
            self.dm_env_rpc_pb2,
            self.dm_env_rpc_pb2_grpc,
            self.urlab_packet_pb2,
        ) = modules
        self.target = endpoint.adapter_target
        self.sequence_id = 0
        self.channel: Any = None
        self.call: Any = None
        self.request_queue: queue.Queue[Any] | None = None
        self.stream_stop: threading.Event | None = None
        self.reader: threading.Thread | None = None

    def ensure_stream(self, deadline: float, closed: threading.Event) -> None:
        if self.channel is not None:
            return
        channel = self.grpc.insecure_channel(
            self.target,
            options=[
                ("grpc.max_send_message_length", _MAX_GRPC_REQUEST_BYTES),
                ("grpc.max_receive_message_length", _MAX_GRPC_REPLY_BYTES),
                ("grpc.keepalive_time_ms", 20000),
                ("grpc.keepalive_timeout_ms", 10000),
                ("grpc.keepalive_permit_without_calls", 1),
                ("grpc.http2.max_pings_without_data", 0),
            ],
        )
        self.channel = channel
        ready = self.grpc.channel_ready_future(channel)
        while True:
            if closed.is_set():
                self.retire_stream()
                raise RuntimeError("connection is closed")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.retire_stream()
                raise _GrpcBeforeEnqueueTimeout
            try:
                ready.result(timeout=min(_POLL_INTERVAL_MS / 1000.0, remaining))
                break
            except self.grpc.FutureTimeoutError:
                continue
            except BaseException as exc:
                self.retire_stream()
                raise ConnectionError(
                    f"gRPC command endpoint {self.target} is unavailable"
                ) from exc

        request_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        stream_stop = threading.Event()

        def requests() -> Any:
            while not stream_stop.is_set():
                try:
                    request = request_queue.get(timeout=_POLL_INTERVAL_MS / 1000.0)
                except queue.Empty:
                    continue
                if request is None:
                    return
                yield request

        stub = self.dm_env_rpc_pb2_grpc.EnvironmentStub(channel)
        self.request_queue = request_queue
        self.stream_stop = stream_stop
        try:
            call = stub.Process(requests())
        except BaseException:
            self.retire_stream()
            raise
        self.call = call

    def make_request(self, op: str, payload: bytes) -> tuple[int, Any]:
        self.sequence_id = self.sequence_id % ((1 << 64) - 1) + 1
        sequence_id = self.sequence_id
        packet = self.urlab_packet_pb2.UrlabPacket(
            op=op,
            payload=payload,
            sequence_id=sequence_id,
        )
        request = self.dm_env_rpc_pb2.EnvironmentRequest()
        request.extension.Pack(packet)
        return sequence_id, request

    def submit(self, request: Any) -> None:
        assert self.request_queue is not None
        try:
            self.request_queue.put_nowait(request)
        except queue.Full as exc:
            self.retire_stream()
            raise ConnectionError("gRPC request stream did not accept the request") from exc

    def receive(
        self,
        *,
        deadline: float,
        closed: threading.Event,
        op: str,
    ) -> Any:
        assert self.call is not None
        incoming: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
        call = self.call

        def read_one() -> None:
            try:
                incoming.put_nowait((True, next(call)))
            except BaseException as exc:
                incoming.put_nowait((False, exc))

        reader = threading.Thread(
            target=read_one,
            name="URLabGrpcResponse",
            daemon=True,
        )
        self.reader = reader
        reader.start()
        while True:
            if closed.is_set():
                self.retire_stream()
                raise RuntimeError("connection is closed")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.retire_stream()
                raise _GrpcAfterEnqueueTimeout(
                    f"gRPC RPC {op!r} outcome unknown after enqueue; "
                    "request may have executed and was not retried"
                )
            try:
                succeeded, value = incoming.get(
                    timeout=min(_POLL_INTERVAL_MS / 1000.0, remaining)
                )
            except queue.Empty:
                continue
            reader.join()
            self.reader = None
            if succeeded:
                return value
            self.retire_stream()
            raise _GrpcOutcomeUnknown(
                f"gRPC RPC {op!r} outcome unknown after enqueue; "
                f"request may have executed and was not retried: {value}"
            ) from value

    def decode_response(self, response: Any, sequence_id: int, op: str) -> bytes:
        if response.HasField("error"):
            status = response.error
            self.retire_stream()
            raise _GrpcOutcomeUnknown(
                f"gRPC RPC {op!r} outcome unknown after enqueue; uncorrelated "
                f"Environment.Process status {status.code}: "
                f"{status.message or 'no status message'}"
            )

        packet = self.urlab_packet_pb2.UrlabPacket()
        if not response.extension.Unpack(packet):
            self.retire_stream()
            raise _GrpcOutcomeUnknown(
                f"gRPC RPC {op!r} outcome unknown after enqueue; "
                "reply carried no UrlabPacket and request was not retried"
            )
        if packet.sequence_id == 0 or packet.sequence_id != sequence_id:
            received = packet.sequence_id
            self.retire_stream()
            raise _GrpcOutcomeUnknown(
                f"gRPC RPC {op!r} outcome unknown after enqueue; reply sequence "
                f"{received} did not match {sequence_id} and request was not retried"
            )
        if packet.op != op:
            received_op = packet.op
            self.retire_stream()
            raise _GrpcOutcomeUnknown(
                f"gRPC RPC {op!r} outcome unknown after enqueue; reply operation "
                f"{received_op!r} did not match and request was not retried"
            )
        if packet.HasField("status") and packet.status.code:
            self.retire_stream()
            raise _GrpcOutcomeUnknown(
                f"gRPC RPC {op!r} outcome unknown after enqueue; transport packet "
                f"status {packet.status.code} has no logical request outcome: "
                f"{packet.status.message or 'no status message'}"
            )
        return bytes(packet.payload)

    def retire_stream(self) -> None:
        stream_stop, self.stream_stop = self.stream_stop, None
        request_queue, self.request_queue = self.request_queue, None
        call, self.call = self.call, None
        channel, self.channel = self.channel, None
        if stream_stop is not None:
            stream_stop.set()
        if request_queue is not None:
            try:
                request_queue.put_nowait(None)
            except queue.Full:
                pass
        if call is not None:
            try:
                call.cancel()
            except BaseException:
                pass
        if channel is not None:
            try:
                channel.close()
            except BaseException:
                pass
        reader, self.reader = self.reader, None
        if reader is not None and reader is not threading.current_thread():
            reader.join()

    def close(self) -> None:
        self.retire_stream()


class Connection:
    """A URLab v2 command session over an explicit command endpoint.

    Calls are serialized through one bounded queue. A request that times out
    after it has been sent is never replayed: the REQ socket is discarded and
    recreated before the worker accepts another request.
    """

    def __init__(
        self,
        endpoint: str | CommandEndpoint | None = None,
        *,
        grpc_target: str | None = None,
        data: str = "network",
        timeout_ms: int = 5000,
        queue_size: int = 64,
    ) -> None:
        if data not in {"network", "auto", "shm"}:
            raise ValueError("data must be 'network', 'auto', or 'shm'")
        self._default_timeout_s = self._validate_timeout(timeout_ms)
        if isinstance(queue_size, bool) or not isinstance(queue_size, int) or queue_size <= 0:
            raise ValueError("queue_size must be a positive integer")

        if grpc_target is not None:
            if endpoint is not None:
                raise ValueError("pass either endpoint or grpc_target, not both")
            self.endpoint = CommandEndpoint.from_grpc_target(grpc_target)
        elif isinstance(endpoint, CommandEndpoint):
            self.endpoint = endpoint
        elif endpoint is not None:
            self.endpoint = CommandEndpoint.parse(endpoint)
        else:
            raise ValueError("command endpoint must be a non-empty tcp:// or grpc:// URI")
        if self.endpoint.scheme == "grpc" and data == "shm":
            raise ConnectionError(
                "grpc:// command connections do not support the required shm data path"
            )

        if self.endpoint.scheme == "tcp":
            try:
                import zmq
            except ImportError as exc:  # pragma: no cover - required dependency
                raise RuntimeError("tcp:// Connection requires the 'pyzmq' package") from exc
            self._zmq = zmq
            self._grpc_modules = None
        else:
            try:
                import grpc

                from .transports._dmenv import load_stubs

                dm_env_rpc_pb2, dm_env_rpc_pb2_grpc, urlab_dm_env_rpc_pb2 = load_stubs()
            except Exception as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "grpc:// Connection requires the compatible 'grpc' dependencies"
                ) from exc
            self._zmq = None
            self._grpc_modules = (
                grpc,
                dm_env_rpc_pb2,
                dm_env_rpc_pb2_grpc,
                urlab_dm_env_rpc_pb2,
            )
        self._data_policy = data
        self._published: _PublishedSession | None = None
        self._queue: queue.Queue[_QueuedWork] = queue.Queue(maxsize=queue_size)

        self._lifecycle_lock = threading.Lock()
        self._closed_event = threading.Event()
        self._wake_worker = threading.Event()
        self._closed = False
        self._active: _QueuedWork | None = None
        self._disconnect_if_idle = False
        self._disconnect_boot_id: str | None = None
        self._disconnect_session_id: str | None = None
        self._worker_error: BaseException | None = None
        self._session_lost: URLabSessionLostError | None = None
        self._grpc_backend: _GrpcCommandBackend | None = None

        self._connect_lock = threading.Lock()
        self._connect_done = threading.Event()
        self._connect_started = False
        self._connect_error: BaseException | None = None
        self._request_id_lock = threading.Lock()
        self._next_request_id = 1
        self._ticket_owner = object()

        self._startup_done = threading.Event()
        self._startup_error: BaseException | None = None
        self._worker = threading.Thread(
            target=self._run,
            name="URLabConnection",
            daemon=True,
        )
        self._worker.start()
        self._startup_done.wait()
        if self._startup_error is not None:
            self._worker.join()
            raise RuntimeError(
                "failed to start the URLab connection worker"
            ) from self._startup_error

    @staticmethod
    def _validate_timeout(timeout_ms: int | float) -> float:
        if (
            isinstance(timeout_ms, bool)
            or not isinstance(timeout_ms, (int, float))
            or not math.isfinite(float(timeout_ms))
            or timeout_ms <= 0
        ):
            raise ValueError("timeout_ms must be a positive finite number")
        return float(timeout_ms) / 1000.0

    @property
    def metadata(self) -> ConnectionMetadata:
        published = self._published
        if published is None:
            raise RuntimeError("connection is not established; call connect() first")
        return published.metadata

    @property
    def closed(self) -> bool:
        """Whether this connection has permanently closed."""

        return self._is_closed()

    @property
    def session_lost(self) -> bool:
        """Whether the server reported this session as expired or restarted."""

        return self._session_lost is not None

    def _raise_if_session_lost(self) -> None:
        lost = self._session_lost
        if lost is None:
            return
        error = URLabSessionLostError(
            lost.code,
            f"{lost.message}; open a new Connection and connect again",
            op=lost.op,
        )
        error.execution = Execution.UNKNOWN.value  # type: ignore[attr-defined]
        raise error

    @property
    def selected_data(self) -> str:
        published = self._published
        if published is None:
            raise RuntimeError("connection is not established; call connect() first")
        return published.selected_data

    def _selected_shm_access(self) -> ExactShmRegionAccess:
        published = self._published
        if published is None:
            raise RuntimeError("connection is not established; call connect() first")
        if published.selected_data != "shm" or published.shm_access is None:
            raise RuntimeError("connection did not select shared-memory payload transfer")
        if self._is_closed() or published.shm_access.closed:
            raise RuntimeError("connection is closed")
        return published.shm_access

    def connect(self, *, recv_timeout_ms: int | float | None = None) -> ConnectionMetadata:
        """Establish the v2 session once, safely across concurrent callers."""

        timeout_s = (
            self._default_timeout_s
            if recv_timeout_ms is None
            else self._validate_timeout(recv_timeout_ms)
        )
        connect_started = time.monotonic()
        deadline = connect_started + timeout_s

        # Lifecycle is always locked before connect state. That makes the
        # closed check and cached-metadata lookup one linearizable operation.
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("connection is closed")
            with self._connect_lock:
                if self._published is not None:
                    return self._published.metadata
                if self._connect_error is not None:
                    raise self._connect_error
                owner = not self._connect_started
                if owner:
                    self._connect_started = True

        if not owner:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._connect_done.wait(remaining):
                raise self._timeout_error(
                    op="connect", timeout_s=timeout_s, request_sent=False
                )
            with self._lifecycle_lock:
                if self._closed:
                    raise RuntimeError("connection is closed")
                with self._connect_lock:
                    if self._published is not None:
                        return self._published.metadata
                    assert self._connect_error is not None
                    raise self._connect_error

        try:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                raise self._timeout_error(
                    op="connect", timeout_s=timeout_s, request_sent=False
                )
            reply = self._attempt(
                encode_connect_request(ConnectRequest(2, self._data_policy)),
                "connect",
                remaining_s * 1000.0,
                self._decode_connect_attempt,
            )
            assert isinstance(reply, ConnectReply)
            self._disconnect_boot_id = reply.boot_id
            self._disconnect_session_id = reply.session_id
            metadata = self._parse_connect_reply(reply)
            selected, shm_access = self._complete_data_negotiation(
                reply, metadata, connect_started, deadline
            )
            # Do not publish a session after close won a race with bootstrap
            # parsing. A closed Connection never returns cached metadata.
            with self._lifecycle_lock:
                if self._closed:
                    if shm_access is not None:
                        shm_access.close()
                    raise RuntimeError("connection closed during bootstrap")
                with self._connect_lock:
                    self._published = _PublishedSession(metadata, selected, shm_access)
                    self._connect_done.set()
            return metadata
        except BaseException as exc:
            with self._connect_lock:
                self._connect_error = exc
                self._connect_done.set()
            # A failed bootstrap must not leave a worker or a server session
            # behind. If the reply contained a usable session id, close also
            # attempts the bounded internal disconnect.
            self.close()
            raise

    def prepare(self, op: str, body: Mapping[str, Any]) -> RequestTicket:
        """Validate and freeze one new logical request without sending it."""

        if self._is_closed():
            raise RuntimeError("connection is closed")
        self._raise_if_session_lost()
        published = self._published
        if published is None:
            raise RuntimeError("connection is not established; call connect() first")
        metadata = published.metadata
        return self._prepare_ticket(op, body, metadata.boot_id, metadata.session_id)

    def _prepare_ticket(
        self, op: str, body: Mapping[str, Any], boot_id: str, session_id: str
    ) -> RequestTicket:
        if not isinstance(op, str) or not op:
            raise ValueError("op must be a non-empty string")
        if op not in wire_generated.ACTIVE_TYPED_OPS:
            raise ValueError(f"op {op!r} is not an active protocol-2 operation")
        normalized_body = self._validate_typed_body(op, body)

        with self._request_id_lock:
            request_id = self._next_request_id
            if request_id > (1 << 63) - 1:
                raise OverflowError("protocol-2 request IDs are exhausted for this session")
            self._next_request_id += 1

        envelope = RequestEnvelope(
            protocol_version=_PROTOCOL_VERSION,
            boot_id=boot_id,
            session_id=session_id,
            request_id=request_id,
            op=op,
            body=normalized_body,
        )
        payload = encode_request(envelope)
        return RequestTicket(
            protocol_version=_PROTOCOL_VERSION,
            boot_id=boot_id,
            session_id=session_id,
            request_id=request_id,
            op=op,
            payload=payload,
            _owner=self._ticket_owner,
            _state=_TicketState(),
        )

    def execute(
        self,
        ticket: RequestTicket,
        *,
        timeout_ms: int | float | None = None,
    ) -> Mapping[str, Any] | PendingResult:
        """Perform one attempt of an immutable request; never retries implicitly."""

        try:
            self._validate_ticket(ticket)
            return self._attempt(
                ticket.payload,
                ticket.op,
                timeout_ms,
                lambda payload: self._decode_ticket_reply(payload, ticket),
                ticket,
            )
        except BaseException as exc:
            # _attempt already classifies failures it observes. Validation can
            # still fail before _attempt when close wins a recovery race; retain
            # the earlier logical uncertainty for an owned immutable ticket.
            if (
                isinstance(ticket, RequestTicket)
                and ticket._owner is self._ticket_owner
                and not hasattr(exc, "request_sent")
            ):
                self._raise_ticket_attempt_error(
                    exc, ticket=ticket, request_sent=False
                )
            raise

    def rpc(
        self,
        op: str,
        body: Mapping[str, Any],
        *,
        timeout_ms: int | float | None = None,
    ) -> Mapping[str, Any] | PendingResult:
        """Prepare and perform one protocol-2 request attempt."""

        return self.execute(self.prepare(op, body), timeout_ms=timeout_ms)

    @staticmethod
    def _validate_typed_body(op: str, body: Mapping[str, Any]) -> WireMap:
        return validate_request_body(op, body)

    def _validate_ticket(self, ticket: RequestTicket) -> None:
        if not isinstance(ticket, RequestTicket) or ticket._owner is not self._ticket_owner:
            raise ValueError("request ticket belongs to a different Connection")
        if self._is_closed():
            raise RuntimeError("connection is closed")
        self._raise_if_session_lost()
        published = self._published
        if published is None:
            raise RuntimeError("connection is not established; call connect() first")
        metadata = published.metadata
        if (
            ticket.protocol_version != _PROTOCOL_VERSION
            or ticket.boot_id != metadata.boot_id
            or ticket.session_id != metadata.session_id
        ):
            raise ValueError("request ticket identity does not match the live session")
        try:
            decoded = decode_request(ticket.payload)
        except RequestEnvelopeError as exc:
            raise ValueError("request ticket contains invalid serialized bytes") from exc
        if (
            decoded.protocol_version != ticket.protocol_version
            or decoded.boot_id != ticket.boot_id
            or decoded.session_id != ticket.session_id
            or decoded.request_id != ticket.request_id
            or decoded.op != ticket.op
        ):
            raise ValueError("request ticket fields do not match its serialized bytes")

    def _attempt(
        self,
        payload: bytes,
        op: str,
        timeout_ms: int | float | None,
        decoder: Callable[[bytes], Any],
        ticket: RequestTicket | None = None,
    ) -> Any:
        timeout_s = (
            self._default_timeout_s
            if timeout_ms is None
            else self._validate_timeout(timeout_ms)
        )
        deadline = time.monotonic() + timeout_s

        status = _WorkStatus()
        ticket_state = ticket._state if ticket is not None else None
        work = _QueuedWork(
            payload,
            op,
            deadline,
            timeout_s,
            status,
            decoder,
            ticket_state,
        )
        try:
            self._enqueue(work)
        except BaseException as error:
            if ticket is not None:
                self._raise_ticket_attempt_error(
                    error, ticket=ticket, request_sent=False
                )
            raise

        remaining = deadline - time.monotonic()
        if remaining > 0:
            status.done.wait(remaining)

        with status.lock:
            if not status.finished:
                error = self._timeout_error(
                    op=op,
                    timeout_s=timeout_s,
                    request_sent=status.sent,
                )
                status.error = error
                status.finished = True
                status.done.set()
            error = status.error
            reply = status.reply

        if error is not None:
            if ticket is not None:
                self._raise_ticket_attempt_error(
                    error, ticket=ticket, request_sent=status.sent
                )
            raise error
        assert reply is not None
        if ticket_state is not None:
            self._set_ticket_outcome_unknown(
                ticket_state, isinstance(reply, PendingResult)
            )
        return reply

    @staticmethod
    def _set_ticket_outcome_unknown(state: _TicketState, unknown: bool) -> None:
        with state.lock:
            state.outcome_unknown = unknown

    @staticmethod
    def _ticket_outcome_unknown(state: _TicketState | None) -> bool:
        if state is None:
            return False
        with state.lock:
            return state.outcome_unknown

    def _raise_ticket_attempt_error(
        self,
        error: BaseException,
        *,
        ticket: RequestTicket,
        request_sent: bool,
    ) -> None:
        """Raise one attempt failure without discarding logical ticket state."""

        execution = getattr(error, "execution", None)
        correlated_terminal = execution in {
            Execution.REJECTED.value,
            Execution.TERMINAL.value,
        }
        if correlated_terminal:
            self._set_ticket_outcome_unknown(ticket._state, False)
            error.ticket = ticket  # type: ignore[attr-defined]
            error.request_sent = request_sent  # type: ignore[attr-defined]
            error.outcome_unknown = False  # type: ignore[attr-defined]
            raise error

        logical_unknown = (
            request_sent
            or self._ticket_outcome_unknown(ticket._state)
            or bool(getattr(error, "outcome_unknown", False))
            or execution == Execution.UNKNOWN.value
        )
        self._set_ticket_outcome_unknown(ticket._state, logical_unknown)

        if isinstance(error, URLabTimeoutError):
            error.ticket = ticket
            error.request_sent = request_sent
            error.outcome_unknown = logical_unknown
            raise error

        # A correlated logical unknown already has the server's useful code and
        # message. Preserve it while filling in this attempt's send fact.
        if isinstance(error, URLabRPCError) and hasattr(error, "execution"):
            error.ticket = ticket
            error.request_sent = request_sent
            error.outcome_unknown = logical_unknown
            raise error

        if logical_unknown:
            phase = "after sending" if request_sent else "before recovery resend"
            unknown = URLabOutcomeUnknownError(
                f"transport failed {phase}; the logical request outcome remains "
                f"unknown: {error}",
                op=ticket.op,
                ticket=ticket,
            )
            unknown.request_sent = request_sent
            unknown.__cause__ = error
            raise unknown

        # The first attempt provably failed before send. Keep the original error
        # type while making the execution facts explicit to callers.
        error.ticket = ticket  # type: ignore[attr-defined]
        error.request_sent = False  # type: ignore[attr-defined]
        error.outcome_unknown = False  # type: ignore[attr-defined]
        raise error

    def _enqueue(self, work: _QueuedWork) -> None:
        while True:
            with self._lifecycle_lock:
                if self._closed:
                    if self._worker_error is not None:
                        raise RuntimeError("connection worker failed") from self._worker_error
                    raise RuntimeError("connection is closed")
                try:
                    self._queue.put_nowait(work)
                except queue.Full:
                    pass
                else:
                    self._wake_worker.set()
                    return

            remaining = work.deadline - time.monotonic()
            if remaining <= 0:
                raise self._timeout_error(
                    op=work.op,
                    timeout_s=work.timeout_s,
                    request_sent=False,
                )
            self._closed_event.wait(min(0.005, remaining))

    @staticmethod
    def _timeout_error(
        *, op: str, timeout_s: float, request_sent: bool
    ) -> URLabTimeoutError:
        phase = "outcome unknown after send" if request_sent else "expired before send"
        error = URLabTimeoutError(
            f"connection RPC {phase}", waited_s=timeout_s, op=op
        )
        error.request_sent = request_sent
        error.outcome_unknown = request_sent
        return error

    def _complete_data_negotiation(
        self,
        reply: ConnectReply,
        metadata: ConnectionMetadata,
        connect_started: float,
        deadline: float,
    ) -> tuple[str, ExactShmRegionAccess | None]:
        negotiation = reply.data_negotiation
        if negotiation.transfer == "network":
            if self._data_policy == "shm":
                raise ConnectionError(
                    "required shared-memory payload transfer was not selected"
                )
            return "network", None
        if not isinstance(negotiation, ShmDataNegotiation):
            raise ValueError("malformed connect reply: unknown data negotiation")
        if self.endpoint.scheme != "tcp" or "shm" not in metadata.data_offers:
            raise ValueError(
                "malformed connect reply: shared-memory negotiation was not offered "
                "on this command adapter"
            )
        if self._data_policy == "network":
            raise ValueError(
                "malformed connect reply: network policy received provisional shm"
            )
        if negotiation.challenge_byte_length != 32:
            raise ValueError(
                "malformed connect reply: shm challenge must contain exactly 32 bytes"
            )
        challenge_deadline = min(
            deadline, connect_started + negotiation.expires_in_s
        )
        if not math.isfinite(challenge_deadline):
            raise ValueError("malformed connect reply: shm challenge expiry is invalid")
        if time.monotonic() >= challenge_deadline:
            raise self._timeout_error(
                op="connect", timeout_s=0.0, request_sent=False
            )

        access: ExactShmRegionAccess | None = None
        try:
            access = ExactShmRegionAccess.open(
                negotiation.directory_path,
                metadata.boot_id,
                negotiation.region_id,
                negotiation.region_generation,
                int(metadata.limits["payload_max_blob_bytes"]),
            )
            nonce = access.read_challenge(
                negotiation.challenge_name,
                negotiation.challenge_byte_length,
                challenge_deadline,
            )
        except ExactShmAccessError as exc:
            if access is not None:
                access.close()
            if time.monotonic() >= challenge_deadline:
                raise self._timeout_error(
                    op="connect", timeout_s=0.0, request_sent=False
                ) from exc
            if self._data_policy != "auto":
                raise ConnectionError(
                    "required shared-memory payload transfer could not be prepared"
                ) from exc
            selected = self._execute_data_selection(
                metadata,
                {"transfer": "network"},
                deadline,
            )
            if selected.get("transfer") != "network":
                raise ValueError("data_select returned a different transfer backend")
            return "network", None
        except BaseException:
            if access is not None:
                access.close()
            raise

        try:
            selected = self._execute_data_selection(
                metadata,
                {
                    "transfer": "shm",
                    "region_id": negotiation.region_id,
                    "region_generation": negotiation.region_generation,
                    "challenge_name": negotiation.challenge_name,
                    "challenge_nonce": nonce,
                },
                deadline,
            )
            if (
                selected.get("transfer") != "shm"
                or selected.get("region_id") != negotiation.region_id
                or selected.get("region_generation") != negotiation.region_generation
            ):
                raise ValueError("data_select returned a different shm region identity")
            return "shm", access
        except BaseException:
            access.close()
            raise

    def _execute_data_selection(
        self,
        metadata: ConnectionMetadata,
        body: Mapping[str, Any],
        deadline: float,
    ) -> Mapping[str, Any]:
        ticket = self._prepare_ticket(
            "data_select", body, metadata.boot_id, metadata.session_id
        )
        for attempt in range(64):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._timeout_error(
                    op="data_select",
                    timeout_s=0.0,
                    request_sent=self._ticket_outcome_unknown(ticket._state),
                )
            result = self._attempt(
                ticket.payload,
                ticket.op,
                remaining * 1000.0,
                lambda payload: self._decode_ticket_reply(payload, ticket),
                ticket,
            )
            if not isinstance(result, PendingResult):
                return result
            if attempt < 63:
                backoff = min(0.5, 0.01 * (2 ** min(attempt, 6)))
                self._closed_event.wait(
                    min(backoff, max(0.0, deadline - time.monotonic()))
                )
                if self._is_closed():
                    raise RuntimeError("connection is closed")
        raise URLabTimeoutError(
            "data_select remained pending after 64 same-ticket attempts",
            waited_s=max(0.0, time.monotonic() - ticket.started_at_monotonic),
            op="data_select",
        )

    def _parse_connect_reply(self, reply: ConnectReply) -> ConnectionMetadata:
        for endpoint in reply.command_endpoints:
            try:
                CommandEndpoint.parse(endpoint)
            except ValueError as exc:
                raise ValueError(
                    f"malformed connect reply: command_endpoints contains "
                    f"an invalid endpoint {endpoint!r}"
                ) from exc
        allowed_adapters = set(wire_generated.COMMAND_ADAPTERS)
        for endpoint in reply.command_endpoints:
            scheme = CommandEndpoint.parse(endpoint).scheme
            adapter_name = "zmq" if scheme == "tcp" else scheme
            if adapter_name not in allowed_adapters:
                raise ValueError("malformed connect reply: command endpoint adapter is undeclared")
        active_services = set(wire_generated.ACTIVE_TYPED_SERVICES)
        if not set(reply.services).issubset(active_services):
            raise ValueError("malformed connect reply: services contains an undeclared service")
        permission_tokens = wire_generated.PROTOCOL_V2_PERMISSION_TOKENS
        if not set(reply.permissions).issubset(permission_tokens):
            raise ValueError(
                "malformed connect reply: permissions contains an undeclared "
                "protocol-2 capability"
            )
        adapter = "zmq" if self.endpoint.scheme == "tcp" else "grpc"
        adapter_has_typed_ops = any(
            adapter in wire_generated.OP_ALLOWED_ADAPTERS.get(op, ())
            for op in wire_generated.ACTIVE_TYPED_OPS
        )
        if reply.services and not adapter_has_typed_ops:
            raise ValueError("malformed connect reply: service is not callable on this adapter")
        if (
            not reply.data_offers
            or len(set(reply.data_offers)) != len(reply.data_offers)
            or not set(reply.data_offers).issubset({"network", "shm"})
            or "network" not in reply.data_offers
        ):
            raise ValueError(
                "malformed connect reply: data_offers must be unique supported transfers"
            )
        if self.endpoint.scheme == "grpc" and reply.data_offers != ("network",):
            raise ValueError("malformed connect reply: grpc may offer only network data")

        limits = reply.limits.to_builtin()
        fixed_limits = dict(wire_generated.CONNECT_LIMITS)
        configurable_limits = dict(wire_generated.CONFIGURABLE_CONNECT_LIMITS)
        if set(limits) != set(fixed_limits) | set(configurable_limits):
            raise ValueError("malformed connect reply: limits keys do not match the generated schema")
        for name, expected in fixed_limits.items():
            value = limits[name]
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"malformed connect reply: limits.{name} has an unexpected value")
        for name, type_name in configurable_limits.items():
            value = limits[name]
            if type_name == "positive_int64":
                valid = type(value) is int and 1 <= value <= (1 << 63) - 1
            elif type_name == "finite_float":
                valid = (
                    type(value) is float
                    and math.isfinite(value)
                    and value > 0
                )
            else:
                raise RuntimeError(
                    f"unsupported generated configurable limit type {type_name!r}"
                )
            if not valid:
                raise ValueError(
                    f"malformed connect reply: limits.{name} must have generated "
                    f"type {type_name}"
                )
        if not (
            limits["payload_max_chunk_bytes"]
            <= limits["payload_max_blob_bytes"]
            <= limits["payload_max_session_bytes"]
            <= limits["payload_max_global_bytes"]
        ):
            raise ValueError("malformed connect reply: payload byte limits are inconsistent")
        if (
            limits["payload_max_chunks_per_blob"]
            * limits["payload_max_chunk_bytes"]
            < limits["payload_max_blob_bytes"]
        ):
            raise ValueError(
                "malformed connect reply: payload chunk bounds cannot cover max_blob_bytes"
            )
        if not (
            limits["payload_max_session_blob_count"]
            <= limits["payload_max_blob_count"]
        ):
            raise ValueError("malformed connect reply: payload blob counts are inconsistent")
        if (
            limits["payload_max_session_physical_object_count"]
            < limits["payload_max_session_blob_count"]
        ):
            raise ValueError(
                "malformed connect reply: payload physical object count is inconsistent"
            )
        if limits["payload_max_active_sessions"] > limits["max_sessions"]:
            raise ValueError(
                "malformed connect reply: payload active sessions exceed protocol sessions"
            )
        max_sessions = limits.get("max_sessions")
        if (
            isinstance(max_sessions, bool)
            or not isinstance(max_sessions, int)
            or max_sessions <= 0
        ):
            raise ValueError(
                "malformed connect reply: limits.max_sessions must be a positive integer"
            )
        idle_timeout = limits.get("session_idle_timeout_s")
        if (
            isinstance(idle_timeout, bool)
            or not isinstance(idle_timeout, (int, float))
            or not math.isfinite(float(idle_timeout))
            or idle_timeout <= 0
        ):
            raise ValueError(
                "malformed connect reply: limits.session_idle_timeout_s "
                "must be a positive finite number"
            )

        immutable_limits = MappingProxyType(
            {str(key): self._freeze(value) for key, value in limits.items()}
        )
        return ConnectionMetadata(
            protocol_version=reply.protocol_version,
            instance_id=reply.instance_id,
            boot_id=reply.boot_id,
            session_id=reply.session_id,
            urlab_version=reply.urlab_version,
            command_endpoints=reply.command_endpoints,
            services=reply.services,
            permissions=reply.permissions,
            data_offers=reply.data_offers,
            limits=immutable_limits,
            max_sessions=max_sessions,
            session_idle_timeout_s=float(idle_timeout),
        )

    @classmethod
    def _freeze(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return MappingProxyType({key: cls._freeze(item) for key, item in value.items()})
        if isinstance(value, (list, tuple)):
            return tuple(cls._freeze(item) for item in value)
        if isinstance(value, set):
            return frozenset(cls._freeze(item) for item in value)
        if isinstance(value, bytearray):
            return bytes(value)
        return value

    def _is_closed(self) -> bool:
        with self._lifecycle_lock:
            return self._closed

    def _run(self) -> None:
        context = None
        socket = None
        poller = None
        try:
            if self.endpoint.scheme == "tcp":
                context = self._zmq.Context()
                socket, poller = self._new_socket(context)
            else:
                assert self._grpc_modules is not None
                self._grpc_backend = _GrpcCommandBackend(
                    self.endpoint, self._grpc_modules
                )
        except BaseException as exc:
            self._startup_error = exc
            self._startup_done.set()
            if socket is not None:
                socket.close(0)
            if context is not None:
                context.term()
            return

        self._startup_done.set()
        try:
            while True:
                self._wake_worker.clear()
                with self._lifecycle_lock:
                    if self._closed:
                        break
                    try:
                        work = self._queue.get_nowait()
                    except queue.Empty:
                        work = None
                    else:
                        self._active = work

                if work is None:
                    self._wake_worker.wait(_POLL_INTERVAL_MS / 1000.0)
                    continue

                try:
                    socket, poller = self._exchange(
                        context, socket, poller, work
                    )
                except BaseException as exc:
                    worker_error = RuntimeError("connection worker failed")
                    worker_error.__cause__ = exc
                    with work.status.lock:
                        self._complete_locked(work.status, error=worker_error)
                    raise
                finally:
                    with self._lifecycle_lock:
                        if self._active is work:
                            self._active = None
        except BaseException as exc:  # keep worker death visible to every caller
            self._worker_error = exc
            with self._lifecycle_lock:
                self._closed = True
                self._closed_event.set()
            self._finish_active_and_queued(RuntimeError("connection worker failed"))
        finally:
            self._finish_active_and_queued(RuntimeError("connection is closed"))
            if (
                self._disconnect_if_idle
                and self._disconnect_boot_id is not None
                and self._disconnect_session_id is not None
            ):
                if self.endpoint.scheme == "tcp":
                    self._best_effort_disconnect(
                        socket, poller, self._disconnect_boot_id, self._disconnect_session_id
                    )
                else:
                    self._best_effort_grpc_disconnect(
                        self._disconnect_boot_id, self._disconnect_session_id
                    )
            if self._grpc_backend is not None:
                self._grpc_backend.close()
            if socket is not None:
                socket.close(0)
            if context is not None:
                context.term()

    def _new_socket(self, context: Any) -> tuple[Any, Any]:
        socket = context.socket(self._zmq.REQ)
        try:
            socket.setsockopt(self._zmq.LINGER, 0)
            socket.setsockopt(self._zmq.MAXMSGSIZE, _MAX_INLINE_REPLY_BYTES)
            if ":" in self.endpoint.host:
                socket.setsockopt(self._zmq.IPV6, 1)
            socket.connect(self.endpoint.canonical_uri)
            poller = self._zmq.Poller()
            poller.register(socket, self._zmq.POLLIN)
            return socket, poller
        except BaseException:
            socket.close(0)
            raise

    def _replace_socket(self, context: Any, socket: Any) -> tuple[Any, Any]:
        socket.close(0)
        return self._new_socket(context)

    def _exchange(
        self,
        context: Any,
        socket: Any,
        poller: Any,
        work: _QueuedWork,
    ) -> tuple[Any, Any]:
        if self.endpoint.scheme == "tcp":
            return self._exchange_tcp(context, socket, poller, work)
        self._exchange_grpc(work)
        return socket, poller

    def _exchange_tcp(
        self,
        context: Any,
        socket: Any,
        poller: Any,
        work: _QueuedWork,
    ) -> tuple[Any, Any]:
        status = work.status

        while True:
            with status.lock:
                if status.finished:
                    return socket, poller
                if time.monotonic() >= work.deadline or self._closed_event.is_set():
                    if self._closed_event.is_set():
                        error: BaseException = RuntimeError("connection is closed")
                    else:
                        error = self._timeout_error(
                            op=work.op,
                            timeout_s=work.timeout_s,
                            request_sent=False,
                        )
                    self._complete_locked(status, error=error)
                    return socket, poller
                try:
                    socket.send(work.payload, flags=self._zmq.NOBLOCK)
                except self._zmq.Again:
                    pass
                else:
                    status.sent = True
                    if work.ticket_state is not None:
                        self._set_ticket_outcome_unknown(work.ticket_state, True)
                    break

            self._poll_socket(socket, self._zmq.POLLOUT, work.deadline)

        while True:
            with status.lock:
                if status.finished:
                    return self._replace_socket(context, socket)
                if self._closed_event.is_set():
                    self._complete_locked(status, error=RuntimeError("connection is closed"))
                    return self._replace_socket(context, socket)
                if time.monotonic() >= work.deadline:
                    self._complete_locked(
                        status,
                        error=self._timeout_error(
                            op=work.op,
                            timeout_s=work.timeout_s,
                            request_sent=True,
                        ),
                    )
                    return self._replace_socket(context, socket)

            events = dict(poller.poll(self._poll_timeout_ms(work.deadline)))
            if not events.get(socket, 0) & self._zmq.POLLIN:
                continue
            try:
                payload = socket.recv(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                continue

            if len(payload) > _MAX_INLINE_REPLY_BYTES:
                with status.lock:
                    self._complete_locked(
                        status,
                        error=ValueError(
                            "command reply exceeds the negotiated inline reply limit"
                        ),
                    )
                return self._replace_socket(context, socket)

            try:
                reply = work.decoder(payload)
            except BaseException as exc:
                with status.lock:
                    self._complete_locked(status, error=exc)
            else:
                with status.lock:
                    self._complete_locked(status, reply=reply)
            return socket, poller

    def _exchange_grpc(
        self,
        work: _QueuedWork,
        *,
        allow_closed: bool = False,
    ) -> None:
        backend = self._grpc_backend
        assert backend is not None
        status = work.status
        cancel_event = threading.Event() if allow_closed else self._closed_event

        with status.lock:
            if status.finished:
                return
        try:
            backend.ensure_stream(work.deadline, cancel_event)
        except _GrpcBeforeEnqueueTimeout:
            with status.lock:
                self._complete_locked(
                    status,
                    error=self._timeout_error(
                        op=work.op,
                        timeout_s=work.timeout_s,
                        request_sent=False,
                    ),
                )
            return
        except BaseException as exc:
            with status.lock:
                self._complete_locked(status, error=exc)
            return

        sequence_id, request = backend.make_request(work.op, work.payload)
        with status.lock:
            if status.finished:
                return
            if cancel_event.is_set():
                self._complete_locked(status, error=RuntimeError("connection is closed"))
                return
            if time.monotonic() >= work.deadline:
                self._complete_locked(
                    status,
                    error=self._timeout_error(
                        op=work.op,
                        timeout_s=work.timeout_s,
                        request_sent=False,
                    ),
                )
                return
            try:
                backend.submit(request)
            except BaseException as exc:
                self._complete_locked(status, error=exc)
                return
            status.sent = True
            if work.ticket_state is not None:
                self._set_ticket_outcome_unknown(work.ticket_state, True)

        try:
            response = backend.receive(
                deadline=work.deadline,
                closed=cancel_event,
                op=work.op,
            )
        except _GrpcAfterEnqueueTimeout:
            with status.lock:
                self._complete_locked(
                    status,
                    error=self._timeout_error(
                        op=work.op,
                        timeout_s=work.timeout_s,
                        request_sent=True,
                    ),
                )
            return
        except (RuntimeError, _GrpcOutcomeUnknown) as exc:
            with status.lock:
                self._complete_locked(status, error=exc)
            return

        with status.lock:
            if status.finished or time.monotonic() >= work.deadline:
                if not status.finished:
                    self._complete_locked(
                        status,
                        error=self._timeout_error(
                            op=work.op,
                            timeout_s=work.timeout_s,
                            request_sent=True,
                        ),
                    )
                backend.retire_stream()
                return
            if cancel_event.is_set():
                self._complete_locked(status, error=RuntimeError("connection is closed"))
                backend.retire_stream()
                return

        try:
            payload = backend.decode_response(response, sequence_id, work.op)
            reply = work.decoder(payload)
        except BaseException as exc:
            with status.lock:
                self._complete_locked(status, error=exc)
        else:
            with status.lock:
                self._complete_locked(status, reply=reply)

    def _poll_socket(self, socket: Any, event: int, deadline: float) -> None:
        socket.poll(self._poll_timeout_ms(deadline), event)

    @staticmethod
    def _poll_timeout_ms(deadline: float) -> int:
        remaining_ms = max(0, math.ceil((deadline - time.monotonic()) * 1000.0))
        return min(_POLL_INTERVAL_MS, remaining_ms)

    @staticmethod
    def _decode_connect_attempt(payload: bytes) -> ConnectReply:
        try:
            return decode_connect_reply(payload)
        except RequestEnvelopeError as connect_error:
            try:
                error = decode_protocol_error(payload)
            except RequestEnvelopeError:
                raise ValueError(
                    f"malformed connect reply: {connect_error.detail}"
                ) from connect_error
            raise URLabRPCError(error.code, error.message, op="connect")

    @staticmethod
    def _decode_disconnect_attempt(
        payload: bytes, boot_id: str, session_id: str
    ) -> DisconnectReply:
        reply = decode_disconnect_reply(payload)
        if reply.boot_id != boot_id or reply.session_id != session_id:
            raise ValueError("disconnect reply identity does not match the closing session")
        return reply

    def _decode_ticket_reply(
        self, payload: bytes, ticket: RequestTicket
    ) -> Mapping[str, Any] | PendingResult:
        try:
            reply = decode_reply(payload)
        except RequestEnvelopeError as reply_error:
            try:
                protocol_error = decode_protocol_error(payload)
                detail = (
                    "received an uncorrelated protocol error after send: "
                    f"[{protocol_error.code}] {protocol_error.message}"
                )
            except RequestEnvelopeError:
                detail = "received a malformed or uncorrelated reply after send"
            raise URLabOutcomeUnknownError(
                detail, op=ticket.op, ticket=ticket
            ) from reply_error
        if (
            reply.protocol_version != ticket.protocol_version
            or reply.boot_id != ticket.boot_id
            or reply.session_id != ticket.session_id
            or reply.request_id != ticket.request_id
            or reply.op != ticket.op
        ):
            raise URLabOutcomeUnknownError(
                "reply routing identity does not match the sent request",
                op=ticket.op,
                ticket=ticket,
            )
        if reply.kind is ReplyKind.PENDING:
            return PendingResult(ticket)
        if reply.kind is ReplyKind.ERROR:
            assert reply.error is not None
            error_type = (
                URLabSessionLostError
                if reply.error.code in SESSION_LOST_CODES
                else URLabRPCError
            )
            error = error_type(reply.error.code, reply.error.message, op=ticket.op)
            error.execution = reply.error.execution.value
            error.ticket = ticket
            error.outcome_unknown = reply.error.execution is Execution.UNKNOWN
            if isinstance(error, URLabSessionLostError):
                self._session_lost = error
            raise error
        assert reply.result is not None
        try:
            self._validate_typed_result(ticket.op, reply.result)
        except (TypeError, ValueError) as exc:
            unknown = URLabOutcomeUnknownError(
                f"correlated result violates the generated schema: {exc}",
                op=ticket.op,
                ticket=ticket,
            )
            unknown.__cause__ = exc
            raise unknown
        return self._freeze(reply.result.to_builtin())

    @classmethod
    def _validate_typed_result(cls, op: str, result: WireMap) -> None:
        shapes = wire_generated.TYPED_RESULT_SHAPES
        if op not in shapes:
            raise ValueError(f"op {op!r} has no generated result shape")
        cls._validate_result_shape(result, op, shapes, "result")
        if op == "simulation_describe":
            model = result["model"]
            actuators = result["actuators"]
            if not isinstance(model, WireMap) or not isinstance(actuators, tuple):
                raise ValueError("generated simulation_describe shape is inconsistent")
            control_count = model["nu"]
            if type(control_count) is not int:
                raise ValueError("generated model.nu shape is inconsistent")
            for index, actuator in enumerate(actuators):
                if not isinstance(actuator, WireMap):
                    raise ValueError("generated actuator shape is inconsistent")
                address = actuator["control_address"]
                width = actuator["control_width"]
                if type(address) is not int or type(width) is not int:
                    raise ValueError("generated actuator control span is inconsistent")
                if address > control_count or width > control_count - address:
                    raise ValueError(
                        f"result.actuators[{index}] control span exceeds model.nu"
                    )

    @classmethod
    def _validate_result_shape(
        cls,
        value: object,
        shape_name: str,
        shapes: Mapping[str, Any],
        path: str,
    ) -> None:
        shape = shapes.get(shape_name)
        if not isinstance(shape, Mapping):
            raise ValueError(f"generated result shape {shape_name!r} is invalid")
        if not isinstance(value, WireMap):
            raise TypeError(f"{path} must be a map")

        tagged = shape.get("tagged")
        if isinstance(tagged, Mapping):
            names = [name for name, _ in value.entries]
            if len(names) != len(set(names)):
                raise ValueError(f"{path} contains duplicate fields")
            discriminator = tagged.get("field")
            variants = tagged.get("variants")
            if not isinstance(discriminator, str) or not isinstance(variants, Mapping):
                raise ValueError(f"generated result shape {shape_name!r} is invalid")
            try:
                tag = value[discriminator]
            except KeyError as exc:
                raise ValueError(f"{path} is missing tagged field {discriminator}") from exc
            if type(tag) is not str:
                raise TypeError(f"{path}.{discriminator} must be a string tag")
            variant = variants.get(tag)
            if not isinstance(variant, str):
                raise ValueError(f"{path}.{discriminator} has unknown tag {tag!r}")
            cls._validate_result_shape(value, variant, shapes, path)
            return

        if not isinstance(shape.get("fields"), Mapping):
            raise ValueError(f"generated result shape {shape_name!r} is invalid")
        fields = shape["fields"]
        actual = {name for name, _ in value.entries}
        allowed = set(fields)
        required = {
            name for name, declaration in fields.items()
            if declaration.get("required", not declaration.get("optional", False))
        }
        if (len(value.entries) != len(actual) or not actual.issubset(allowed)
                or not required.issubset(actual)):
            raise ValueError(
                f"{path} fields do not exactly match schema "
                f"(missing={sorted(required - actual)}, "
                f"unexpected={sorted(actual - allowed)}, duplicates={len(value.entries) - len(actual)})"
            )
        for name in actual:
            declaration = fields[name]
            item = value[name]
            cls._validate_result_value(item, declaration, shapes, f"{path}.{name}")
            length_from = declaration.get("length_from")
            if length_from is not None:
                expected = cls._resolve_result_length(value, str(length_from))
                if not isinstance(item, tuple) or len(item) != expected:
                    raise ValueError(f"{path}.{name} length does not match {length_from}")

    @classmethod
    def _validate_result_value(
        cls,
        value: object,
        declaration: Mapping[str, Any],
        shapes: Mapping[str, Any],
        path: str,
    ) -> None:
        type_name = declaration.get("type")
        if type_name == "string":
            valid = isinstance(value, str)
        elif type_name == "nonempty_string":
            valid = isinstance(value, str) and bool(value)
        elif type_name == "bool":
            literal = declaration.get("value")
            valid = type(value) is bool and (
                literal is None or (type(literal) is bool and value is literal)
            )
        elif type_name == "int64":
            valid = type(value) is int and -(1 << 63) <= value <= (1 << 63) - 1
        elif type_name == "nonnegative_int64":
            valid = type(value) is int and 0 <= value <= (1 << 63) - 1
        elif type_name == "positive_int64":
            valid = type(value) is int and 1 <= value <= (1 << 63) - 1
        elif type_name == "positive_uint32":
            valid = type(value) is int and 1 <= value <= (1 << 32) - 1
        elif type_name == "binary":
            valid = type(value) is bytes
        elif type_name == "finite_float":
            valid = type(value) is float and math.isfinite(value)
        elif type_name == "literal":
            valid = type(value) is type(declaration.get("value")) and value == declaration.get("value")
        elif isinstance(type_name, str) and type_name.startswith("array<") and type_name.endswith(">"):
            if not isinstance(value, tuple):
                valid = False
            else:
                element_type = type_name[6:-1]
                for index, item in enumerate(value):
                    cls._validate_result_value(
                        item, {"type": element_type}, shapes, f"{path}[{index}]"
                    )
                valid = True
        elif isinstance(type_name, str) and type_name in shapes:
            cls._validate_result_shape(value, type_name, shapes, path)
            valid = True
        else:
            raise ValueError(f"{path} has unsupported generated type {type_name!r}")
        if not valid:
            raise TypeError(f"{path} must have generated type {type_name}")

    @staticmethod
    def _resolve_result_length(scope: WireMap, dotted_path: str) -> int:
        value: object = scope
        for component in dotted_path.split("."):
            if not isinstance(value, WireMap):
                raise ValueError(f"length source {dotted_path!r} is not a map path")
            value = value[component]
        if type(value) is not int or value < 0 or value > (1 << 63) - 1:
            raise ValueError(f"length source {dotted_path!r} is not a nonnegative int64")
        return value

    @staticmethod
    def _complete_locked(
        status: _WorkStatus,
        *,
        reply: Any = None,
        error: BaseException | None = None,
    ) -> None:
        if status.finished:
            return
        status.reply = reply
        status.error = error
        status.finished = True
        status.done.set()

    def _finish_active_and_queued(self, error: BaseException) -> None:
        with self._lifecycle_lock:
            active = self._active
        if active is not None:
            with active.status.lock:
                self._complete_locked(active.status, error=error)
        while True:
            try:
                work = self._queue.get_nowait()
            except queue.Empty:
                break
            with work.status.lock:
                self._complete_locked(work.status, error=error)

    def _best_effort_disconnect(
        self, socket: Any, poller: Any, boot_id: str, session_id: str
    ) -> None:
        deadline = time.monotonic() + _DISCONNECT_BUDGET_S
        payload = encode_disconnect_request(
            DisconnectRequest(_PROTOCOL_VERSION, boot_id, session_id)
        )
        while time.monotonic() < deadline:
            try:
                socket.send(payload, flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                self._poll_socket(socket, self._zmq.POLLOUT, deadline)
            except self._zmq.ZMQError:
                return
            else:
                break
        else:
            return

        while time.monotonic() < deadline:
            try:
                events = dict(poller.poll(self._poll_timeout_ms(deadline)))
                if events.get(socket, 0) & self._zmq.POLLIN:
                    reply = socket.recv(flags=self._zmq.NOBLOCK)
                    self._decode_disconnect_attempt(reply, boot_id, session_id)
                    return
            except (self._zmq.Again, self._zmq.ZMQError, ValueError, RequestEnvelopeError):
                return

    def _best_effort_grpc_disconnect(self, boot_id: str, session_id: str) -> None:
        timeout_s = _DISCONNECT_BUDGET_S
        status = _WorkStatus()
        work = _QueuedWork(
            payload=encode_disconnect_request(
                DisconnectRequest(_PROTOCOL_VERSION, boot_id, session_id)
            ),
            op="disconnect",
            deadline=time.monotonic() + timeout_s,
            timeout_s=timeout_s,
            status=status,
            decoder=lambda payload: self._decode_disconnect_attempt(
                payload, boot_id, session_id
            ),
        )
        self._exchange_grpc(work, allow_closed=True)

    def close(self) -> None:
        """Wake all calls, stop the worker, and release its resources."""

        with self._lifecycle_lock:
            if self._closed:
                already_closed = True
            else:
                already_closed = False
                self._closed = True
                active_idle = self._active is None or self._active.status.finished
                self._disconnect_if_idle = active_idle and self._queue.empty()
                self._closed_event.set()
                self._wake_worker.set()
        if not already_closed or self._worker.is_alive():
            self._worker.join()
        published = self._published
        access = published.shm_access if published is not None else None
        if access is not None:
            access.close()

    def __enter__(self) -> Connection:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
