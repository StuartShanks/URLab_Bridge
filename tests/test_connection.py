from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent import futures
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, dataclass
from types import MappingProxyType
from typing import Any

import pytest
import zmq

from urlab_client._wire import generated
from urlab_client._wire.request_envelope import (
    ConnectReply,
    DisconnectReply,
    Execution,
    NetworkDataNegotiation,
    ProtocolError,
    ReplyEnvelope,
    ReplyError,
    ReplyKind,
    RequestEnvelope,
    ShmDataNegotiation,
    WireMap,
    decode_connect_request,
    decode_disconnect_request,
    decode_request,
    decode_value,
    encode_connect_reply,
    encode_disconnect_reply,
    encode_protocol_error,
    encode_reply,
    encode_value,
    normalize_value,
)
from urlab_client.connection import Connection, PendingResult, RequestTicket
from urlab_client.errors import (
    URLabOutcomeUnknownError,
    URLabRPCError,
    URLabSessionLostError,
    URLabTimeoutError,
)

_DROP_REPLY = object()


def _wire_map(value: dict[str, Any]) -> WireMap:
    normalized = normalize_value(value)
    assert isinstance(normalized, WireMap)
    return normalized


def _connect_limits(**changes: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        **generated.CONNECT_LIMITS,
        "payload_max_blob_bytes": 8 * 1024 * 1024,
        "payload_max_chunk_bytes": 64 * 1024,
        "payload_max_chunks_per_blob": 256,
        "payload_max_session_bytes": 16 * 1024 * 1024,
        "payload_max_global_bytes": 64 * 1024 * 1024,
        "payload_max_blob_count": 80,
        "payload_max_session_blob_count": 20,
        "payload_max_session_physical_object_count": 24,
        "payload_max_active_sessions": 8,
        "payload_staging_ttl_s": 45.0,
        "payload_sealed_ttl_s": 90.0,
        "payload_expired_tombstone_ttl_s": 30.0,
    }
    values.update(changes)
    return values


def _connect_reply(
    *,
    services: tuple[str, ...] = ("simulation",),
    permissions: tuple[str, ...] = (),
    limits: dict[str, Any] | None = None,
) -> bytes:
    return encode_connect_reply(
        ConnectReply(
            2,
            "instance-1",
            "boot-1",
            "session-1",
            "2.0.0",
            (),
            services,
            permissions,
            ("network",),
            NetworkDataNegotiation(),
            _wire_map(_connect_limits() if limits is None else limits),
        )
    )


def _shm_connect_reply(directory: str) -> bytes:
    return encode_connect_reply(
        ConnectReply(
            2,
            "instance-1",
            "boot-1",
            "session-1",
            "2.0.0",
            (),
            ("data",),
            (),
            ("network", "shm"),
            ShmDataNegotiation(
                "shm",
                "region-1",
                7,
                directory,
                "chl-0123456789abcdef0123456789abcdef.bin",
                32,
                30.0,
            ),
            _wire_map(_connect_limits()),
        )
    )


def _make_shm_challenge(directory: Any) -> bytes:
    directory.mkdir(mode=0o700)
    marker = directory / ".urlab-owner"
    marker.write_bytes(b"boot-1\nregion-1\n7\n")
    os.chmod(marker, 0o600)
    nonce = bytes(range(32))
    challenge = directory / "chl-0123456789abcdef0123456789abcdef.bin"
    challenge.write_bytes(nonce)
    os.chmod(challenge, 0o400)
    return nonce


def _model(**changes: Any) -> dict[str, Any]:
    value = {
        "content_sha256": "a" * 64,
        "generation": 3,
        "mujoco_version": 310,
        "nq": 2,
        "nv": 2,
        "nu": 2,
        "na": 0,
        "nsensordata": 2,
    }
    value.update(changes)
    return value


def _result_for(request: RequestEnvelope) -> dict[str, Any]:
    if request.op == "simulation_describe":
        return {
            "model": _model(),
            "joints": [{
                "id": 0, "name": "hinge", "type": 3,
                "qpos_address": 0, "qpos_width": 1,
                "dof_address": 0, "dof_width": 1,
                "limited": True, "range_min": -1.0, "range_max": 1.0,
            }],
            "actuators": [{
                "id": 0, "name": "multi_input", "control_address": 0,
                "control_width": 2,
                "controls": [
                    {"limited": True, "range_min": -2.0, "range_max": 2.0},
                    {"limited": False, "range_min": -4.0, "range_max": 4.0},
                ],
            }],
            "sensors": [{
                "id": 0, "name": "sensor", "address": 0, "dimension": 2,
                "type": 1, "semantic": 0,
            }],
            "bodies": [{"id": 0, "name": "world"}],
            "cameras": [{"id": 0, "name": "main"}],
        }
    if request.op == "simulation_observe":
        return {
            "model": _model(), "clock_epoch": 4, "step_sequence": 12,
            "time": 0.125, "qpos": [1.0, 2.0], "qvel": [3.0, 4.0],
            "ctrl": [5.0, 6.0], "sensordata": [6.0, 7.0],
        }
    if request.op == "simulation_capture_state":
        return {
            "model": _model(), "clock_epoch": 4, "mask": request.body["mask"],
            "scalar": "float64", "complete_checkpoint": True,
            "state_size": 3, "state": [0.5, 1.5, 2.5],
        }
    raise AssertionError(f"unexpected operation {request.op!r}")


def _reply(
    request: RequestEnvelope,
    *,
    result: dict[str, Any] | None = None,
    error: ReplyError | None = None,
    pending: bool = False,
) -> bytes:
    if pending:
        envelope = ReplyEnvelope(
            2, request.boot_id, request.session_id, request.request_id,
            request.op, ReplyKind.PENDING,
        )
    elif error is not None:
        envelope = ReplyEnvelope(
            2, request.boot_id, request.session_id, request.request_id,
            request.op, ReplyKind.ERROR, error=error,
        )
    else:
        envelope = ReplyEnvelope(
            2, request.boot_id, request.session_id, request.request_id,
            request.op, ReplyKind.RESULT,
            result=_wire_map(_result_for(request) if result is None else result),
        )
    return encode_reply(envelope)


@dataclass(frozen=True)
class _Received:
    op: str
    payload: bytes
    message: object


Handler = Callable[[_Received], Any]


def _decode_received(payload: bytes) -> _Received:
    value = decode_value(payload)
    assert isinstance(value, WireMap)
    op = value["op"]
    assert isinstance(op, str)
    if op == "connect":
        message: object = decode_connect_request(payload)
    elif op == "disconnect":
        message = decode_disconnect_request(payload)
    else:
        message = decode_request(payload)
    return _Received(op, payload, message)


def _default_handler(received: _Received) -> bytes:
    if received.op == "connect":
        return _connect_reply()
    if received.op == "disconnect":
        request = received.message
        return encode_disconnect_reply(
            DisconnectReply(2, request.boot_id, request.session_id, True)  # type: ignore[attr-defined]
        )
    assert isinstance(received.message, RequestEnvelope)
    return _reply(received.message)


class _LocalServer:
    """A real REP server whose thread exclusively owns its socket and context."""

    def __init__(self, handler: Handler = _default_handler) -> None:
        self.handler = handler
        self._received: list[_Received] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready: queue.Queue[str | BaseException] = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        ready = self._ready.get(timeout=2)
        if isinstance(ready, BaseException):
            raise ready
        self.uri = ready

    def _run(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            port = socket.bind_to_random_port("tcp://127.0.0.1")
            endpoint = f"tcp://127.0.0.1:{port}"
            self._ready.put(endpoint)
            poller = zmq.Poller()
            poller.register(socket, zmq.POLLIN)
            while not self._stop.is_set():
                if not dict(poller.poll(20)).get(socket, 0) & zmq.POLLIN:
                    continue
                received = _decode_received(bytes(socket.recv()))
                with self._lock:
                    self._received.append(received)
                reply = self.handler(received)
                if reply is _DROP_REPLY:
                    poller.unregister(socket)
                    socket.close(0)
                    socket = context.socket(zmq.REP)
                    socket.setsockopt(zmq.LINGER, 0)
                    socket.bind(endpoint)
                    poller.register(socket, zmq.POLLIN)
                else:
                    assert isinstance(reply, bytes)
                    socket.send(reply)
        except BaseException as exc:
            if self._ready.empty():
                self._ready.put(exc)
            elif not self._stop.is_set():
                raise
        finally:
            socket.close(0)
            context.term()

    def count(self, op: str) -> int:
        with self._lock:
            return sum(item.op == op for item in self._received)

    def received(self, op: str) -> list[_Received]:
        with self._lock:
            return [item for item in self._received if item.op == op]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2)
        assert not self._thread.is_alive()


@contextmanager
def _server(handler: Handler = _default_handler) -> Iterator[_LocalServer]:
    server = _LocalServer(handler)
    try:
        yield server
    finally:
        server.close()


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 1.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition did not become true")


class _GrpcServer:
    """A real local dm_env Environment service using the vendored protos."""

    def __init__(self, handler: Handler) -> None:
        grpc = pytest.importorskip("grpc")
        from google.rpc import status_pb2

        from urlab_client.transports._dmenv import load_stubs
        dm_env_rpc_pb2, dm_env_rpc_pb2_grpc, urlab_dm_env_rpc_pb2 = load_stubs()
        owner = self

        class Servicer(dm_env_rpc_pb2_grpc.EnvironmentServicer):
            def Process(self, request_iterator: Any, context: Any) -> Any:
                for environment_request in request_iterator:
                    packet = urlab_dm_env_rpc_pb2.UrlabPacket()
                    if not environment_request.extension.Unpack(packet):
                        response = dm_env_rpc_pb2.EnvironmentResponse()
                        response.error.CopyFrom(status_pb2.Status(code=3, message="bad extension"))
                        yield response
                        continue
                    received = _decode_received(bytes(packet.payload))
                    with owner._lock:
                        owner.received.append(received)
                        owner.packet_ops.append(packet.op)
                        owner.packet_sequences.append(packet.sequence_id)
                    result = handler(received)
                    if result is _DROP_REPLY:
                        return
                    response = dm_env_rpc_pb2.EnvironmentResponse()
                    if isinstance(result, tuple) and result[0] == "outer_error":
                        response.error.CopyFrom(status_pb2.Status(code=result[1], message=result[2]))
                        yield response
                        continue
                    response_op = packet.op
                    sequence_id = packet.sequence_id
                    payload = result
                    if isinstance(result, tuple) and result[0] == "bad_sequence":
                        sequence_id += 1
                        payload = result[1]
                    elif isinstance(result, tuple) and result[0] == "bad_op":
                        response_op = "wrong"
                        payload = result[1]
                    assert isinstance(payload, bytes)
                    response_packet = urlab_dm_env_rpc_pb2.UrlabPacket(
                        op=response_op, sequence_id=sequence_id, payload=payload,
                    )
                    response.extension.Pack(response_packet)
                    yield response

        self.received: list[_Received] = []
        self.packet_ops: list[str] = []
        self.packet_sequences: list[int] = []
        self._lock = threading.Lock()
        self._executor = futures.ThreadPoolExecutor(max_workers=4)
        self._server = grpc.server(self._executor)
        dm_env_rpc_pb2_grpc.add_EnvironmentServicer_to_server(Servicer(), self._server)
        port = self._server.add_insecure_port("127.0.0.1:0")
        assert port
        self.uri = f"grpc://127.0.0.1:{port}"
        self._server.start()

    def count(self, op: str) -> int:
        with self._lock:
            return sum(item.op == op for item in self.received)

    def payloads(self, op: str) -> list[bytes]:
        with self._lock:
            return [item.payload for item in self.received if item.op == op]

    def close(self) -> None:
        self._server.stop(0).wait(2)
        self._executor.shutdown(wait=True, cancel_futures=True)


@contextmanager
def _grpc_server(handler: Handler) -> Iterator[_GrpcServer]:
    server = _GrpcServer(handler)
    try:
        yield server
    finally:
        server.close()


def test_bootstrap_is_strict_model_free_immutable_and_disconnects() -> None:
    with _server() as server:
        with Connection(server.uri, data="auto") as connection:
            metadata = connection.connect()
            assert metadata.protocol_version == 2
            assert metadata.instance_id == "instance-1"
            assert metadata.services == ("simulation",)
            assert metadata.command_endpoints == ()
            assert metadata.permissions == ()
            assert metadata.limits == _connect_limits()
            assert connection.selected_data == "network"
            assert not hasattr(metadata, "model")
            with pytest.raises(TypeError):
                metadata.limits["max_sessions"] = 2  # type: ignore[index]
            with pytest.raises(FrozenInstanceError):
                metadata.session_id = "changed"  # type: ignore[misc]
            assert connection.connect() is metadata
        assert server.count("connect") == 1
        assert server.count("disconnect") == 1
        disconnect = server.received("disconnect")[0].message
        assert disconnect.boot_id == "boot-1"  # type: ignore[attr-defined]
        assert disconnect.session_id == "session-1"  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (_connect_limits(payload_max_chunk_bytes=0), "positive_int64"),
        (
            _connect_limits(payload_max_chunk_bytes=9 * 1024 * 1024),
            "byte limits are inconsistent",
        ),
        (
            _connect_limits(payload_max_active_sessions=17),
            "active sessions exceed protocol sessions",
        ),
    ],
)
def test_bootstrap_validates_configurable_payload_limits(
    limits: dict[str, Any], message: str
) -> None:
    def handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _connect_reply(limits=limits)
        return _default_handler(received)

    with _server(handler) as server:
        connection = Connection(server.uri)
        with pytest.raises(ValueError, match=message):
            connection.connect()


def test_bootstrap_accepts_only_generated_protocol2_permissions() -> None:
    canonical = tuple(sorted(generated.PROTOCOL_V2_PERMISSION_TOKENS))

    def canonical_handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _connect_reply(permissions=canonical)
        return _default_handler(received)

    with _server(canonical_handler) as server, Connection(server.uri) as connection:
        assert connection.connect().permissions == canonical

    def legacy_handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _connect_reply(permissions=("stream_cameras",))
        return _default_handler(received)

    with _server(legacy_handler) as server:
        connection = Connection(server.uri)
        with pytest.raises(ValueError, match="undeclared protocol-2 capability"):
            connection.connect()
        assert not connection._worker.is_alive()


def test_connect_is_idempotent_and_concurrent_safe() -> None:
    entered = threading.Event()
    release = threading.Event()

    def handler(received: _Received) -> bytes:
        if received.op == "connect":
            entered.set()
            assert release.wait(1)
        return _default_handler(received)

    with _server(handler) as server, Connection(server.uri) as connection:
        results: list[object] = []
        errors: list[BaseException] = []

        def run() -> None:
            try:
                results.append(connection.connect())
            except BaseException as exc:
                errors.append(exc)

        callers = [threading.Thread(target=run) for _ in range(8)]
        for caller in callers:
            caller.start()
        assert entered.wait(1)
        release.set()
        for caller in callers:
            caller.join(1)
        assert not errors
        assert len(results) == 8
        assert all(item is results[0] for item in results)
        assert server.count("connect") == 1


def test_malformed_bootstrap_reports_codec_detail_and_cleans_up() -> None:
    def handler(received: _Received) -> bytes:
        if received.op == "connect":
            return encode_value({
                "op": "connect_ok", "protocol_version": True,
                "instance_id": "instance", "boot_id": "boot", "session_id": "session",
                "urlab_version": "2", "command_endpoints": [], "services": [],
                    "permissions": [], "data_offers": ["network"],
                    "data_negotiation": {"transfer": "network"},
                    "limits": _connect_limits(),
            })
        return _default_handler(received)

    with _server(handler) as server:
        connection = Connection(server.uri)
        with pytest.raises(ValueError, match="protocol_version must be an integer"):
            connection.connect()
        assert not connection._worker.is_alive()
        with pytest.raises(RuntimeError, match="closed"):
            connection.prepare("simulation_describe", {})


def test_prepare_freezes_exact_envelope_and_validates_generated_body() -> None:
    with _server() as server, Connection(server.uri) as connection:
        connection.connect()
        body = {"mask": 7}
        ticket = connection.prepare("simulation_capture_state", body)
        body["mask"] = 8
        decoded = decode_request(ticket.payload)
        assert decoded.body["mask"] == 7
        assert decoded.request_id == ticket.request_id == 1
        assert decoded.boot_id == ticket.boot_id == "boot-1"
        assert decoded.session_id == ticket.session_id == "session-1"
        assert decoded.op == ticket.op == "simulation_capture_state"
        assert connection.execute(ticket)["mask"] == 7
        assert server.received("simulation_capture_state")[0].payload == ticket.payload
        with pytest.raises(ValueError, match="not an active"):
            connection.prepare("render_frame", {})
        for invalid in (True, 0, -1, 1.0, 1 << 32):
            with pytest.raises(TypeError):
                connection.prepare("simulation_capture_state", {"mask": invalid})
        with pytest.raises(ValueError, match="unknown fields"):
            connection.prepare("simulation_describe", {"extra": 1})


def test_request_id_exhaustion_and_foreign_tickets_are_rejected() -> None:
    with (
        _server() as first_server,
        _server() as second_server,
        Connection(first_server.uri) as first,
        Connection(second_server.uri) as second,
    ):
            first.connect()
            second.connect()
            ticket = first.prepare("simulation_describe", {})
            with pytest.raises(ValueError, match="different Connection"):
                second.execute(ticket)
            first._next_request_id = 1 << 63
            with pytest.raises(OverflowError, match="exhausted"):
                first.prepare("simulation_describe", {})


@pytest.mark.parametrize("op,body", [
    ("simulation_describe", {}),
    ("simulation_observe", {}),
    ("simulation_capture_state", {"mask": 3}),
])
def test_active_results_are_recursively_validated_and_frozen(
    op: str, body: dict[str, Any]
) -> None:
    with _server() as server, Connection(server.uri) as connection:
        connection.connect()
        result = connection.rpc(op, body)
        assert isinstance(result, MappingProxyType)
        assert isinstance(result["model"], MappingProxyType)
        if op == "simulation_describe":
            assert isinstance(result["joints"], tuple)
            assert isinstance(result["joints"][0], MappingProxyType)
            actuator = result["actuators"][0]
            assert actuator["control_address"] == 0
            assert actuator["control_width"] == 2
            assert len(actuator["controls"]) == 2
            assert actuator["controls"][1]["limited"] is False
            assert "control_limited" not in actuator


@pytest.mark.parametrize("mutate", [
    lambda actuator: actuator["controls"].pop(),
    lambda actuator: actuator.update(control_address=1),
    lambda actuator: actuator.update(control_limited=True),
])
def test_malformed_nested_actuator_span_width_or_scalar_alias_is_uncertain(
    mutate: Callable[[dict[str, Any]], None]
) -> None:
    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        result = _result_for(received.message)
        mutate(result["actuators"][0])
        return _reply(received.message, result=result)

    with _server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        with pytest.raises(URLabOutcomeUnknownError) as caught:
            connection.execute(ticket)
        assert caught.value.ticket is ticket
        assert caught.value.outcome_unknown is True


@pytest.mark.parametrize("mutate", [
    lambda value: value.update(extra=True),
    lambda value: value.update(qpos=[1.0]),
    lambda value: value.update(time=1),
    lambda value: value["model"].update(nq=True),
])
def test_schema_invalid_correlated_result_is_uncertain_with_ticket(
    mutate: Callable[[dict[str, Any]], None]
) -> None:
    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        result = _result_for(received.message)
        mutate(result)
        return _reply(received.message, result=result)

    with _server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_observe", {})
        with pytest.raises(URLabOutcomeUnknownError) as caught:
            connection.execute(ticket)
        assert caught.value.ticket is ticket
        assert caught.value.request_sent is True
        assert caught.value.outcome_unknown is True


def test_pending_and_correlated_error_preserve_ticket_and_execution() -> None:
    attempts = 0

    def handler(received: _Received) -> bytes:
        nonlocal attempts
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        attempts += 1
        if attempts == 1:
            return _reply(received.message, pending=True)
        return _reply(received.message, error=ReplyError(
            "not_ready", "model absent", Execution.TERMINAL,
        ))

    with _server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        started = ticket.started_at_monotonic
        pending = connection.execute(ticket)
        assert pending == PendingResult(ticket)
        assert pending.ticket is ticket
        assert pending.ticket.started_at_monotonic == started
        assert ticket.expires_at_monotonic(30) == started + 30
        with pytest.raises(URLabRPCError) as caught:
            connection.execute(ticket)
        assert caught.value.ticket.started_at_monotonic == started
        assert caught.value.code == "not_ready"
        assert caught.value.ticket is ticket
        assert caught.value.execution == "terminal"
        assert caught.value.outcome_unknown is False


def test_ticket_start_cannot_be_reset_by_explicit_ticket_reconstruction() -> None:
    with _server() as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        reconstructed = RequestTicket(
            protocol_version=ticket.protocol_version,
            boot_id=ticket.boot_id,
            session_id=ticket.session_id,
            request_id=ticket.request_id,
            op=ticket.op,
            payload=ticket.payload,
            _owner=ticket._owner,
            _state=ticket._state,
        )
        assert reconstructed.started_at_monotonic == ticket.started_at_monotonic
        assert reconstructed.expires_at_monotonic(5) == ticket.expires_at_monotonic(5)
        with pytest.raises(TypeError, match="started_at_monotonic"):
            RequestTicket(
                protocol_version=ticket.protocol_version,
                boot_id=ticket.boot_id,
                session_id=ticket.session_id,
                request_id=ticket.request_id,
                op=ticket.op,
                payload=ticket.payload,
                _owner=ticket._owner,
                _state=ticket._state,
                started_at_monotonic=time.monotonic(),  # type: ignore[call-arg]
            )


def test_correlated_unknown_error_preserves_server_code_and_uncertainty() -> None:
    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        return _reply(received.message, error=ReplyError(
            "request_retired", "the retained terminal was evicted", Execution.UNKNOWN,
        ))

    with _server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        with pytest.raises(URLabRPCError) as caught:
            connection.execute(ticket)
        assert caught.value.code == "request_retired"
        assert caught.value.execution == "unknown"
        assert caught.value.ticket is ticket
        assert caught.value.outcome_unknown is True


def test_uncorrelated_and_malformed_replies_are_uncertain() -> None:
    mode = "identity"

    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        if mode == "identity":
            return encode_reply(ReplyEnvelope(
                2, received.message.boot_id, received.message.session_id,
                received.message.request_id + 1, received.message.op,
                ReplyKind.RESULT, result=_wire_map(_result_for(received.message)),
            ))
        if mode == "protocol":
            return encode_protocol_error(ProtocolError("bad_request", "bad envelope"))
        return b"\xc0"

    with _server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        for current in ("identity", "protocol", "malformed"):
            mode = current
            ticket = connection.prepare("simulation_observe", {})
            with pytest.raises(URLabOutcomeUnknownError) as caught:
                connection.execute(ticket)
            assert caught.value.ticket is ticket


def test_lost_reply_is_not_replayed_and_explicit_same_ticket_recovers() -> None:
    retained: dict[int, bytes] = {}

    def handler(received: _Received) -> Any:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        existing = retained.get(received.message.request_id)
        if existing is not None:
            return existing
        retained[received.message.request_id] = _reply(received.message)
        return _DROP_REPLY

    with _server(handler) as server, Connection(server.uri, timeout_ms=60) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_observe", {})
        with pytest.raises(URLabTimeoutError) as caught:
            connection.execute(ticket)
        assert caught.value.ticket is ticket
        assert caught.value.outcome_unknown is True
        assert server.count("simulation_observe") == 1
        recovered = connection.execute(ticket, timeout_ms=500)
        assert recovered["step_sequence"] == 12
        requests = server.received("simulation_observe")
        assert len(requests) == 2
        assert requests[0].payload == requests[1].payload == ticket.payload


def test_queued_deadline_expires_before_send_and_is_never_executed() -> None:
    entered = threading.Event()
    release = threading.Event()

    def handler(received: _Received) -> bytes:
        if received.op == "simulation_describe":
            entered.set()
            assert release.wait(1)
        return _default_handler(received)

    with _server(handler) as server, Connection(server.uri, timeout_ms=500) as connection:
        connection.connect()
        first = threading.Thread(target=lambda: connection.rpc("simulation_describe", {}))
        first.start()
        assert entered.wait(1)
        ticket = connection.prepare("simulation_observe", {})
        with pytest.raises(URLabTimeoutError) as caught:
            connection.execute(ticket, timeout_ms=30)
        assert caught.value.ticket is ticket
        assert caught.value.request_sent is False
        assert caught.value.outcome_unknown is False
        release.set()
        first.join(1)
        time.sleep(0.08)
        assert server.count("simulation_observe") == 0


def test_recovery_queued_expiry_preserves_prior_logical_uncertainty() -> None:
    entered = threading.Event()
    release = threading.Event()

    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        if received.op == "simulation_describe":
            return _reply(received.message, pending=True)
        if received.op == "simulation_observe":
            entered.set()
            assert release.wait(1)
        return _default_handler(received)

    with _server(handler) as server, Connection(server.uri, timeout_ms=500) as connection:
        connection.connect()
        recovery_ticket = connection.prepare("simulation_describe", {})
        assert connection.execute(recovery_ticket) == PendingResult(recovery_ticket)

        blocker = threading.Thread(
            target=lambda: connection.rpc("simulation_observe", {})
        )
        blocker.start()
        assert entered.wait(1)

        with pytest.raises(URLabTimeoutError) as recovery_error:
            connection.execute(recovery_ticket, timeout_ms=30)
        assert recovery_error.value.ticket is recovery_ticket
        assert recovery_error.value.request_sent is False
        assert recovery_error.value.outcome_unknown is True

        fresh_ticket = connection.prepare("simulation_capture_state", {"mask": 1})
        with pytest.raises(URLabTimeoutError) as fresh_error:
            connection.execute(fresh_ticket, timeout_ms=30)
        assert fresh_error.value.ticket is fresh_ticket
        assert fresh_error.value.request_sent is False
        assert fresh_error.value.outcome_unknown is False

        release.set()
        blocker.join(1)
        time.sleep(0.08)
        assert server.count("simulation_describe") == 1
        assert server.count("simulation_capture_state") == 0


def test_recovery_worker_failure_before_resend_preserves_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        return _reply(received.message, pending=True)

    with _server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        assert connection.execute(ticket) == PendingResult(ticket)

        def fail_before_send(
            context: Any, socket: Any, poller: Any, work: Any
        ) -> Any:
            raise RuntimeError("injected worker failure before resend")

        monkeypatch.setattr(connection, "_exchange", fail_before_send)
        with pytest.raises(URLabOutcomeUnknownError) as caught:
            connection.execute(ticket, timeout_ms=800)
        assert caught.value.ticket is ticket
        assert caught.value.request_sent is False
        assert caught.value.outcome_unknown is True
        assert server.count("simulation_describe") == 1


def test_closed_recovery_reports_prior_uncertainty_without_resend() -> None:
    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        return _reply(received.message, pending=True)

    with _server(handler) as server:
        connection = Connection(server.uri)
        connection.connect()
        ticket = connection.prepare("simulation_observe", {})
        assert connection.execute(ticket) == PendingResult(ticket)
        connection.close()

        with pytest.raises(URLabOutcomeUnknownError) as caught:
            connection.execute(ticket)
        assert caught.value.ticket is ticket
        assert caught.value.request_sent is False
        assert caught.value.outcome_unknown is True
        assert server.count("simulation_observe") == 1


def test_close_wakes_sent_and_queued_calls_and_joins_worker() -> None:
    entered = threading.Event()
    release = threading.Event()

    def handler(received: _Received) -> bytes:
        if received.op == "simulation_describe":
            entered.set()
            assert release.wait(1)
        return _default_handler(received)

    with _server(handler) as server:
        connection = Connection(server.uri, timeout_ms=1000)
        connection.connect()
        first_ticket = connection.prepare("simulation_describe", {})
        second_ticket = connection.prepare("simulation_observe", {})
        errors: list[BaseException] = []

        def call(ticket: RequestTicket) -> None:
            try:
                connection.execute(ticket)
            except BaseException as exc:
                errors.append(exc)

        first = threading.Thread(target=call, args=(first_ticket,))
        queued = threading.Thread(target=call, args=(second_ticket,))
        first.start()
        assert entered.wait(1)
        queued.start()
        _wait_until(lambda: connection._queue.qsize() == 1)
        connection.close()
        first.join(1)
        queued.join(1)
        release.set()
        assert len(errors) == 2
        sent_error = next(error for error in errors if getattr(error, "ticket", None) is first_ticket)
        assert isinstance(sent_error, URLabOutcomeUnknownError)
        queued_error = next(error for error in errors if error is not sent_error)
        assert isinstance(queued_error, RuntimeError)
        assert server.count("simulation_observe") == 0
        assert not connection._worker.is_alive()


def test_unexpected_worker_failure_wakes_sent_caller_with_ticket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _server() as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})

        def fail_exchange(context: Any, socket: Any, poller: Any, work: Any) -> Any:
            with work.status.lock:
                work.status.sent = True
            raise RuntimeError("injected worker failure")

        monkeypatch.setattr(connection, "_exchange", fail_exchange)
        started = time.monotonic()
        with pytest.raises(URLabOutcomeUnknownError) as caught:
            connection.execute(ticket, timeout_ms=800)
        assert time.monotonic() - started < 0.3
        assert caught.value.ticket is ticket
        _wait_until(lambda: not connection._worker.is_alive())


def test_socket_setup_failure_closes_untracked_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSocket:
        closed = False

        def setsockopt(self, *_: Any) -> None:
            raise RuntimeError("setup failed")

        def close(self, *_: Any) -> None:
            self.closed = True

    fake_socket = FakeSocket()

    class FakeContext:
        terminated = False

        def socket(self, *_: Any) -> FakeSocket:
            return fake_socket

        def term(self) -> None:
            self.terminated = True

    fake_context = FakeContext()
    monkeypatch.setattr(zmq, "Context", lambda: fake_context)
    with pytest.raises(RuntimeError, match="failed to start"):
        Connection("tcp://127.0.0.1:5559")
    assert fake_socket.closed
    assert fake_context.terminated


def test_required_shm_never_falls_back_to_network() -> None:
    with _server() as server:
        connection = Connection(server.uri, data="shm")
        with pytest.raises(ConnectionError, match="required shared-memory"):
            connection.connect()
        assert connection._published is None
        assert not connection._worker.is_alive()
    with pytest.raises(ConnectionError, match="do not support"):
        Connection("grpc://127.0.0.1:5559", data="shm")


def test_shm_negotiation_reads_nonce_and_collects_only_the_same_ticket(
    tmp_path: Any,
) -> None:
    directory = tmp_path / "region"
    nonce = _make_shm_challenge(directory)
    attempts = 0
    recovery_entered = threading.Event()
    allow_selection = threading.Event()

    def handler(received: _Received) -> bytes:
        nonlocal attempts
        if received.op == "connect":
            assert received.message.data_policy == "shm"  # type: ignore[attr-defined]
            return _shm_connect_reply(str(directory))
        if received.op == "data_select":
            request = received.message
            assert isinstance(request, RequestEnvelope)
            assert request.body.to_builtin() == {
                "transfer": "shm",
                "region_id": "region-1",
                "region_generation": 7,
                "challenge_name": "chl-0123456789abcdef0123456789abcdef.bin",
                "challenge_nonce": nonce,
            }
            attempts += 1
            if attempts == 1:
                return _reply(request, pending=True)
            recovery_entered.set()
            assert allow_selection.wait(1.0)
            return _reply(
                request,
                result={"transfer": "shm", "region_id": "region-1", "region_generation": 7},
            )
        return _default_handler(received)

    with _server(handler) as server:
        connection = Connection(server.uri, data="shm", timeout_ms=1000)
        with futures.ThreadPoolExecutor(max_workers=1) as pool:
            connected = pool.submit(connection.connect)
            assert recovery_entered.wait(1.0)
            with pytest.raises(RuntimeError, match="not established"):
                _ = connection.metadata
            with pytest.raises(RuntimeError, match="not established"):
                _ = connection.selected_data
            allow_selection.set()
            metadata = connected.result(timeout=1.0)
        assert metadata.services == ("data",)
        assert connection.selected_data == "shm"
        access = connection._selected_shm_access()
        assert access.region_id == "region-1"
        selections = server.received("data_select")
        assert len(selections) == 2
        assert selections[0].payload == selections[1].payload
        assert selections[0].message.request_id == selections[1].message.request_id  # type: ignore[attr-defined]
        connection.close()
        assert access.closed


def test_auto_declines_before_proof_when_local_shm_validation_fails(
    tmp_path: Any,
) -> None:
    directory = tmp_path / "missing-region"

    def handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _shm_connect_reply(str(directory))
        if received.op == "data_select":
            request = received.message
            assert isinstance(request, RequestEnvelope)
            assert request.body.to_builtin() == {"transfer": "network"}
            return _reply(request, result={"transfer": "network"})
        return _default_handler(received)

    with _server(handler) as server, Connection(
        server.uri, data="auto", timeout_ms=1000
    ) as connection:
        connection.connect()
        assert connection.selected_data == "network"
        assert len(server.received("data_select")) == 1


def test_required_shm_local_failure_and_sent_proof_never_fall_back(
    tmp_path: Any,
) -> None:
    missing = tmp_path / "missing"

    def missing_handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _shm_connect_reply(str(missing))
        return _default_handler(received)

    with _server(missing_handler) as server:
        connection = Connection(server.uri, data="shm", timeout_ms=300)
        with pytest.raises(ConnectionError, match="could not be prepared"):
            connection.connect()
        assert server.count("data_select") == 0

    directory = tmp_path / "region"
    _make_shm_challenge(directory)

    def uncertain_handler(received: _Received) -> Any:
        if received.op == "connect":
            return _shm_connect_reply(str(directory))
        if received.op == "data_select":
            return _DROP_REPLY
        return _default_handler(received)

    with _server(uncertain_handler) as server:
        connection = Connection(server.uri, data="auto", timeout_ms=200)
        with pytest.raises((URLabTimeoutError, URLabOutcomeUnknownError)):
            connection.connect()
        selections = server.received("data_select")
        assert len(selections) == 1
        assert selections[0].message.body["transfer"] == "shm"  # type: ignore[attr-defined]


def test_grpc_lifecycle_uses_no_zmq_and_rejects_simulation_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _connect_reply(services=())
        if received.op == "disconnect":
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        return _reply(received.message, error=ReplyError(
            "unsupported_adapter", "simulation operations are unavailable on grpc",
            Execution.REJECTED,
        ))

    with _grpc_server(handler) as server:
        monkeypatch.setattr(
            zmq, "Context",
            lambda: (_ for _ in ()).throw(AssertionError("gRPC created a ZMQ context")),
        )
        with Connection(server.uri) as connection:
            metadata = connection.connect()
            assert metadata.services == ()
            ticket = connection.prepare("simulation_describe", {})
            with pytest.raises(URLabRPCError) as caught:
                connection.execute(ticket)
            assert caught.value.code == "unsupported_adapter"
            assert caught.value.execution == "rejected"
            assert caught.value.ticket is ticket
        assert server.packet_ops == [item.op for item in server.received]
        assert all(sequence > 0 for sequence in server.packet_sequences)
        assert len(server.packet_sequences) == len(set(server.packet_sequences))


def test_grpc_bad_sequence_is_uncertain_and_same_ticket_can_recover() -> None:
    attempts = 0

    def handler(received: _Received) -> Any:
        nonlocal attempts
        if received.op == "connect":
            return _connect_reply(services=())
        if received.op == "disconnect":
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        attempts += 1
        rejected = _reply(received.message, error=ReplyError(
            "unsupported_adapter", "not on grpc", Execution.REJECTED,
        ))
        return ("bad_sequence", rejected) if attempts == 1 else rejected

    with _grpc_server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_observe", {})
        with pytest.raises(URLabOutcomeUnknownError) as first:
            connection.execute(ticket)
        assert first.value.ticket is ticket
        with pytest.raises(URLabRPCError) as second:
            connection.execute(ticket)
        assert second.value.execution == "rejected"
        assert server.payloads("simulation_observe") == [ticket.payload, ticket.payload]
        assert server.packet_sequences[1] != server.packet_sequences[2]


def test_grpc_outer_error_is_uncorrelated_and_outcome_unknown() -> None:
    attempts = 0

    def handler(received: _Received) -> Any:
        nonlocal attempts
        if received.op == "connect":
            return _connect_reply(services=())
        if received.op == "disconnect":
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        attempts += 1
        if attempts == 1:
            return ("outer_error", 7, "uncorrelated stream status")
        return _reply(received.message, error=ReplyError(
            "unsupported_adapter", "not on grpc", Execution.REJECTED,
        ))

    with _grpc_server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        with pytest.raises(URLabOutcomeUnknownError) as caught:
            connection.execute(ticket)
        assert caught.value.ticket is ticket
        assert caught.value.outcome_unknown is True
        with pytest.raises(URLabRPCError) as recovered:
            connection.execute(ticket)
        assert recovered.value.code == "unsupported_adapter"
        assert recovered.value.execution == "rejected"
        assert server.payloads("simulation_describe") == [ticket.payload, ticket.payload]


def test_grpc_recovery_stream_failure_before_resend_preserves_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _connect_reply(services=())
        if received.op == "disconnect":
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        return _reply(received.message, pending=True)

    with _grpc_server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        assert connection.execute(ticket) == PendingResult(ticket)
        backend = connection._grpc_backend
        assert backend is not None

        def fail_stream(deadline: float, closed: threading.Event) -> None:
            raise ConnectionError("injected channel readiness failure")

        monkeypatch.setattr(backend, "ensure_stream", fail_stream)
        with pytest.raises(URLabOutcomeUnknownError) as recovery:
            connection.execute(ticket)
        assert recovery.value.ticket is ticket
        assert recovery.value.request_sent is False
        assert recovery.value.outcome_unknown is True

        fresh = connection.prepare("simulation_observe", {})
        with pytest.raises(ConnectionError) as first_attempt:
            connection.execute(fresh)
        assert not isinstance(first_attempt.value, URLabOutcomeUnknownError)
        assert first_attempt.value.ticket is fresh  # type: ignore[attr-defined]
        assert first_attempt.value.request_sent is False  # type: ignore[attr-defined]
        assert first_attempt.value.outcome_unknown is False  # type: ignore[attr-defined]
        assert server.count("simulation_describe") == 1
        assert server.count("simulation_observe") == 0


def test_grpc_oversized_terminal_reply_is_bounded_and_recoverable() -> None:
    attempts = 0

    def handler(received: _Received) -> bytes:
        nonlocal attempts
        if received.op == "connect":
            return _connect_reply(services=())
        if received.op == "disconnect":
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        attempts += 1
        if attempts == 1:
            # Larger than the inline reply limit plus the fixed protobuf
            # allowance configured by Connection.
            return b"x" * (int(generated.CONNECT_LIMITS["max_inline_reply_bytes"]) + 512 * 1024)
        return _reply(received.message, error=ReplyError(
            "unsupported_adapter", "not on grpc", Execution.REJECTED,
        ))

    with _grpc_server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        with pytest.raises(URLabOutcomeUnknownError) as oversized:
            connection.execute(ticket)
        assert oversized.value.ticket is ticket
        assert oversized.value.request_sent is True
        assert "larger than max" in str(oversized.value)

        with pytest.raises(URLabRPCError) as recovered:
            connection.execute(ticket)
        assert recovered.value.code == "unsupported_adapter"
        assert server.payloads("simulation_describe") == [ticket.payload, ticket.payload]


def test_grpc_close_cancels_and_joins_response_reader() -> None:
    entered = threading.Event()
    release = threading.Event()

    def handler(received: _Received) -> bytes:
        if received.op == "connect":
            return _connect_reply(services=())
        if received.op == "disconnect":
            return _default_handler(received)
        entered.set()
        assert release.wait(1)
        assert isinstance(received.message, RequestEnvelope)
        return _reply(received.message, error=ReplyError(
            "unsupported_adapter", "not on grpc", Execution.REJECTED,
        ))

    with _grpc_server(handler) as server:
        connection = Connection(server.uri, timeout_ms=1000)
        connection.connect()
        ticket = connection.prepare("simulation_describe", {})
        errors: list[BaseException] = []

        def call() -> None:
            try:
                connection.execute(ticket)
            except BaseException as exc:
                errors.append(exc)

        caller = threading.Thread(target=call)
        caller.start()
        assert entered.wait(1)
        connection.close()
        caller.join(1)
        release.set()
        assert len(errors) == 1
        assert isinstance(errors[0], URLabOutcomeUnknownError)
        assert errors[0].ticket is ticket  # type: ignore[attr-defined]
        assert not any(
            thread.name == "URLabGrpcResponse" and thread.is_alive()
            for thread in threading.enumerate()
        )


@pytest.mark.parametrize("code", ["session_expired", "boot_mismatch"])
def test_session_loss_is_typed_and_poisons_the_connection(code: str) -> None:
    def handler(received: _Received) -> bytes:
        if received.op in {"connect", "disconnect"}:
            return _default_handler(received)
        assert isinstance(received.message, RequestEnvelope)
        return _reply(received.message, error=ReplyError(
            code, "session gone", Execution.UNKNOWN,
        ))

    with _server(handler) as server, Connection(server.uri) as connection:
        connection.connect()
        assert connection.session_lost is False
        ticket = connection.prepare("simulation_describe", {})
        with pytest.raises(URLabSessionLostError) as caught:
            connection.execute(ticket)
        assert caught.value.code == code
        assert caught.value.outcome_unknown is True
        assert connection.session_lost is True
        sent = server.count("simulation_describe")
        with pytest.raises(URLabSessionLostError):
            connection.prepare("simulation_describe", {})
        with pytest.raises(URLabSessionLostError):
            connection.execute(ticket)
        assert server.count("simulation_describe") == sent
