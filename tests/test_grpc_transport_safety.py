"""Safety properties of the dm_env gRPC request/reply wrapper.

These tests use generated messages and a fake response iterator; they do not
open a listener or depend on gRPC transport behaviour.
"""

from __future__ import annotations

import queue
import time

import msgpack
import pytest

pytest.importorskip("grpc")
status_pb2 = pytest.importorskip("google.rpc.status_pb2")

from urlab_client.errors import URLabRPCError
from urlab_client.transports._dmenv import dm_env_rpc_pb2, urlab_dm_env_rpc_pb2
from urlab_client.transports.grpc import GrpcTransport


class _RecordingQueue(queue.Queue):
    def __init__(self):
        super().__init__()
        self.sent = []

    def put(self, item, block=True, timeout=None):
        self.sent.append(item)
        return super().put(item, block, timeout)


class _Responses:
    def __init__(self, *items):
        self._items = iter(items)

    def __next__(self):
        item = next(self._items)
        if isinstance(item, BaseException):
            raise item
        return item


class _SlowResponse:
    def __next__(self):
        time.sleep(0.05)
        return _reply()


def _reply(*, sequence_id: int = 1, payload=None, status=None):
    packet = urlab_dm_env_rpc_pb2.UrlabPacket(
        op="capture", sequence_id=sequence_id,
        payload=msgpack.packb({"op": "capture_ok"} if payload is None else payload,
                              use_bin_type=True),
    )
    if status is not None:
        packet.status.CopyFrom(status)
    env = dm_env_rpc_pb2.EnvironmentResponse()
    env.extension.Pack(packet)
    return env


def _transport(*responses):
    transport = GrpcTransport(recv_timeout_ms=100)
    # Bypass connection setup: rpc() only needs a live-looking channel, response
    # iterator, and request queue for these protocol-level tests.
    transport._channel = object()
    transport._resp_iter = _Responses(*responses)
    transport._req_q = _RecordingQueue()
    return transport


def test_lost_reply_after_execution_is_not_resent():
    transport = _transport(RuntimeError("server lost reply after executing request"))
    sent = transport._req_q
    try:
        with pytest.raises(ConnectionError, match="unknown outcome.*not retried"):
            transport.rpc({"op": "commit_scene", "scene": "new"})
        assert len(sent.sent) == 2  # the request plus stream-close sentinel
        request = sent.sent[0]
        packet = urlab_dm_env_rpc_pb2.UrlabPacket()
        assert request.extension.Unpack(packet)
        assert packet.op == "commit_scene"
    finally:
        transport.close()


def test_timeout_after_send_reports_unknown_outcome_without_replay():
    transport = _transport()
    transport._resp_iter = _SlowResponse()
    transport._recv_timeout_ms = 1
    sent = transport._req_q
    try:
        with pytest.raises(TimeoutError, match="unknown outcome.*may have executed"):
            transport.rpc({"op": "commit_scene"})
        assert len(sent.sent) == 2  # request plus close; no second request
    finally:
        transport.close()


def test_next_explicit_request_reconnects_after_a_broken_stream():
    transport = _transport(RuntimeError("lost reply"))
    try:
        with pytest.raises(ConnectionError):
            transport.rpc({"op": "capture"})

        reconnects = []
        def reconnect():
            reconnects.append(True)
            transport._channel = object()
            transport._resp_iter = _Responses(_reply(sequence_id=2))
        transport._ensure_stream = reconnect

        assert transport.rpc({"op": "capture"}) == {"op": "capture_ok"}
        assert reconnects == [True]
    finally:
        transport.close()


def test_outer_environment_error_is_reported_before_packet_decode():
    env = dm_env_rpc_pb2.EnvironmentResponse()
    env.error.CopyFrom(status_pb2.Status(code=7, message="permission denied"))
    transport = _transport(env)
    sent = transport._req_q
    try:
        with pytest.raises(URLabRPCError, match="permission denied") as exc:
            transport.rpc({"op": "capture"})
        assert exc.value.code == "grpc_status_7"
        assert sent.sent[-1] is None  # no correlation ID: do not reuse stream
    finally:
        transport.close()


def test_packet_status_is_reported_before_payload_decode():
    transport = _transport(_reply(payload=b"not-msgpack", status=status_pb2.Status(
        code=3, message="invalid capture request"
    )))
    try:
        with pytest.raises(URLabRPCError, match="invalid capture request") as exc:
            transport.rpc({"op": "capture"})
        assert exc.value.code == "grpc_status_3"
    finally:
        transport.close()


def test_stale_packet_error_is_rejected_before_its_status_is_reported():
    transport = _transport(_reply(sequence_id=99, status=status_pb2.Status(
        code=3, message="error for an earlier request"
    )))
    try:
        with pytest.raises(ConnectionError, match="unknown outcome.*not retried"):
            transport.rpc({"op": "capture"})
    finally:
        transport.close()


@pytest.mark.parametrize("reply_sequence", [0, 99], ids=["zero", "late"])
def test_zero_or_late_reply_sequence_is_rejected(reply_sequence):
    transport = _transport(_reply(sequence_id=reply_sequence))
    try:
        with pytest.raises(ConnectionError, match="unknown outcome.*not retried"):
            transport.rpc({"op": "capture"})
    finally:
        transport.close()
