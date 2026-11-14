from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path

import msgpack
import pytest

from urlab_client._wire.request_envelope import (
    ConnectReply,
    ConnectRequest,
    DisconnectReply,
    DisconnectRequest,
    Execution,
    MAX_SIGNED_64,
    NetworkDataNegotiation,
    ProtocolError,
    ReplyEnvelope,
    ReplyError,
    ReplyKind,
    RequestEnvelope,
    RequestEnvelopeError,
    ShmDataNegotiation,
    WireLimits,
    WireMap,
    canonical_request_bytes,
    canonical_request_digest,
    canonical_request_hexdigest,
    decode_connect_request,
    decode_connect_reply,
    decode_disconnect_reply,
    decode_disconnect_request,
    decode_protocol_error,
    decode_reply,
    decode_request,
    decode_value,
    encode_connect_request,
    encode_connect_reply,
    encode_disconnect_reply,
    encode_disconnect_request,
    encode_protocol_error,
    encode_reply,
    encode_request,
    encode_value,
)


@pytest.mark.parametrize("policy", ["network", "auto", "shm"])
def test_connect_request_carries_one_exact_data_policy(policy: str) -> None:
    request = ConnectRequest(2, policy)
    assert decode_connect_request(encode_connect_request(request)) == request


def test_connect_reply_round_trips_exact_tagged_data_negotiation() -> None:
    for negotiation in (
        NetworkDataNegotiation(),
        ShmDataNegotiation(
            "shm", "region", 3, "/dev/shm/urlab", "chl-" + "a" * 32 + ".bin",
            32, 30.0,
        ),
    ):
        reply = ConnectReply(
            2, "instance", "boot", "session", "2", (), ("data",), (),
            ("network", "shm"), negotiation, WireMap(()),
        )
        assert decode_connect_reply(encode_connect_reply(reply)) == reply


BRIDGE_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = BRIDGE_ROOT / "wire" / "request_envelope_vectors.json"
SOURCE_FIXTURE_PATH = BRIDGE_ROOT.parent / "UnrealRoboticsLab" / "wire" / FIXTURE_PATH.name


@pytest.fixture(scope="module")
def vectors() -> dict[str, object]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_shared_fixture_is_byte_identical() -> None:
    if not SOURCE_FIXTURE_PATH.is_file():
        pytest.skip("needs the UnrealRoboticsLab checkout beside URLab_Bridge")
    assert FIXTURE_PATH.read_bytes() == SOURCE_FIXTURE_PATH.read_bytes()


def test_valid_shared_vectors(vectors: dict[str, object]) -> None:
    for vector in vectors["valid"]:  # type: ignore[index]
        envelope = decode_request(bytes.fromhex(vector["msgpack_hex"]))
        assert canonical_request_bytes(envelope.op, envelope.body).hex() == vector["canonical_hex"]
        assert canonical_request_hexdigest(envelope.op, envelope.body) == vector["sha256"]
        assert canonical_request_digest(envelope.op, envelope.body).hex() == vector["sha256"]

        if vector["name"] == "all_types_order_a":
            assert envelope.body["a\x00x"] == 3
            assert envelope.body["a\x00y"] == 4
            assert envelope.body["text"] == "nul\x00tail"


def test_invalid_shared_vectors(vectors: dict[str, object]) -> None:
    for vector in vectors["invalid"]:  # type: ignore[index]
        limits = WireLimits(**vector.get("limits", {}))
        with pytest.raises(RequestEnvelopeError) as caught:
            decode_request(bytes.fromhex(vector["msgpack_hex"]), limits)
        assert caught.value.code == vector["error_code"], vector["name"]


def _request(**overrides: object) -> bytes:
    request: dict[str, object] = {
        "protocol_version": 2,
        "boot_id": "boot-A",
        "session_id": "session-A",
        "request_id": 1,
        "op": "render_frame",
        "body": {},
    }
    request.update(overrides)
    return msgpack.packb(request, use_bin_type=True)


@pytest.mark.parametrize("request_id", [True, 1.0, 0, -1, MAX_SIGNED_64 + 1])
def test_request_id_requires_positive_signed_64_integer(request_id: object) -> None:
    with pytest.raises(RequestEnvelopeError):
        decode_request(_request(request_id=request_id))


@pytest.mark.parametrize("version", [True, 2.0, 1, 3])
def test_protocol_version_is_integer_two(version: object) -> None:
    with pytest.raises(RequestEnvelopeError):
        decode_request(_request(protocol_version=version))


def test_exact_envelope_keys_are_required() -> None:
    with pytest.raises(RequestEnvelopeError, match="exactly") as extra:
        decode_request(_request(extra=True))
    assert extra.value.code == "envelope_keys"

    missing = msgpack.packb(
        {"protocol_version": 2, "boot_id": "b", "session_id": "s", "request_id": 1, "op": "x"},
        use_bin_type=True,
    )
    with pytest.raises(RequestEnvelopeError) as caught:
        decode_request(missing)
    assert caught.value.code == "envelope_keys"


def test_decoder_preserves_owned_types_and_embedded_nul() -> None:
    packed = bytearray(_request(body={"binary": b"\x00\xff", "integer": 7, "text": "a\x00b"}))
    envelope = decode_request(packed)
    packed[:] = b"\x00" * len(packed)

    assert envelope.body["binary"] == b"\x00\xff"
    assert type(envelope.body["integer"]) is int
    assert envelope.body["text"] == "a\x00b"
    with pytest.raises(FrozenInstanceError):
        envelope.request_id = 2  # type: ignore[misc]


def test_identifier_byte_and_control_limits() -> None:
    assert decode_request(_request(boot_id="é" * 128)).boot_id == "é" * 128
    for value in ("", "x" * 257, "has\x00nul", "has\u0085control"):
        with pytest.raises(RequestEnvelopeError) as caught:
            decode_request(_request(session_id=value))
        assert caught.value.code == "envelope_field_value"


def test_input_limit_and_truncation_are_explicit() -> None:
    with pytest.raises(RequestEnvelopeError) as too_large:
        decode_request(b"\xc0\x00", WireLimits(max_input_bytes=1))
    assert too_large.value.code == "input_too_large"

    with pytest.raises(RequestEnvelopeError) as truncated:
        decode_request(b"\xdb\x00\x00\x00\x05x")
    assert truncated.value.code == "truncated"


def test_shaped_memoryview_uses_byte_count_before_copy() -> None:
    shaped = memoryview(bytearray(100)).cast("B", shape=(1, 100))
    assert len(shaped) == 1
    assert shaped.nbytes == 100

    with pytest.raises(RequestEnvelopeError) as input_error:
        decode_request(shaped, WireLimits(max_input_bytes=50))
    assert input_error.value.code == "input_too_large"

    with pytest.raises(RequestEnvelopeError) as canonical_error:
        canonical_request_bytes(
            "render_frame",
            {"x": shaped},
            WireLimits(max_output_bytes=50),
        )
    assert canonical_error.value.code == "output_too_large"


def test_programmatic_canonicalization_revalidates_duplicates_and_types() -> None:
    duplicate = WireMap((("x", 1), ("x", 2)))
    with pytest.raises(RequestEnvelopeError) as caught:
        canonical_request_bytes("render_frame", duplicate)
    assert caught.value.code == "duplicate_key"

    with pytest.raises(RequestEnvelopeError) as non_string:
        canonical_request_bytes("render_frame", WireMap(((1, 2),)))  # type: ignore[arg-type]
    assert non_string.value.code == "non_string_map_key"

    with pytest.raises(RequestEnvelopeError) as surrogate:
        canonical_request_bytes("render_frame", {"\ud800": 1})
    assert surrogate.value.code == "invalid_utf8"


def test_programmatic_canonicalization_is_bounded_before_deep_walk() -> None:
    value: object = None
    for _ in range(65):
        value = [value]
    with pytest.raises(RequestEnvelopeError) as depth:
        canonical_request_bytes("render_frame", {"x": value})
    assert depth.value.code == "depth_limit"

    with pytest.raises(RequestEnvelopeError) as items:
        canonical_request_bytes(
            "render_frame",
            {"x": [None] * 5},
            WireLimits(max_container_items=4),
        )
    assert items.value.code == "container_limit"

    with pytest.raises(RequestEnvelopeError) as output:
        canonical_request_bytes(
            "render_frame",
            {"x": "some text"},
            WireLimits(max_output_bytes=20),
        )
    assert output.value.code == "output_too_large"

    with pytest.raises(RequestEnvelopeError) as binary:
        canonical_request_bytes(
            "render_frame",
            {"x": bytearray(21)},
            WireLimits(max_output_bytes=20),
        )
    assert binary.value.code == "output_too_large"


def test_int_float_bool_and_binary_have_distinct_canonical_bytes() -> None:
    values = [1, 1.0, True, b"1", "1", None]
    encoded = [canonical_request_bytes("x", {"v": value}) for value in values]
    assert len(set(encoded)) == len(values)


def test_map_order_and_legal_integer_width_do_not_change_digest(vectors: dict[str, object]) -> None:
    valid = vectors["valid"]  # type: ignore[index]
    first = valid[1]
    second = valid[2]
    assert first["sha256"] == "29b60aab674b506e0d8c1cd01b6778a4391048dd91a83181f6e219040adbc4b5"
    assert first["sha256"] == second["sha256"]
    assert first["canonical_hex"] == second["canonical_hex"]


def test_shared_message_vectors_round_trip_exactly(vectors: dict[str, object]) -> None:
    messages = vectors["messages"]
    assert isinstance(messages, dict)

    connect = bytes.fromhex(messages["connect_request"])
    assert decode_connect_request(connect) == ConnectRequest(2, "network")
    assert encode_connect_request() == connect

    connect_reply_bytes = bytes.fromhex(messages["connect_reply"])
    connect_reply = decode_connect_reply(connect_reply_bytes)
    assert connect_reply.services == ("simulation",)
    assert connect_reply.permissions == ("camera_rpc",)
    assert encode_connect_reply(connect_reply) == connect_reply_bytes

    disconnect = bytes.fromhex(messages["disconnect_request"])
    disconnect_request = decode_disconnect_request(disconnect)
    assert disconnect_request == DisconnectRequest(2, "boot-1", "session-1")
    assert encode_disconnect_request(disconnect_request) == disconnect

    disconnected = bytes.fromhex(messages["disconnect_reply"])
    disconnect_reply = decode_disconnect_reply(disconnected)
    assert disconnect_reply == DisconnectReply(2, "boot-1", "session-1", True)
    assert encode_disconnect_reply(disconnect_reply) == disconnected

    request_bytes = bytes.fromhex(messages["request"])
    request = decode_request(request_bytes)
    assert request == RequestEnvelope(2, "boot-1", "session-1", 7, "simulation_observe", WireMap(()))
    assert encode_request(request) == request_bytes

    for name, kind in (
        ("result_reply", ReplyKind.RESULT),
        ("pending_reply", ReplyKind.PENDING),
        ("error_reply", ReplyKind.ERROR),
    ):
        packed = bytes.fromhex(messages[name])
        reply = decode_reply(packed)
        assert reply.kind is kind
        assert encode_reply(reply) == packed

    protocol_bytes = bytes.fromhex(messages["protocol_error"])
    protocol_error = decode_protocol_error(protocol_bytes)
    assert protocol_error == ProtocolError("bad_request", "invalid envelope")
    assert encode_protocol_error(protocol_error) == protocol_bytes

    value_bytes = bytes.fromhex(messages["value"])
    value = decode_value(value_bytes)
    assert isinstance(value, WireMap)
    assert value["nul\x00key"] == "suffix\x00value"
    assert value["binary"] == b"\x00\xff"
    assert type(value["integer"]) is int
    assert type(value["float"]) is float
    assert encode_value(value) == value_bytes


def test_reply_codec_enforces_exact_outcome_and_transactional_types() -> None:
    base = ReplyEnvelope(
        2,
        "boot",
        "session",
        1,
        "simulation_observe",
        ReplyKind.ERROR,
        error=ReplyError("not_ready", "model absent", Execution.TERMINAL),
    )
    assert decode_reply(encode_reply(base)) == base

    with pytest.raises(RequestEnvelopeError) as empty_message:
        encode_reply(
            ReplyEnvelope(
                2,
                "boot",
                "session",
                1,
                "simulation_observe",
                ReplyKind.ERROR,
                error=ReplyError("not_ready", "", Execution.TERMINAL),
            )
        )
    assert empty_message.value.code == "envelope_field_value"

    malformed = msgpack.packb(
        {
            "protocol_version": 2,
            "boot_id": "boot",
            "session_id": "session",
            "request_id": 1,
            "op": "simulation_observe",
            "pending": {},
            "result": {},
        },
        use_bin_type=True,
    )
    with pytest.raises(RequestEnvelopeError) as multiple:
        decode_reply(malformed)
    assert multiple.value.code == "envelope_keys"


def test_lifecycle_and_reply_decoders_reject_controls_and_trailing_values() -> None:
    with pytest.raises(RequestEnvelopeError):
        decode_connect_request(msgpack.packb(
            {"op": "connect", "protocol_version": 2, "data_policy": "network", "x": 1}
        ))
    with pytest.raises(RequestEnvelopeError):
        decode_disconnect_request(encode_connect_request())

    valid = ReplyEnvelope(
        2,
        "boot",
        "session",
        1,
        "simulation_describe",
        ReplyKind.PENDING,
    )
    with pytest.raises(RequestEnvelopeError) as trailing:
        decode_reply(encode_reply(valid) + b"\xc0")
    assert trailing.value.code == "trailing_data"
