"""Strict validation of the current shared camera frame metadata header."""

import time

import pytest

from urlab_client.transports import CAMERA_META_MAGIC, CAMERA_META_STRUCT_V2, parse_camera_frame


def _frame(frame_id=42, width=2, height=2):
    pixels = bytes(width * height * 4)
    header = CAMERA_META_STRUCT_V2.pack(
        CAMERA_META_MAGIC, 2, frame_id, 3.25, width, height, 1700000000.5
    )
    return header + pixels, pixels


def test_valid_v2_frame_decodes_metadata():
    payload, pixels = _frame()
    assert parse_camera_frame(payload) == (pixels, 42, 3.25, 1700000000.5)


def test_missing_magic_is_rejected():
    with pytest.raises(ValueError, match="magic"):
        parse_camera_frame(b"bare pixels")


def test_unknown_version_is_not_treated_as_legacy_pixels():
    payload, _ = _frame()
    payload = bytearray(payload)
    payload[4:8] = (999).to_bytes(4, "little")

    with pytest.raises(ValueError, match="unsupported.*version 999"):
        parse_camera_frame(payload)


def test_version_one_is_rejected():
    payload, _ = _frame()
    payload = bytearray(payload)
    payload[4:8] = (1).to_bytes(4, "little")

    with pytest.raises(ValueError, match="unsupported.*version 1"):
        parse_camera_frame(payload)


@pytest.mark.parametrize("size", [4, 39])
def test_versioned_frame_must_contain_the_complete_header(size):
    payload, _ = _frame()
    with pytest.raises(ValueError, match="truncated"):
        parse_camera_frame(payload[:size])


def test_versioned_frame_rejects_inconsistent_pixel_length():
    payload, _ = _frame()
    with pytest.raises(ValueError, match="expected 16"):
        parse_camera_frame(payload[:-1])


@pytest.mark.parametrize("offset", [24, 28])
def test_versioned_frame_rejects_zero_dimensions(offset):
    payload, _ = _frame()
    payload = bytearray(payload)
    payload[offset : offset + 4] = (0).to_bytes(4, "little")

    with pytest.raises(ValueError, match="zero dimensions"):
        parse_camera_frame(payload)


def test_versioned_frame_rejects_nonfinite_timestamp():
    import struct

    payload, _ = _frame()
    payload = bytearray(payload)
    payload[16:24] = struct.pack("<d", float("nan"))

    with pytest.raises(ValueError, match="non-finite"):
        parse_camera_frame(payload)


def test_zmq_drops_bad_frame_and_delivers_next_frame_without_reconnect(caplog):
    zmq = pytest.importorskip("zmq")
    from urlab_client.transports.zmq import ZmqTransport

    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.linger = 0
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    transport = ZmqTransport(address="tcp://127.0.0.1")
    received = []
    try:
        transport.start_camera_stream(
            "arm0", "head", f"tcp://127.0.0.1:{port}", "camera/head",
            lambda *frame: received.append(frame),
        )
        bad, _ = _frame()
        bad = bytearray(bad)
        bad[4:8] = (999).to_bytes(4, "little")
        good, pixels = _frame(frame_id=43)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not any(
            "dropping malformed camera frame" in record.message
            for record in caplog.records
        ):
            pub.send_multipart([b"camera/head", bytes(bad)])
            time.sleep(0.01)
        assert any("dropping malformed camera frame" in record.message for record in caplog.records)
        pub.send_multipart([b"camera/head", good])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not received:
            time.sleep(0.01)
        assert received == [(pixels, 43, 3.25, 1700000000.5)]
        assert not any("stream error" in record.message for record in caplog.records)
    finally:
        transport.close()
        pub.close(0)
        ctx.term()
