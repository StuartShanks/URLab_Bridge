import msgpack
import pytest

from urlab_client.camera_stream_codec import (
    decode_camera_frame,
    validate_camera_stream_identity,
)


def descriptor():
    return {"kind":"camera_frame", "schema_version":1, "producer_boot_id":"boot",
            "stream_id":"camera-hero", "stream_generation":2, "source_revision":"scene",
            "camera_name":"hero", "camera_configuration_revision":4, "encoding":"rgba8",
            "width":2, "height":1, "stride_bytes":8}


def frame():
    return {"producer_boot_id":"boot", "stream_id":"camera-hero", "stream_generation":2,
            "source_revision":"scene", "sequence":3, "camera_name":"hero",
            "scene_revision":"scene", "frame_id":9, "clock_epoch":1,
            "has_source_time":True, "source_time":1.25, "acquisition_unix_time":12.5,
            "encoding":"rgba8", "width":2, "height":1, "stride_bytes":8,
            "camera_configuration_revision":4, "capture_serial":7,
            "pixels":bytes(range(8))}


def test_descriptor_and_frame_are_exact_and_bounded():
    assert validate_camera_stream_identity(descriptor()) == descriptor()
    encoded = msgpack.packb(frame(), use_bin_type=True)
    assert decode_camera_frame(encoded, max_pixel_bytes=8) == frame()
    with pytest.raises(ValueError, match="decode bound"):
        decode_camera_frame(encoded, max_pixel_bytes=7)


def test_rejects_noncanonical_layout_and_optional_time_mismatch():
    bad = frame(); bad["stride_bytes"] = 9
    with pytest.raises(ValueError, match="canonical"):
        decode_camera_frame(msgpack.packb(bad, use_bin_type=True))
    bad = frame(); bad["has_source_time"] = False
    with pytest.raises(ValueError, match="presence"):
        decode_camera_frame(msgpack.packb(bad, use_bin_type=True))


@pytest.mark.parametrize(
    ("encoding", "stride", "pixels"),
    [
        ("rgba8", 8, bytes(range(8))),
        ("depth_f32le", 8, bytes(range(8))),
        ("seg_i32x2le", 16, bytes(range(16))),
    ],
)
def test_canonical_pixel_encodings_have_exact_lengths(encoding, stride, pixels):
    value = frame()
    value.update(encoding=encoding, stride_bytes=stride, pixels=pixels)
    decoded = decode_camera_frame(
        msgpack.packb(value, use_bin_type=True), max_pixel_bytes=len(pixels)
    )
    assert decoded["encoding"] == encoding
    assert decoded["pixels"] == pixels

    value["pixels"] = pixels[:-1]
    with pytest.raises(ValueError, match="image layout"):
        decode_camera_frame(msgpack.packb(value, use_bin_type=True))
