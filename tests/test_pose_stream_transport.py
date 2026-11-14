from __future__ import annotations

import multiprocessing as mp
import os
import struct
import threading
import time

import pytest

from urlab_client._exact_shm import ExactShmRegionAccess, ExactShmRegionOwner
from urlab_client.locked_latest_frame import (
    SEQLOCK_OFFSET,
    LockedLatestFrameReader,
    LockedLatestFrameWriter,
)
from urlab_client.pose_stream_codec import (
    decode_pose_frame,
    encode_pose_frame,
    pack_dynamic_visualization,
    validate_stream_identity,
)


def _header(sequence=1, source_time=True):
    value = {"producer_boot_id":"boot", "stream_id":"poses", "stream_generation":2, "source_revision":"rev", "sequence":sequence, "frame_id":sequence, "has_source_time":source_time, "clock_epoch":0}
    if source_time: value["source_time"] = sequence / 10
    return value


def test_exact_identity_and_frame_codec():
    identity = {"kind":"cartesian_pose", "schema_version":2, "producer_boot_id":"boot", "stream_id":"poses", "stream_generation":2, "source_revision":"rev", "payload_format":"dense_rh_m_wxyz_f64le_dynamic_mesh_v1"}
    assert validate_stream_identity(identity) == identity
    payload = struct.pack("<7d", 1,2,3,1,0,0,0)
    assert decode_pose_frame(encode_pose_frame(_header(), payload), expected_payload_bytes=56)["payload"] == payload
    visualization = pack_dynamic_visualization(
        deformables=[{"name":"flex", "positions_cm":[[0,0,0],[1,0,0],[0,1,0]]}],
        debug_meshes=[{"name":"contact", "rgba":[1,0,0,1], "positions_cm":[[0,0,0],[1,0,0],[0,1,0]], "triangles":[[0,1,2]]}],
    )
    decoded = decode_pose_frame(encode_pose_frame(_header(), payload, visualization))
    assert decoded["visualization"] == visualization
    with pytest.raises(ValueError, match="1024 UTF-8 bytes"):
        pack_dynamic_visualization(deformables=[{"name": "é" * 513,
            "positions_cm": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}])
    with pytest.raises(ValueError, match="source_time presence"):
        encode_pose_frame({**_header(source_time=False), "source_time": 1.0}, payload)


def test_dynamic_visualization_keeps_rh_centimetres_and_unit_normals():
    position = (12.0, 34.0, 56.0)
    normal = (0.6, 0.8, 0.0)
    visualization = pack_dynamic_visualization(deformables=[{
        "name": "flex", "positions_cm": [position, (0, 1, 0), (1, 0, 0)],
        "normals": [normal, (0, 0, 1), (0, 0, 1)],
    }])
    row = visualization["deformables"][0]
    assert struct.unpack_from("<3f", row["vertex_positions_cm"]) == position
    decoded_normal = struct.unpack_from("<3f", row["vertex_normals"])
    assert decoded_normal == pytest.approx(normal)
    assert sum(value * value for value in decoded_normal) == pytest.approx(1.0)
    payload = struct.pack("<7d", 1, 2, 3, 1, 0, 0, 0)
    round_trip = decode_pose_frame(encode_pose_frame(_header(), payload, visualization))
    assert round_trip["visualization"] == visualization


def _read_frames(region_args, descriptor, ready, done, result):
    access = ExactShmRegionAccess.open(*region_args)
    obj = access.open_live_object(descriptor)
    reader = LockedLatestFrameReader(obj, 4096)
    seen = []
    ready.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and (not done.is_set() or not seen):
        value = reader.read_latest()
        if value:
            frame = decode_pose_frame(value, expected_payload_bytes=56)
            scalar = struct.unpack("<d", frame["payload"][:8])[0]
            if scalar != frame["sequence"]: raise AssertionError("torn frame")
            seen.append(frame["sequence"])
        time.sleep(0.0005)
    result.put(seen); reader.close(); obj.close(); access.close()


@pytest.mark.skipif(os.name == "nt", reason="spawn helper coverage runs separately on Windows")
def test_concurrent_process_frames_are_never_torn(tmp_path):
    owner = ExactShmRegionOwner(str(tmp_path), "boot", 4096); obj = owner.create_live_object(4096)
    args = (owner.directory_path, owner.boot_id, owner.region_id, owner.region_generation, 4096)
    ready, done, result = mp.Event(), mp.Event(), mp.Queue()
    process = mp.Process(target=_read_frames, args=(args, obj.descriptor(), ready, done, result)); process.start(); assert ready.wait(5)
    writer = LockedLatestFrameWriter(obj, 4096)
    for sequence in range(1, 101):
        payload = struct.pack("<7d", sequence,2,3,1,0,0,0)
        writer.submit(encode_pose_frame(_header(sequence), payload)); time.sleep(0.0005)
    time.sleep(0.05); done.set(); process.join(5); writer.close()
    seen = result.get(timeout=1); obj.close(); owner.close()
    assert process.exitcode == 0 and seen and seen == sorted(set(seen))


def test_coalescing_stop_generation_and_malformed_bounds(tmp_path):
    owner = ExactShmRegionOwner(str(tmp_path), "boot", 128); obj = owner.create_live_object(128)
    writer = LockedLatestFrameWriter(obj, 128)
    with writer._io:
        writer.submit(b"old"); writer.submit(b"new")
    reader = LockedLatestFrameReader(obj, 128)
    deadline = time.monotonic() + 2; value = None
    while value != b"new" and time.monotonic() < deadline:
        value = reader.read_latest(timeout_ms=10)
    assert value == b"new"
    reader.close(); writer.close()
    with pytest.raises(RuntimeError, match="stopped"): writer.submit(b"later")
    access = ExactShmRegionAccess.open(owner.directory_path, owner.boot_id, owner.region_id, owner.region_generation, 128)
    stale_descriptor = obj.descriptor(); stale_descriptor["region_generation"] = owner.region_generation + 1
    with pytest.raises(Exception, match="stale"):
        access.open_live_object(stale_descriptor)
    fd = obj.duplicate_fd(); os.pwrite(fd, struct.pack("<I", 129), 32); os.close(fd)
    malformed = LockedLatestFrameReader(obj, 128)
    with pytest.raises(ValueError, match="bounds"): malformed.read_latest()
    malformed.close()

    pending_obj = owner.create_live_object(128)
    pending = LockedLatestFrameWriter(pending_obj, 128)
    with pending._io:
        pending.submit(b"discard-on-stop")
        started = time.monotonic()
        with pending._condition: pending._stop = True; pending._condition.notify_all()
    pending.close()
    assert time.monotonic() - started < 1
    assert LockedLatestFrameReader(pending_obj, 128).read_latest() is None
    access.close(); pending_obj.close(); obj.close(); owner.close()


def test_integer_source_time_is_encoded_as_float64():
    import msgpack

    from urlab_client.pose_stream_codec import decode_pose_frame, encode_pose_frame
    header = {"producer_boot_id": "boot", "stream_id": "stream", "stream_generation": 1,
              "source_revision": "rev", "sequence": 1, "frame_id": 0,
              "has_source_time": True, "source_time": 3, "clock_epoch": 0}
    encoded = encode_pose_frame(header, bytes(56))
    assert type(msgpack.unpackb(encoded, raw=False)["source_time"]) is float
    assert type(decode_pose_frame(encoded)["source_time"]) is float
    legacy = msgpack.packb({**header, "payload": bytes(56)}, use_bin_type=True)
    assert decode_pose_frame(legacy)["source_time"] == 3.0


def test_busy_readers_never_block_the_writer(tmp_path):
    capacity = 64 * 1024
    owner = ExactShmRegionOwner(str(tmp_path), "boot", capacity); obj = owner.create_live_object(capacity)
    writer = LockedLatestFrameWriter(obj, capacity)
    stop = threading.Event(); seen: list[list[int]] = []

    def spin() -> None:
        reader = LockedLatestFrameReader(obj, capacity); local = []
        while not stop.is_set():
            frame = reader.read_latest()
            if frame is not None:
                head, tail = struct.unpack_from("<Q", frame)[0], struct.unpack_from("<Q", frame, len(frame) - 8)[0]
                assert head == tail, "torn frame"
                local.append(head)
        seen.append(local); reader.close()

    threads = [threading.Thread(target=spin) for _ in range(4)]
    for thread in threads: thread.start()
    for index in range(1, 101):
        frame = bytearray(capacity); struct.pack_into("<Q", frame, 0, index); struct.pack_into("<Q", frame, capacity - 8, index)
        writer.submit(bytes(frame))
        deadline = time.monotonic() + 1
        while writer._sequence < index and time.monotonic() < deadline: time.sleep(0.0002)
    stop.set()
    for thread in threads: thread.join(5)
    assert writer._sequence == 100
    assert all(values == sorted(set(values)) for values in seen)
    writer.close(); obj.close(); owner.close()


def test_clear_publishes_no_frame_and_odd_seqlock_reads_as_busy(tmp_path):
    owner = ExactShmRegionOwner(str(tmp_path), "boot", 128); obj = owner.create_live_object(128)
    writer = LockedLatestFrameWriter(obj, 128); reader = LockedLatestFrameReader(obj, 128)
    writer.submit(b"frame")
    assert reader.read_latest(timeout_ms=1000) == b"frame"
    writer.clear()
    fd = obj.duplicate_fd()
    assert os.pread(fd, SEQLOCK_OFFSET, 0) == bytes(SEQLOCK_OFFSET)
    (lock,) = struct.unpack("<Q", os.pread(fd, 8, SEQLOCK_OFFSET))
    assert lock % 2 == 0
    assert LockedLatestFrameReader(obj, 128).read_latest() is None
    writer.submit(b"after")
    assert reader.read_latest(timeout_ms=1000) == b"after"
    os.pwrite(fd, struct.pack("<Q", lock + 3), SEQLOCK_OFFSET)
    assert LockedLatestFrameReader(obj, 128).read_latest() is None
    os.close(fd); reader.close(); writer.close(); obj.close(); owner.close()


def test_read_latest_timeout_waits_for_a_new_frame(tmp_path):
    owner = ExactShmRegionOwner(str(tmp_path), "boot", 128); obj = owner.create_live_object(128)
    writer = LockedLatestFrameWriter(obj, 128); reader = LockedLatestFrameReader(obj, 128)
    started = time.monotonic()
    assert reader.read_latest(timeout_ms=50) is None
    assert 0.045 <= time.monotonic() - started < 1.0
    timer = threading.Timer(0.05, writer.submit, args=(b"late",)); timer.start()
    assert reader.read_latest(timeout_ms=2000) == b"late"
    with pytest.raises(ValueError, match="timeout_ms"): reader.read_latest(timeout_ms=-1)
    with pytest.raises(ValueError, match="timeout_ms"): reader.read_latest(timeout_ms=0.5)
    timer.join(); reader.close(); writer.close(); obj.close(); owner.close()
