from __future__ import annotations

import multiprocessing as mp
import os, struct, time

import pytest

from urlab_client.locked_latest_frame import HEADER_BYTES, LockedLatestFrameReader, LockedLatestFrameWriter, _local_lock
from urlab_client.pose_stream_codec import decode_pose_frame, encode_pose_frame, pack_dynamic_visualization, validate_stream_identity
from urlab_client._exact_shm import ExactShmRegionAccess, ExactShmRegionOwner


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
    lock = _local_lock(writer.path); lock.acquire()
    try: writer.submit(b"old"); writer.submit(b"new")
    finally: lock.release()
    reader = LockedLatestFrameReader(obj, 128)
    deadline = time.monotonic() + 2; value = None
    while value is None and time.monotonic() < deadline:
        try: value = reader.read_latest()
        except ValueError: pass
        time.sleep(0.001)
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

    blocked_obj = owner.create_live_object(128)
    blocked = LockedLatestFrameWriter(blocked_obj, 128)
    blocked_lock = _local_lock(blocked.path); blocked_lock.acquire()
    blocked.submit(b"discard-on-stop")
    started = time.monotonic()
    blocked.close()
    blocked_lock.release()
    assert time.monotonic() - started < 1
    access.close(); blocked_obj.close(); obj.close(); owner.close()
