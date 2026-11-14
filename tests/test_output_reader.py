import struct
import time

import msgpack
import pytest

from urlab_client import (
    Connection,
    OutputReader,
    PoseStreamPublisher,
    StreamReopenRequired,
)


class _DescribedCameraConnection:
    selected_data = "network"
    closed = False

    def __init__(self, endpoint, topic, stream):
        self._result = {
            "stream": stream,
            "selected_delivery": {
                "kind": "zmq", "endpoint": endpoint, "topic": topic,
            },
        }
        self.prepared = []

    def prepare(self, op, body):
        self.prepared.append((op, body))
        return object()

    def execute(self, ticket, timeout_ms=None):
        return self._result


def _await(reader, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = reader.read_latest(timeout_ms=10)
        if value is not None: return value
    raise AssertionError("frame did not arrive")


@pytest.mark.parametrize("data", ["network", "shm"])
def test_real_producer_reader_selected_delivery_and_lifecycle(tmp_path, data):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    connection = Connection(publisher.service.command_uri, data=data)
    reader = OutputReader(connection)
    try:
        identity = publisher.commit_source("scene-a")
        connection.connect(); assert reader.open() == identity
        if data == "network": time.sleep(0.05)
        publisher.publish(struct.pack("<7d", 1,2,3,1,0,0,0), frame_id=8)
        frame = _await(reader)
        assert frame.frame_id == 8 and frame.payload == struct.pack("<7d", 1,2,3,1,0,0,0)

        publisher.commit_source("scene-b")
        publisher.publish(struct.pack("<7d", 4,5,6,1,0,0,0), frame_id=9)
        with pytest.raises(StreamReopenRequired): _await(reader)
        reader.close()
        assert reader.open()["source_revision"] == "scene-b"
    finally:
        reader.close(); connection.close(); publisher.close()


def test_reader_is_passive_and_thread_affine(tmp_path):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    connection = Connection(publisher.service.command_uri, data="network")
    reader = OutputReader(connection)
    try:
        assert connection.closed is False
        with pytest.raises(RuntimeError, match="not open"): reader.read_latest()
        publisher.commit_source("scene"); connection.connect(); reader.open()
        errors = []
        import threading
        # A direct helper avoids moving the ZMQ socket to the worker thread.
        def cross_thread():
            try: reader.read_latest()
            except RuntimeError as exc: errors.append(str(exc))
        thread = threading.Thread(target=cross_thread); thread.start(); thread.join()
        assert errors and "opening thread" in errors[0]
        connection.close()
        with pytest.raises(RuntimeError, match="disconnected"):
            reader.read_latest()
    finally:
        reader.close(); connection.close(); publisher.close()


def test_camera_reader_uses_exact_advertised_zmq_delivery_and_requires_reopen():
    zmq = pytest.importorskip("zmq")
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    topic = b"camera/exact-topic"
    identity = {
        "kind": "camera_frame", "schema_version": 1,
        "producer_boot_id": "boot-a", "stream_id": "camera-hero",
        "stream_generation": 3, "source_revision": "scene-a",
        "camera_name": "hero", "camera_configuration_revision": 5,
        "encoding": "rgba8", "width": 2, "height": 1, "stride_bytes": 8,
    }
    connection = _DescribedCameraConnection(
        f"tcp://127.0.0.1:{port}", topic, identity
    )
    reader = OutputReader(connection)  # type: ignore[arg-type]

    def encoded(sequence=1, source_revision="scene-a"):
        return msgpack.packb({
            "producer_boot_id": "boot-a", "stream_id": "camera-hero",
            "stream_generation": 3, "source_revision": source_revision,
            "sequence": sequence, "camera_name": "hero",
            "scene_revision": source_revision, "frame_id": 9, "clock_epoch": 2,
            "has_source_time": True, "source_time": 1.25,
            "acquisition_unix_time": 12.5, "encoding": "rgba8",
            "width": 2, "height": 1, "stride_bytes": 8,
            "camera_configuration_revision": 5, "capture_serial": sequence,
            "pixels": bytes(range(8)),
        }, use_bin_type=True)

    try:
        assert reader.open_camera("hero") == identity
        assert connection.prepared == [("camera_stream_describe", {"camera_name": "hero"})]
        time.sleep(0.05)  # let the exact subscription reach the publisher
        publisher.send_multipart([topic, encoded()])
        frame = _await(reader)
        assert frame.camera_name == "hero"
        assert frame.pixels == bytes(range(8))
        assert frame.scene_revision == "scene-a"

        publisher.send_multipart([topic, encoded(2, "scene-b")])
        with pytest.raises(StreamReopenRequired, match="explicitly reopen"):
            _await(reader)
    finally:
        reader.close()
        publisher.close(0)
        context.term()


def test_fresh_shm_reader_after_scene_change_waits_instead_of_reopen_loop(tmp_path):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    connection = Connection(publisher.service.command_uri, data="shm")
    reader = OutputReader(connection)
    try:
        publisher.commit_source("scene-a"); connection.connect()
        publisher.publish(struct.pack("<7d", 1,2,3,1,0,0,0), frame_id=1)
        identity = publisher.commit_source("scene-b")
        for _ in range(5):
            assert reader.open() == identity
            assert reader.read_latest(timeout_ms=20) is None
            reader.close()
        reader.open()
        publisher.publish(struct.pack("<7d", 4,5,6,1,0,0,0), frame_id=2)
        frame = _await(reader)
        assert (frame.stream_generation, frame.frame_id) == (identity["stream_generation"], 2)
    finally:
        reader.close(); connection.close(); publisher.close()


def test_late_zmq_reader_receives_idle_latest_frame_but_not_a_stale_generation(tmp_path):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    connection = Connection(publisher.service.command_uri, data="network")
    reader = OutputReader(connection)
    try:
        publisher.commit_source("scene-a"); connection.connect()
        publisher.publish(struct.pack("<7d", 1,2,3,1,0,0,0), frame_id=1)
        time.sleep(0.05)
        reader.open()
        frame = reader.read_latest(timeout_ms=2500)
        assert frame is not None and frame.frame_id == 1
        assert reader.last_frame == frame
        assert reader.read_latest(timeout_ms=1200) is None
        reader.close()

        publisher.commit_source("scene-b"); reader.open()
        assert reader.read_latest(timeout_ms=1500) is None
    finally:
        reader.close(); connection.close(); publisher.close()


def test_shm_read_latest_honours_timeout(tmp_path):
    import threading
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    connection = Connection(publisher.service.command_uri, data="shm")
    reader = OutputReader(connection)
    try:
        publisher.commit_source("scene"); connection.connect(); reader.open()
        with pytest.raises(ValueError, match="timeout_ms"): reader.read_latest(timeout_ms=-1)
        started = time.monotonic()
        assert reader.read_latest(timeout_ms=200) is None
        assert time.monotonic() - started >= 0.19
        timer = threading.Timer(0.1, lambda: publisher.publish(
            struct.pack("<7d", 1,2,3,1,0,0,0), frame_id=5))
        timer.start()
        try:
            frame = reader.read_latest(timeout_ms=3000)
        finally:
            timer.join()
        assert frame is not None and frame.frame_id == 5
    finally:
        reader.close(); connection.close(); publisher.close()


def test_shm_reader_detects_retired_producer_object(tmp_path):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    connection = Connection(publisher.service.command_uri, data="shm")
    reader = OutputReader(connection)
    try:
        publisher.commit_source("scene"); connection.connect(); reader.open()
        publisher.live_object.close()
        with pytest.raises(StreamReopenRequired, match="retired"):
            reader.read_latest(timeout_ms=600)
    finally:
        reader.close(); connection.close(); publisher.close()


def test_reader_skips_older_generation_and_wraps_decode_errors():
    zmq = pytest.importorskip("zmq")
    from urlab_client.output_reader import OutputReaderError
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    topic = b"camera/exact-topic"
    identity = {
        "kind": "camera_frame", "schema_version": 1,
        "producer_boot_id": "boot-a", "stream_id": "camera-hero",
        "stream_generation": 3, "source_revision": "scene-a",
        "camera_name": "hero", "camera_configuration_revision": 5,
        "encoding": "rgba8", "width": 2, "height": 1, "stride_bytes": 8,
    }
    connection = _DescribedCameraConnection(f"tcp://127.0.0.1:{port}", topic, identity)
    reader = OutputReader(connection)  # type: ignore[arg-type]

    def encoded(generation, sequence, revision):
        return msgpack.packb({
            "producer_boot_id": "boot-a", "stream_id": "camera-hero",
            "stream_generation": generation, "source_revision": revision,
            "sequence": sequence, "camera_name": "hero",
            "scene_revision": revision, "frame_id": 9, "clock_epoch": 2,
            "has_source_time": True, "source_time": 1,
            "acquisition_unix_time": 12.5, "encoding": "rgba8",
            "width": 2, "height": 1, "stride_bytes": 8,
            "camera_configuration_revision": 5, "capture_serial": sequence,
            "pixels": bytes(range(8)),
        }, use_bin_type=True)

    try:
        reader.open_camera("hero"); time.sleep(0.05)
        publisher.send_multipart([topic, encoded(2, 7, "scene-old")])
        assert reader.read_latest(timeout_ms=200) is None
        publisher.send_multipart([topic, encoded(3, 1, "scene-a")])
        frame = _await(reader)
        assert frame.sequence == 1
        publisher.send_multipart([topic, b"\xc1"])
        with pytest.raises(OutputReaderError, match="undecodable"):
            _await(reader)
    finally:
        reader.close(); publisher.close(0); context.term()


@pytest.mark.parametrize("data", ["network", "shm"])
def test_multiple_readers_each_receive_the_latest_frame(tmp_path, data):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    connection = Connection(publisher.service.command_uri, data=data)
    readers = [OutputReader(connection) for _ in range(3)]
    try:
        publisher.commit_source("scene"); connection.connect()
        for reader in readers: reader.open()
        if data == "network": time.sleep(0.05)
        publisher.publish(struct.pack("<7d", 1,2,3,1,0,0,0), frame_id=3)
        frames = [reader.read_latest(timeout_ms=2500) for reader in readers]
        assert [frame.frame_id for frame in frames] == [3, 3, 3]
        assert all(reader.read_latest() is None for reader in readers)
    finally:
        for reader in readers: reader.close()
        connection.close(); publisher.close()
