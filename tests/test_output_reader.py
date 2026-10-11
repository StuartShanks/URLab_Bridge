import struct
import time

import msgpack
import pytest

from urlab_client import Connection, OutputReader, PoseStreamPublisher, StreamReopenRequired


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
