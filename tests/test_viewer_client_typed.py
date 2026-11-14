from types import SimpleNamespace

import pytest

from urlab_client.interaction import (
    InteractionGrant,
    InteractionSourceIdentity,
    InteractionWrench,
)
from urlab_client.viewer_client import ViewerClient


class FakeConnection:
    def __init__(self, service=True):
        self.closed = False
        self.metadata = SimpleNamespace(boot_id="boot", session_id="session", services=(("viewer", "data") if service else ("data",)))
        self.calls = []
    def rpc(self, op, body):
        self.calls.append((op, dict(body)))
        if op == "viewer_owner_attach": return {"owner": {"generation": 2, "token": "secret"}, "status": {}}
        if op == "viewer_source_install": return {"committed": True, "scene_revision": "rev", "scene_generation": 1}
        if op == "viewer_interaction_submit": return {"status":"applied", "frame_id":9,
            "clock_epoch":4, "has_source_time":True, "source_time":1.25}
        return {"ok": True}


class FakeData:
    def __init__(self, connection):
        self.connection = connection; self.limits = SimpleNamespace(max_chunk_bytes=3)
        self.payloads = []; self.released = []
    def begin_bytes(self, value):
        item = SimpleNamespace(blob_id=f"b{len(self.payloads)}", sha256="a"*64, max_chunk_bytes=3)
        self.payloads.append([item, bytearray(len(value))]); return item
    def write(self, item, offset, value): self.payloads[int(item.blob_id[1:])][1][offset:offset+len(value)] = value; return {}
    def commit(self, item): return item
    def release(self, item): self.released.append(item.blob_id); return {"released": True}
    def collect(self, pending): raise AssertionError("not pending")


def make_client():
    connection = FakeConnection(); data = FakeData(connection)
    return connection, data, ViewerClient(connection, data)


def test_passive_construction_and_explicit_owner_lifecycle():
    connection, _, viewer = make_client()
    assert connection.calls == []
    owner = viewer.attach_owner(5).owner
    viewer.owner_status(); viewer.renew_owner(owner, 6); viewer.release_owner(owner)
    assert [op for op, _ in connection.calls] == ["viewer_owner_attach", "viewer_owner_status", "viewer_owner_renew", "viewer_owner_release"]
    with pytest.raises(RuntimeError, match="does not advertise"):
        ViewerClient(FakeConnection(False))


def test_primary_and_neutral_sources_use_exact_session_proof():
    connection, data, viewer = make_client(); owner = viewer.attach_owner().owner
    viewer.install_mjb(owner, "", b"mjb")
    viewer.install_mjz(owner, "rev", b"mjz")
    viewer.install_xml(owner, "rev2", "<mujoco/>", assets={"a.bin": b"asset"})
    viewer.install_neutral(owner, "rev3", {"format": "neutral", "scene": {}})
    installs = [body for op, body in connection.calls if op == "viewer_source_install"]
    assert [value["source"]["format"] for value in installs] == ["mjb", "mjz", "xml", "neutral"]
    assert len(data.released) == 4
    foreign, foreign_data, _ = make_client()
    with pytest.raises(ValueError, match="different Connection"):
        ViewerClient(foreign, foreign_data).release_owner(owner)


def test_stream_binding_accepts_only_exact_descriptor():
    connection, _, viewer = make_client(); owner = viewer.attach_owner().owner
    descriptor = {"kind": "cartesian_pose", "schema_version": 2, "producer_boot_id": "producer", "stream_id": "poses", "stream_generation": 3, "source_revision": "source", "payload_format": "dense_rh_m_wxyz_f64le_dynamic_mesh_v1"}
    viewer.bind_stream(owner, "local", descriptor, command_uri="tcp://127.0.0.1:7777")
    op, body = connection.calls[-1]
    assert op == "viewer_stream_bind" and body["stream"] == descriptor
    assert body["producer_connection"] == {"command_uri": "tcp://127.0.0.1:7777", "data": "auto"}
    with pytest.raises(ValueError, match="exact cartesian"):
        viewer.bind_stream(owner, "local", {**descriptor, "extra": True}, command_uri="tcp://127.0.0.1:7777")


def test_camera_stream_configuration_is_explicit_and_owner_bound():
    connection, _, viewer = make_client(); owner = viewer.attach_owner().owner
    viewer.configure_camera_stream(owner, "scene-2", "hero", enabled=True, rate_hz=20)
    assert connection.calls[-1] == ("viewer_camera_stream_configure", {
        "generation": 2, "owner_token": "secret", "expected_revision": "scene-2",
        "camera_name": "hero", "enabled": True, "rate_hz": 20.0})
    viewer.configure_camera_stream(owner, "scene-2", "hero", enabled=False)
    assert "rate_hz" not in connection.calls[-1][1]
    with pytest.raises(ValueError, match="positive"):
        viewer.configure_camera_stream(owner, "scene-2", "hero", enabled=True, rate_hz=0)


def test_interaction_forwarding_uses_exact_typed_grant_and_wrench():
    connection, _, viewer = make_client(); owner = viewer.attach_owner().owner
    source = InteractionSourceIdentity("producer", "poses", 3, "source")
    grant = InteractionGrant("opaque", source, "viewer-boot", 4, 30.0)
    wrench = InteractionWrench(2, (1, 2, 3), (4, 5, 6))
    applied = viewer.submit_interaction(owner, "scene-2", grant, wrench)
    assert (applied.frame_id, applied.clock_epoch, applied.source_time) == (9, 4, 1.25)
    assert connection.calls[-1] == ("viewer_interaction_submit", {
        "generation":2, "owner_token":"secret", "expected_revision":"scene-2",
        "grant":grant.to_wire(), "wrench":wrench.to_wire()})
