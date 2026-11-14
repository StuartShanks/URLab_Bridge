from __future__ import annotations

import struct
import time
from types import SimpleNamespace

import pytest

from urlab_client import render_client as render_client_module
from urlab_client.connection import PendingResult
from urlab_client.errors import URLabRPCError, URLabTimeoutError
from urlab_client.render_client import RenderCaptureHandle, RenderClient


class FakeConnection:
    def __init__(self) -> None:
        self.closed = False
        self.selected_data = "network"
        self.metadata = SimpleNamespace(boot_id="boot", session_id="session", services=("render", "data"))
        self.calls = []
        self.results = {
            "render_owner_attach": {"owner": {"generation": 2, "token": "secret"}, "status": {}},
            "render_capture_submit": {"job_id": "job-1", "frame": {"scene_revision": "rev", "frame_id": 4, "clock_epoch": 0, "has_source_time": False}, "geometry_configuration_id": "geom-base"},
            "render_capture_history_query": {"job_id": "history-1", "requested": {"domain": "source", "target_time": 1.5, "clock_epoch": 3}, "geometry_configuration_id": "geom-override"},
        }

    def rpc(self, op, body):
        self.calls.append((op, dict(body)))
        return self.results.get(op, {"ok": True})


class FakeData:
    def __init__(self, connection, **_options) -> None:
        self.connection = connection
        self.limits = SimpleNamespace(max_chunk_bytes=5)
        self.payloads = []
        self.released = []

    def begin_bytes(self, data):
        value = SimpleNamespace(blob_id=f"blob-{len(self.payloads)}", sha256="a" * 64, byte_length=len(data), max_chunk_bytes=5)
        self.payloads.append([value, bytearray(len(data))])
        return value

    def write(self, upload, offset, data):
        self.payloads[int(upload.blob_id.split("-")[1])][1][offset:offset + len(data)] = data
        return {"blob_id": upload.blob_id}

    def commit(self, upload): return upload
    def release(self, payload): self.released.append(payload.blob_id); return {"released": True}
    def read(self, payload, offset, byte_length): return b"abcdefgh"[offset:offset + byte_length]
    def collect(self, pending): raise AssertionError("not pending")


def client():
    connection = FakeConnection(); data = FakeData(connection)
    return connection, data, RenderClient(connection, data)  # type: ignore[arg-type]


def test_construction_is_inert_and_owner_lifecycle_is_explicit():
    connection, _, render = client()
    assert connection.calls == []
    claim = render.attach_owner(5.0)
    render.owner_status(); render.renew_owner(claim.owner, 6.0); render.release_owner(claim.owner)
    assert [op for op, _ in connection.calls] == ["render_owner_attach", "render_owner_status", "render_owner_renew", "render_owner_release"]


def test_primary_sources_upload_through_shared_data_client():
    connection, data, render = client(); owner = render.attach_owner().owner
    render.install_mjb(owner, "", b"mjb")
    render.install_mjz(owner, "rev1", b"mjz")
    render.install_xml(owner, "rev2", "<mujoco/>", assets={"mesh.bin": b"mesh"})
    installs = [body for op, body in connection.calls if op == "render_source_install"]
    assert [body["source"]["format"] for body in installs] == ["mjb", "mjz", "xml"]
    assert installs[2]["source"]["assets"][0]["name"] == "mesh.bin"
    assert len(data.released) == 4


def test_qpos_and_cartesian_are_canonical_little_endian_and_jobs_are_owner_bound():
    connection, data, render = client(); owner = render.attach_owner().owner
    cameras = [{"name": "cam-b", "override": {"mode": "depth", "resolution": {"width": 320, "height": 240}, "depth_near_m": 0.1, "depth_far_m": 10.0}}, {"name": "cam-a"}]
    geom_overrides = [{"geom_index": 2, "position_m": [0.1, 0.2, 0.3],
                       "quaternion_wxyz": [1, 0, 0, 0]}]
    qpos = render.submit_qpos(owner, "rev", [1.25, -2.5], cameras=cameras,
                              geom_overrides=geom_overrides, frame_id=4)
    assert isinstance(qpos, RenderCaptureHandle)
    assert qpos.geometry_configuration_id == "geom-base"
    submit = [body for op, body in connection.calls if op == "render_capture_submit"][-1]
    # Small poses travel inline in the submit instead of as an uploaded payload.
    assert data.payloads == []
    assert bytes(submit["pose"]["values"]) == struct.pack("<2d", 1.25, -2.5)
    assert submit["cameras"] == cameras
    assert submit["geom_overrides"] == geom_overrides
    render.submit_cartesian(owner, "rev", [[1, 2, 3, 1, 0, 0, 0]], cameras=[{"name": "cam-a"}], frame_id=5)
    assert bytes(data.payloads[0][1]) == struct.pack("<7d", 1, 2, 3, 1, 0, 0, 0)
    assert "geom_overrides" not in [body for op, body in connection.calls
                                    if op == "render_capture_submit"][-1]
    with pytest.raises(ValueError, match="unit length"):
        render.submit_qpos(owner, "rev", [], cameras=[{"name": "cam-a"}],
                           geom_overrides=[{"geom_index": 0, "position_m": [0, 0, 0],
                                            "quaternion_wxyz": [2, 0, 0, 0]}], frame_id=6)
    render.poll_capture(qpos); render.cancel_capture(qpos); render.release_capture(qpos)
    assert [op for op, _ in connection.calls][-3:] == ["render_capture_poll", "render_capture_cancel", "render_capture_release"]


def test_capture_payload_conveniences_validate_and_chunk_descriptor():
    _, data, render = client()
    result = {"state": "succeeded", "materialization": {"state": "succeeded", "payload": {
        "transfer": "network", "blob_id": "result", "boot_id": "boot", "session_id": "session",
        "byte_length": 8, "sha256": "a" * 64, "expires_in_s": 10.0,
    }}}
    assert render.read_capture_payload(result) == b"abcdefgh"
    assert render.release_capture_payload(result) == {"released": True}
    assert data.released[-1] == "result"


def test_history_query_sends_exact_source_selector_and_configuration_identity():
    connection, _, render = client(); owner = render.attach_owner().owner
    handle = render.query_capture_history(owner, "rev",
        geometry_configuration_id="geom-override", cameras=[
        {"name": "cam", "configuration_id": "effective-1"}],
        target_time=1.5, clock_epoch=3)
    assert isinstance(handle, RenderCaptureHandle)
    op, body = connection.calls[-1]
    assert op == "render_capture_history_query"
    assert body["cameras"] == [{"name": "cam", "configuration_id": "effective-1"}]
    assert body["geometry_configuration_id"] == "geom-override"
    assert body["selector"] == {"domain": "source", "target_time": 1.5, "clock_epoch": 3}
    assert handle.geometry_configuration_id == "geom-override"


def _pending(op):
    return PendingResult(SimpleNamespace(op=op, started_at_monotonic=time.monotonic()))


class PendingConnection(FakeConnection):
    """Replies PENDING ``pending[op]`` times before the terminal result."""

    def __init__(self, pending=None, fail=()):
        super().__init__()
        self.pending = dict(pending or {})
        self.fail = set(fail)
        self.executed = []

    def rpc(self, op, body):
        self.calls.append((op, dict(body)))
        if op in self.fail:
            raise URLabRPCError("source_invalid", "rejected", op=op)
        if self.pending.get(op, 0) > 0:
            return _pending(op)
        return self.results.get(op, {"ok": True})

    def execute(self, ticket):
        self.executed.append(ticket.op)
        self.pending[ticket.op] -= 1
        if self.pending[ticket.op] > 0:
            return _pending(ticket.op)
        return self.results.get(ticket.op, {"ok": True})


def pending_client(**kwargs):
    connection = PendingConnection(**kwargs); data = FakeData(connection)
    return connection, data, RenderClient(connection, data)  # type: ignore[arg-type]


def test_claim_owner_collects_pending_attach_to_terminal():
    connection, _, render = pending_client(pending={"render_owner_attach": 3})
    owner = render.claim_owner(wait_timeout_s=5.0)
    assert owner.generation == 2
    assert connection.executed == ["render_owner_attach"] * 3


def test_claim_owner_times_out_when_attach_stays_pending():
    _, _, render = pending_client(pending={"render_owner_attach": 10**9})
    with pytest.raises(URLabTimeoutError):
        render.claim_owner(wait_timeout_s=0.05)


def test_first_pending_retry_is_immediate(monkeypatch):
    sleeps = []
    monkeypatch.setattr(render_client_module.time, "sleep", sleeps.append)
    _, _, render = pending_client(pending={"render_owner_attach": 1})
    render.claim_owner()
    assert sleeps == []
    _, _, render = pending_client(pending={"render_owner_attach": 3})
    render.claim_owner()
    assert sleeps == pytest.approx([0.0005, 0.001])


def test_failed_install_releases_every_uploaded_blob():
    _connection, data, render = pending_client(fail={"render_source_install"})
    owner = render.claim_owner()
    with pytest.raises(URLabRPCError):
        render.install_xml(owner, "", "<mujoco/>", assets={"mesh.bin": b"mesh"})
    assert data.released == ["blob-0", "blob-1"]


def test_release_failure_does_not_mask_the_install_error():
    _connection, data, render = pending_client(fail={"render_source_install"})

    def failing_release(payload):
        raise RuntimeError("release failed")

    data.release = failing_release
    owner = render.claim_owner()
    with pytest.raises(URLabRPCError, match="rejected"):
        render.install_mjb(owner, "", b"mjb")


# Joint vectors above the inline limit are uploaded as a payload blob.
_LARGE_QPOS = [0.0] * 9000


def test_failed_submit_releases_the_pose_blob():
    _connection, data, render = pending_client(fail={"render_capture_submit"})
    owner = render.claim_owner()
    with pytest.raises(URLabRPCError):
        render.submit_qpos(owner, "rev", _LARGE_QPOS, cameras=[{"name": "cam"}], frame_id=1)
    with pytest.raises(URLabRPCError):
        render.submit_cartesian(owner, "rev", [[0, 0, 0, 1, 0, 0, 0]], cameras=[{"name": "cam"}], frame_id=2)
    assert data.released == ["blob-0", "blob-1"]


def test_submit_timeout_retires_a_job_the_server_creates_late():
    connection, data, render = pending_client(pending={"render_capture_submit": 2})
    owner = render.claim_owner()
    with pytest.raises(URLabTimeoutError):
        render.submit_qpos(owner, "rev", _LARGE_QPOS, cameras=[{"name": "cam"}], frame_id=1,
                           wait_timeout_s=1e-9)
    ops = [op for op, _ in connection.calls]
    assert ops[-2:] == ["render_capture_cancel", "render_capture_release"]
    assert connection.calls[-1][1]["job_id"] == "job-1"
    assert data.released == ["blob-0"]


def test_submit_qpos_packs_mocap_and_user_camera_extras():
    import struct
    connection, _data, render = pending_client()
    owner = render.claim_owner()
    render.submit_qpos(
        owner,
        "rev",
        [0.25],
        mocap=[[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]],
        user_camera=[4.0, 5.0, 6.0, 0.0, 1.0, 0.0, 0.0],
        cameras=[{"name": "user"}],
        frame_id=7,
    )
    submit_body = [body for op, body in connection.calls if op == "render_capture_submit"][-1]
    assert submit_body["pose"]["kind"] == "qpos"
    assert submit_body["pose"]["mocap"] is True
    assert submit_body["pose"]["user_camera"] is True
    blob = bytes(submit_body["pose"]["values"])
    unpacked = struct.unpack(f"<{len(blob) // 8}d", blob)
    assert unpacked == pytest.approx((0.25, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 1.0, 0.0, 0.0))
