from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from urlab_client import pool as pool_module
from urlab_client.pool import PoolCapture, RenderPool, RenderPoolError
from urlab_client.render_client import RenderCaptureHandle, RenderOwnerHandle


class FakeConnection:
    made = []
    def __init__(self, endpoint, **kwargs):
        self.endpoint = SimpleNamespace(canonical_uri=endpoint)
        self.closed = False
        self.thread_ids = []
        self.metadata = SimpleNamespace(boot_id=endpoint, session_id="session", services=("render", "data"))
        self.selected_data = "network"
        FakeConnection.made.append(self)
    def connect(self): self.thread_ids.append(threading.get_ident()); return self.metadata
    def close(self): self.thread_ids.append(threading.get_ident()); self.closed = True


class FakeData:
    def __init__(self, connection, **_options): self.connection = connection


class FakeClient:
    made = []
    fail_install = set()
    fail_submit = set()
    def __init__(self, connection, data):
        self.connection = connection; self.endpoint = connection.metadata.boot_id
        self.owner = RenderOwnerHandle(1, "token", connection, self.endpoint, "session")
        self.cancelled = []; self.released = []; self.payload_forgotten = []
        FakeClient.made.append(self)
    def _thread(self): self.connection.thread_ids.append(threading.get_ident())
    def claim_owner(self, ttl=30.0, **kwargs): self._thread(); return self.owner
    def renew_owner(self, owner, ttl=30.0): return {"changed": True}
    def release_owner(self, owner): self._thread(); return {"changed": True}
    def wait(self, value, **kwargs): return value
    def install_mjb(self, owner, expected, data, **kwargs): return self._install(data)
    def install_mjz(self, owner, expected, data, **kwargs): return self._install(data)
    def install_xml(self, owner, expected, data, **kwargs): return self._install(data)
    def install_neutral(self, owner, expected, source, **kwargs): return self._install(source)
    def _install(self, source):
        self._thread()
        if self.endpoint in self.fail_install: raise RuntimeError("install failed")
        return {"scene_revision": f"revision:{self.endpoint}"}
    def describe_scene(self, owner, revision): self._thread(); return {"scene_revision": revision}
    def submit_qpos(self, owner, revision, pose, *, cameras, frame_id, **kwargs): return self._submit(cameras, frame_id)
    def submit_cartesian(self, owner, revision, pose, *, cameras, frame_id, **kwargs): return self._submit(cameras, frame_id)
    def _submit(self, cameras, frame_id):
        self._thread()
        if self.endpoint in self.fail_submit: raise RuntimeError("submit failed")
        return RenderCaptureHandle(f"job:{self.endpoint}", {"frame_id": frame_id},
                                   "geom-base", self.owner)
    def poll_capture(self, handle): self._thread(); return {"state": "running"}
    def cancel_capture(self, handle): self._thread(); self.cancelled.append(handle.job_id); return {"cancelled": True}
    def release_capture(self, handle): self._thread(); self.released.append(handle.job_id); return {"released": True}
    def wait_capture(self, handle, **kwargs):
        self._thread()
        name = "cam0" if self.endpoint.endswith("1") else "cam1"
        return {"state": "succeeded", "frame": {"scene_revision": f"revision:{self.endpoint}", "frame_id": 4},
                "materialization": {"state": "succeeded", "cameras": [{"name": name, "byte_offset": 0, "byte_length": 3}], "payload": {}}}
    def read_capture_payload(self, result, **kwargs): self._thread(); return b"rgb"
    # The pool retires captures asynchronously (render_capture_release also
    # frees the payload server-side) and only drops its local payload view.
    def release_capture_async(self, handle): return self.release_capture(handle)
    def forget_capture_payload(self, result): self._thread(); self.payload_forgotten.append(True)


@pytest.fixture
def fakes(monkeypatch):
    FakeConnection.made = []; FakeClient.made = []
    FakeClient.fail_install = set(); FakeClient.fail_submit = set()
    monkeypatch.setattr(pool_module, "Connection", FakeConnection)
    monkeypatch.setattr(pool_module, "DataClient", FakeData)
    monkeypatch.setattr(pool_module, "RenderClient", FakeClient)


def ready_pool():
    pool = RenderPool(["grpc://host:1", "tcp://host:2"])
    pool.connect(); pool.attach_owners(); pool.install_mjb(b"model")
    return pool


def test_constructor_is_passive_and_each_endpoint_stays_on_its_worker(fakes):
    pool = RenderPool(["grpc://host:1", "tcp://host:2"])
    assert FakeConnection.made == []
    pool.connect(); pool.attach_owners(); pool.close()
    assert len(FakeConnection.made) == 2
    assert all(len(set(connection.thread_ids)) == 1 for connection in FakeConnection.made)
    assert FakeConnection.made[0].thread_ids[0] != FakeConnection.made[1].thread_ids[0]


def test_sources_and_neutral_are_exact_per_endpoint(fakes):
    pool = ready_pool()
    assert set(pool.scene_revisions) == {"grpc://host:1", "tcp://host:2"}
    with pytest.raises(ValueError, match="one exact descriptor"):
        pool.install_neutral({"grpc://host:1": {"format": "neutral"}})
    result = pool.install_neutral({endpoint: {"format": "neutral", "endpoint": endpoint} for endpoint in pool.endpoints})
    assert set(result) == set(pool.endpoints)
    pool.close()


def test_parallel_submit_preserves_association_collects_and_releases(fakes):
    pool = ready_pool()
    capture = pool.submit_qpos([0.25], cameras=[{"name": "cam0"}, {"name": "cam1", "override": {"mode": "depth"}}], frame_id=4)
    assert isinstance(capture, PoolCapture)
    assert {part.endpoint: part.camera_names for part in capture.parts} == {"grpc://host:1": ("cam0",), "tcp://host:2": ("cam1",)}
    results = pool.collect(capture)
    assert results["cam0"].data == b"rgb" and results["cam1"].data == b"rgb"
    assert all(client.released and client.payload_forgotten for client in FakeClient.made)
    pool.close()


def test_partial_install_and_submit_fail_without_mixed_results_and_cleanup(fakes):
    pool = ready_pool()
    FakeClient.fail_install = {"tcp://host:2"}
    with pytest.raises(RenderPoolError) as install_error:
        pool.install_mjz(b"model2")
    assert set(install_error.value.failures) == {"tcp://host:2"}
    with pytest.raises(RuntimeError, match="coherent"):
        pool.submit_qpos([0.0], cameras=[{"name": "cam0"}], frame_id=1)
    FakeClient.fail_install = set(); pool.install_mjz(b"model2")
    FakeClient.fail_submit = {"tcp://host:2"}
    with pytest.raises(RenderPoolError) as submit_error:
        pool.submit_cartesian([[0, 0, 0, 1, 0, 0, 0]], cameras=[{"name": "cam0"}, {"name": "cam1"}], frame_id=2)
    assert set(submit_error.value.failures) == {"tcp://host:2"}
    successful = next(client for client in FakeClient.made if client.endpoint == "grpc://host:1")
    assert successful.cancelled and successful.released
    pool.close()


def test_duplicate_endpoints_are_rejected(fakes):
    with pytest.raises(ValueError, match="duplicate pool endpoint"):
        RenderPool(["grpc://host:1", "grpc://HOST:1"])
    with pytest.raises(ValueError, match="duplicate pool endpoint"):
        RenderPool(["tcp://host:2", "zmq://host:2"])
    RenderPool(["grpc://host:1", "tcp://host:1"]).close()


def test_ipv6_endpoints_are_bracketed():
    spec = pool_module.parse_endpoints(["grpc://[::1]:50051"])[0]
    assert spec.uri == "grpc://[::1]:50051"
    assert spec.command_uri() == "grpc://[::1]:50051"
    assert pool_module.InstanceSpec("::1", 5559, "zmq").command_uri() == "tcp://[::1]:5559"


def test_empty_capture_touches_no_endpoint(fakes):
    pool = ready_pool()
    capture = pool.submit_qpos([0.0], cameras=[], frame_id=3)
    assert capture.parts == ()
    assert pool.collect(capture) == {}
    assert pool.poll(capture) == {}
    assert pool.release(capture) == {}
    assert all(not client.released and not client.cancelled for client in FakeClient.made)
    pool.close()


def test_collect_rejects_missing_cameras(fakes, monkeypatch):
    pool = ready_pool()
    capture = pool.submit_qpos([0.0], cameras=[{"name": "cam0"}, {"name": "cam1"}], frame_id=4)
    victim = next(client for client in FakeClient.made if client.endpoint == "tcp://host:2")

    def empty_wait(handle, **kwargs):
        return {"state": "succeeded", "frame": {"frame_id": 4},
                "materialization": {"state": "succeeded", "cameras": [], "payload": {}}}

    monkeypatch.setattr(victim, "wait_capture", empty_wait)
    with pytest.raises(RenderPoolError) as error:
        pool.collect(capture)
    assert set(error.value.failures) == {"tcp://host:2"}
    assert all(client.released for client in FakeClient.made)
    pool.close()


def test_worker_death_mid_collect_names_endpoint_and_releases_others(fakes, monkeypatch):
    pool = ready_pool()
    capture = pool.submit_qpos([0.0], cameras=[{"name": "cam0"}, {"name": "cam1"}], frame_id=4)
    victim = next(client for client in FakeClient.made if client.endpoint == "tcp://host:2")

    def dead(*args, **kwargs):
        raise ConnectionError("server went away")

    for name in ("wait_capture", "release_capture", "release_owner"):
        monkeypatch.setattr(victim, name, dead)
    with pytest.raises(RenderPoolError) as error:
        pool.collect(capture)
    assert set(error.value.failures) == {"tcp://host:2"}
    survivor = next(client for client in FakeClient.made if client.endpoint == "grpc://host:1")
    assert survivor.released and survivor.payload_forgotten
    pool.close()
    assert all(connection.closed for connection in FakeConnection.made)


def test_connect_refuses_endpoint_without_render_service(fakes, monkeypatch):
    original = FakeConnection.__init__

    def init(self, endpoint, **kwargs):
        original(self, endpoint, **kwargs)
        if endpoint.endswith(":2"):
            self.metadata.services = ("simulation", "data")

    monkeypatch.setattr(FakeConnection, "__init__", init)
    pool = RenderPool(["grpc://host:1", "tcp://host:2"])
    with pytest.raises(RenderPoolError, match="render service"):
        pool.connect()
    assert all(connection.closed for connection in FakeConnection.made)
    pool.close()


def test_pool_accepts_opaque_grpc_resolver_targets(fakes):
    specs = pool_module.parse_endpoints(
        ["dns:///127.0.0.1:50051", "ipv4:127.0.0.1:50052", "xds:///worker-2"]
    )
    assert [s.command_uri() for s in specs] == [
        "dns:///127.0.0.1:50051",
        "ipv4:127.0.0.1:50052",
        "xds:///worker-2",
    ]
    pool = RenderPool(["dns:///127.0.0.1:50051", "xds:///worker-2"])
    pool.connect()
    assert pool.endpoints == ["dns:///127.0.0.1:50051", "xds:///worker-2"]
    pool.close()
