# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unit tests for managed render servers (plan step 11).

Everything here runs offline: the launcher module, the spawned process and the
render client are all faked, so what is actually asserted is the command line we
would emit, the readiness/failure logic, and that nothing is left running.
"""
from __future__ import annotations

import os
import types

import pytest

from urlab_client import render_server
from urlab_client._wire import DELETED_FLAGS
from urlab_client.pool import parse_endpoints
from urlab_client.render_server import (
    RenderServer,
    RenderServerError,
    build_server_command,
)
from urlab_farm import launcher


# -- command line ----------------------------------------------------------
def _flag(cmd, name):
    """The value of ``-name=value`` in ``cmd``."""
    prefix = f"-{name}="
    return next(a[len(prefix):] for a in cmd if a.startswith(prefix))


def test_packaged_command_is_the_documented_standby_boot():
    cmd = build_server_command("/opt/URLabTest.sh", step_port=60055,
                               grpc_port=50055, index=2,
                               log_path="/tmp/x.log")
    assert cmd[0] == "/opt/URLabTest.sh"
    assert cmd[1] == render_server.DEFAULT_RENDER_MAP
    assert "-game" not in cmd           # packaged builds are already a game
    # A render server draws whatever pose the render request carries; it boots with
    # no model and the first load brings the scene.
    assert _flag(cmd, "URLabWorkflow") == "render"
    assert _flag(cmd, "URLabCaps") == "rpc,camera_frames,camera_rpc,accept_model_load"
    net = dict(kv.split("=", 1) for kv in _flag(cmd, "URLabNet").split(","))
    assert net == {"index": "2", "step": "60055", "grpc": "50055",
                   "bind": "127.0.0.1"}
    assert _flag(cmd, "abslog") == "/tmp/x.log"
    assert "-RenderOffscreen" in cmd and "-nullrhi" not in cmd


def test_command_emits_no_deleted_flag():
    # Blocker 2 was exactly this: flags the plugin had deleted, emitted for a
    # release, silently parsing as nothing.
    #
    cmd = build_server_command("/opt/URLabTest.sh", cam_max_height=240)
    for arg in cmd:
        assert arg.lstrip("-").split("=", 1)[0] not in DELETED_FLAGS


def test_editor_target_takes_the_project_and_game_flag():
    cmd = build_server_command("/ue/UnrealEditor", target="editor",
                               project="/p/Demo.uproject", map_name="/Game/M")
    assert cmd[:3] == ["/ue/UnrealEditor", "/p/Demo.uproject", "/Game/M"]
    assert "-game" in cmd


def test_editor_target_needs_a_project():
    with pytest.raises(ValueError, match="uproject"):
        build_server_command("/ue/UnrealEditor", target="editor")


@pytest.mark.parametrize("kwargs, match", [
    ({"workflow": "request"}, "workflow"),         # retired drive value, not aliased
    ({"workflow": "subscribe"}, "workflow"),       # retired drive value, not aliased
    ({"caps": ("rpc", "renderall")}, "unknown token"),
    ({"caps": ("camera_frames",)}, "must include 'rpc'"),
    ({"caps": ("rpc", "cameras")}, "unknown token"),   # the compound token is gone
    ({"extra_args": ["-URLabFastServe"]}, "deleted"),  # deleted flag
])
def test_command_rejects_vocabulary_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        build_server_command("/opt/URLabTest.sh", **kwargs)


# -- binary resolution -----------------------------------------------------
def test_find_packaged_binary_prefers_explicit_then_env(tmp_path, monkeypatch):
    exe = tmp_path / f"URLabTest{launcher._staged_binary_suffix()}"
    exe.write_text("#!/bin/sh\n")
    assert launcher.find_packaged_binary(str(exe)) == exe

    monkeypatch.setenv("URLAB_RENDER_SERVER", str(exe))
    assert launcher.find_packaged_binary() == exe


def test_find_packaged_binary_from_staged_build(tmp_path, monkeypatch):
    monkeypatch.delenv("URLAB_RENDER_SERVER", raising=False)
    monkeypatch.delenv("URLAB_SERVER", raising=False)
    project = tmp_path / "URLabTest.uproject"
    project.write_text("{}")
    staged = tmp_path / "Saved" / "StagedBuilds" / launcher._staged_platform_dir()
    staged.mkdir(parents=True)
    exe = staged / f"URLabTest{launcher._staged_binary_suffix()}"
    exe.write_text("#!/bin/sh\n")
    assert launcher.find_packaged_binary(project=str(project)) == exe


def test_find_packaged_binary_missing_names_both_routes(tmp_path, monkeypatch):
    monkeypatch.delenv("URLAB_RENDER_SERVER", raising=False)
    monkeypatch.delenv("URLAB_SERVER", raising=False)
    project = tmp_path / "Demo.uproject"
    project.write_text("{}")
    with pytest.raises(FileNotFoundError, match="target='editor'"):
        launcher.find_packaged_binary(project=str(project))


# -- launch / wait / tear down ---------------------------------------------
class _FakeProc:
    def __init__(self, pid):
        self.pid = pid


def test_exited_shell_wrapper_is_not_reported_alive_as_a_zombie(monkeypatch):
    from urlab_client import discovery
    monkeypatch.setattr(discovery, "pid_alive", lambda pid: True)
    server = RenderServer(pid=4243, _process=types.SimpleNamespace(poll=lambda: 139))
    assert not server.is_alive()


class _FakeClient:
    """Stands in for the typed RenderClient."""
    made = []

    def __init__(self, connection, data):
        self.connection, self.data = connection, data
        self.host, self.port = connection.endpoint.split("://", 1)[1].split(":")
        self.port = int(self.port)
        self.loaded = []
        self.released = []
        type(self).made.append(self)

    def attach_owner(self, ttl_s=30.0):
        owner = types.SimpleNamespace(generation=1)
        return types.SimpleNamespace(owner=owner)

    def release_owner(self, owner): self.released.append(owner)

    def install_xml(self, owner, revision, xml, **kw):
        self.loaded.append(("xml", xml)); return {"scene_revision": "r1"}

    def install_mjb(self, owner, revision, mjb, **kw):
        self.loaded.append(("mjb", mjb)); return {"scene_revision": "r1"}

    def install_mjz(self, owner, revision, mjz, **kw):
        self.loaded.append(("mjz", mjz)); return {"scene_revision": "r1"}


class _FakeConnection:
    made = []
    def __init__(self, endpoint, **kwargs):
        self.endpoint, self.kwargs, self.closed = endpoint, kwargs, False
        self.metadata = types.SimpleNamespace(services=("data", "render"))
        self.made.append(self)
    def connect(self): return self
    def close(self): self.closed = True


class _FakeDataClient:
    def __init__(self, connection): self.connection = connection


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    """A launcher whose spawn/kill are recorded and a port map that only starts
    answering once something has been spawned on it -- so the readiness wait is
    exercised the way it would be against a real boot."""
    state = types.SimpleNamespace(
        spawned=[], killed=[], listening=set(), alive=True,
        listen_on_spawn=True, next_pid=4242,
    )

    def spawn_detached(cmd, log_path, env=None):
        state.spawned.append((list(cmd), log_path, env))
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write("LogURLab: booting\nLogURLab: bind failed\n")
        if state.listen_on_spawn:
            net = _flag(cmd, "URLabNet")
            values = dict(item.split("=", 1) for item in net.split(","))
            state.listening.update({int(values["step"]), int(values["grpc"])})
        state.next_pid += 1
        return _FakeProc(state.next_pid)

    def kill_pid(pid, **kw):
        state.killed.append(pid)
        return True

    def kill_owned_process_group(process, process_group, **kw):
        assert process.pid == process_group
        state.killed.append(process_group)
        return True

    fake_launcher = types.SimpleNamespace(
        find_packaged_binary=lambda explicit=None, project=None: "/opt/URLabTest.sh",
        find_editor=lambda explicit=None: "/ue/UnrealEditor",
        find_project=lambda explicit=None: "/p/Demo.uproject",
        default_log_dir=lambda: str(tmp_path),
        spawn_detached=spawn_detached,
        kill_pid=kill_pid,
        kill_owned_process_group=kill_owned_process_group,
    )
    monkeypatch.setattr(render_server, "_launcher", lambda: fake_launcher)
    monkeypatch.setattr(render_server, "_port_open",
                        lambda host, port, timeout_s=0.25: port in state.listening)
    monkeypatch.setattr(render_server, "RenderClient", _FakeClient)
    monkeypatch.setattr(render_server, "Connection", _FakeConnection)
    monkeypatch.setattr(render_server, "DataClient", _FakeDataClient)
    monkeypatch.setattr("urlab_client.discovery.pid_alive", lambda pid: state.alive)
    _FakeClient.made = []
    _FakeConnection.made = []
    render_server._LIVE.clear()
    return state


def test_launch_waits_connects_and_hands_back_a_client(fake_env, tmp_path):
    server = RenderServer.launch(step_port=5559, grpc_port=50051,
                                 auto_port=False, log_dir=str(tmp_path))
    try:
        assert server.endpoint == "grpc://127.0.0.1:50051"
        assert server.pid == 4243
        assert server.process_group == (4243 if os.name != "nt" else 0)
        assert isinstance(server.client, _FakeClient)
        assert server.client.port == 50051
        cmd, log_path, _env = fake_env.spawned[0]
        assert cmd[0] == "/opt/URLabTest.sh"
        assert log_path.startswith(str(tmp_path))
        assert server in render_server._LIVE
    finally:
        server.close()
    assert fake_env.killed == [4243]
    assert server not in render_server._LIVE
    with pytest.raises(RenderServerError, match="closed"):
        server.connect()          # a closed server never silently reconnects


def test_close_is_idempotent_and_kills_once(fake_env, tmp_path):
    server = RenderServer.launch(auto_port=False, log_dir=str(tmp_path))
    client = server.client
    server.close()
    server.close()
    assert fake_env.killed == [4243]
    assert client.connection.closed


def test_context_manager_leaves_no_process(fake_env, tmp_path):
    with RenderServer.launch(auto_port=False, log_dir=str(tmp_path)) as srv:
        assert srv.is_alive()
    assert fake_env.killed == [4243]
    assert not render_server._LIVE


def test_early_exit_reports_the_log_tail(fake_env, tmp_path):
    fake_env.listen_on_spawn = False   # the process never binds ...
    fake_env.alive = False             # ... because it died on boot
    with pytest.raises(RenderServerError) as excinfo:
        RenderServer.launch(auto_port=False, log_dir=str(tmp_path))
    assert "exited before" in str(excinfo.value)
    assert "bind failed" in excinfo.value.log_tail
    # and the half-started process was still cleaned up
    assert fake_env.killed == [4243]
    assert not render_server._LIVE


def test_ready_timeout_names_the_endpoint_and_cleans_up(fake_env, tmp_path):
    fake_env.listen_on_spawn = False   # alive, but never answers
    with pytest.raises(RenderServerError, match="did not answer"):
        RenderServer.launch(auto_port=False, timeout_s=0.0, log_dir=str(tmp_path))
    assert fake_env.killed == [4243]


def test_auto_port_advances_past_a_busy_port(fake_env, tmp_path):
    fake_env.listening.update({50051, 50052})   # two servers already running
    with RenderServer.launch(log_dir=str(tmp_path)) as srv:
        assert srv.grpc_port == 50053
        cmd, _log, _env = fake_env.spawned[0]
        assert "grpc=50053" in _flag(cmd, "URLabNet")


def test_launch_refuses_a_busy_port_without_auto_port(fake_env, tmp_path):
    fake_env.listening.add(50051)
    with pytest.raises(RenderServerError, match="already in use"):
        RenderServer.launch(auto_port=False, step_port=5559, grpc_port=50051,
                            log_dir=str(tmp_path))
    # nothing was spawned, so nothing to clean up
    assert not fake_env.spawned


def test_attach_never_kills_a_process_it_did_not_start(fake_env):
    server = RenderServer.attach("grpc://10.0.0.4:50060")
    assert server.endpoint == "grpc://10.0.0.4:50060"
    server.close()
    assert fake_env.killed == []


@pytest.mark.parametrize("data", ["network", "auto", "shm"])
def test_zmq_command_forwards_exact_data_policy(fake_env, tmp_path, data):
    server = RenderServer.launch(
        command="zmq", data=data, step_port=5559, grpc_port=50051,
        auto_port=False, log_dir=str(tmp_path),
    )
    try:
        assert server.endpoint == "tcp://127.0.0.1:5559"
        assert server.client.connection.kwargs["data"] == data
    finally:
        server.close()


def test_grpc_shm_rejected_before_spawn(fake_env, tmp_path):
    with pytest.raises(ValueError, match="cannot negotiate"):
        RenderServer.launch(command="grpc", data="shm", log_dir=str(tmp_path))
    assert fake_env.spawned == []


# -- pooled form -----------------------------------------------------------
def test_launch_pool_assigns_distinct_ports_and_indices(fake_env, tmp_path):
    farm = RenderServer.launch_pool(3, auto_port=False, log_dir=str(tmp_path))
    try:
        assert len(farm) == 3
        assert farm.endpoints == [
            "grpc://127.0.0.1:50051", "grpc://127.0.0.1:50052",
            "grpc://127.0.0.1:50053"]
        indices = [_flag(cmd, "URLabNet") for cmd, _l, _e in fake_env.spawned]
        assert indices == [
            "index=0,step=5559,grpc=50051,bind=127.0.0.1",
            "index=1,step=5569,grpc=50052,bind=127.0.0.1",
            "index=2,step=5579,grpc=50053,bind=127.0.0.1",
        ]
        # what RenderPool consumes
        specs = parse_endpoints(farm.endpoints)
        assert [s.port for s in specs] == [50051, 50052, 50053]
    finally:
        farm.close()
    assert sorted(fake_env.killed) == [4243, 4244, 4245]


def test_launch_pool_cleans_up_when_one_fails(fake_env, tmp_path, monkeypatch):
    calls = {"n": 0}
    real_launch = RenderServer.launch.__func__

    def flaky(cls, **kw):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RenderServerError("boom")
        return real_launch(cls, **kw)

    monkeypatch.setattr(RenderServer, "launch", classmethod(flaky))
    with pytest.raises(RenderServerError, match="boom"):
        RenderServer.launch_pool(3, auto_port=False, log_dir=str(tmp_path))
    # the two that did start were torn down
    assert sorted(fake_env.killed) == [4243, 4244]
    assert not render_server._LIVE
