# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Live packaged smoke tests for launcher readiness, limits, VFS confinement and pools."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from urlab_client import RenderPool, RenderServer
from urlab_client.errors import URLabRPCError

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = [
    pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for external render smoke"),
]

_TETRA_OBJ = (
    b"v 0 0 0\n"
    b"v 1 0 0\n"
    b"v 0 1 0\n"
    b"v 0 0 1\n"
    b"f 1 3 2\n"
    b"f 1 2 4\n"
    b"f 2 3 4\n"
    b"f 3 1 4\n"
)


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    status_path = Path(f"/proc/{pid}/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("State:") and "Z" in line:
                return False
    return True


def test_live_launch_readiness_loopback_cammax_and_vfs_limits(tmp_path: Path) -> None:
    with RenderServer.launch(
        binary=_BINARY,
        target=_TARGET,
        cam_max_height=64,
        log_dir=str(tmp_path),
        timeout_s=30.0,
    ) as server:
        meta = server.client.connection.metadata
        assert meta.instance_id == server.instance_id
        assert meta.command_endpoints
        assert all("127.0.0.1:" in ep for ep in meta.command_endpoints)

        client = server.client
        owner = server._owner
        assert owner is not None
        with pytest.raises(URLabRPCError):
            client.install_xml(owner, "", "<mujoco><include file=\"/etc/hostname\"/></mujoco>")

        # Failed install with 40 uploaded blobs must release its blobs so the
        # subsequent 62-asset install fits inside the 64-object session ceiling.
        bad_assets = {f"m{i}.obj": _TETRA_OBJ for i in range(40)}
        bad_meshes = "".join(f"<mesh name=\"m{i}\" file=\"m{i}.obj\"/>" for i in range(40))
        with pytest.raises(URLabRPCError):
            client.install_xml(
                owner,
                "",
                f"<mujoco><asset>{bad_meshes}</asset>"
                "<include file=\"/etc/hostname\"/><worldbody/></mujoco>",
                assets=bad_assets,
            )

        assets_62 = {f"a{i}.obj": _TETRA_OBJ for i in range(62)}
        meshes_62 = "".join(f"<mesh name=\"a{i}\" file=\"a{i}.obj\"/>" for i in range(62))
        geoms_62 = "".join(
            f"<geom name=\"g{i}\" type=\"mesh\" mesh=\"a{i}\" pos=\"{i * 0.05:.2f} 0 0\"/>"
            for i in range(62)
        )
        xml_62 = (
            "<mujoco><visual><global offwidth=\"160\" offheight=\"120\"/></visual>"
            f"<asset>{meshes_62}</asset>"
            "<worldbody>"
            "<camera name=\"cam0\" pos=\"0 -2 1\" xyaxes=\"1 0 0 0 0 1\" resolution=\"160 120\"/>"
            f"<body name=\"b\"><freejoint/>{geoms_62}</body>"
            "</worldbody></mujoco>"
        )
        installed = client.install_xml(owner, "", xml_62, assets=assets_62)
        scene = client.wait(client.describe_scene(owner, installed["scene_revision"]))
        cam0 = next(c for c in scene["model_cameras"] if c["name"] == "cam0")
        res = cam0["optics"]["resolution"]
        assert (res["width"], res["height"]) == (85, 64)


def test_live_fail_fast_and_parent_watchdog(tmp_path: Path) -> None:
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="exited.*before .* accepted a connection"):
        RenderServer.launch(
            binary=_BINARY,
            target=_TARGET,
            extra_args=["-URLabScene=quality=low"],
            log_dir=str(tmp_path),
            timeout_s=30.0,
        )
    assert time.monotonic() - t0 < 15.0

    child_code = (
        "import sys, time\n"
        "from urlab_client import RenderServer\n"
        "srv = RenderServer.launch(\n"
        "    binary=sys.argv[1], target=sys.argv[2], log_dir=sys.argv[3],\n"
        "    exit_with_parent=True, timeout_s=30.0,\n"
        ")\n"
        "print(srv.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", child_code, str(_BINARY), _TARGET, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        line = child.stdout.readline().strip()
        assert line.isdigit(), f"child did not report server pid: {line!r}"
        server_pid = int(line)
        assert _process_alive(server_pid)
        os.kill(child.pid, signal.SIGKILL)
        child.wait(timeout=5.0)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and _process_alive(server_pid):
            time.sleep(0.1)
        assert not _process_alive(server_pid), f"server pid {server_pid} survived parent SIGKILL"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5.0)


def test_live_launch_pool_and_opaque_grpc_targets(tmp_path: Path) -> None:
    xml = (
        "<mujoco><worldbody>"
        "<light pos=\"0 0 3\"/>"
        "<camera name=\"cam0\" pos=\"0 -2 1\" xyaxes=\"1 0 0 0 0 1\" resolution=\"64 48\"/>"
        "<camera name=\"cam1\" pos=\"2 0 1\" xyaxes=\"0 1 0 0 0 1\" resolution=\"64 48\"/>"
        "<body name=\"b\" pos=\"0 0 0.5\"><joint name=\"j\" type=\"slide\"/>"
        "<geom type=\"sphere\" size=\"0.2\" rgba=\"0.9 0.2 0.2 1\"/></body>"
        "</worldbody></mujoco>"
    )
    with RenderServer.launch_pool(
        2,
        binary=_BINARY,
        target=_TARGET,
        log_dir=str(tmp_path),
        timeout_s=30.0,
    ) as farm:
        targets = [f"dns:///127.0.0.1:{s.grpc_port}" for s in farm.servers]
        with RenderPool(targets) as pool:
            pool.connect()
            pool.attach_owners()
            pool.install_xml(xml)
            capture = pool.submit_qpos(
                [0.1],
                cameras=[{"name": "cam0"}, {"name": "cam1"}],
                frame_id=1,
            )
            results = pool.collect(capture)
            assert set(results) == {"cam0", "cam1"}
            assert all(len(r.data) == 64 * 48 * 4 for r in results.values())
