# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in external smoke for the manager-free typed request render server.

Run with ``URLAB_RENDER_SERVER=/path/to/URLabTest``.  Each parameter launches a
fresh request-drive process and selects exactly gRPC+network, ZMQ+network, or
ZMQ+SHM. SHM is obtained only through typed connect negotiation and proof; this
test never passes a directory or silently substitutes another transport.
"""
from __future__ import annotations

import io
import math
import os
import struct
import time
import zipfile
from pathlib import Path

import pytest

from urlab_client import Connection, DataClient, RenderClient, RenderServer
from urlab_client.camera_monitor_feed import publish_camera_preview
from urlab_client.connection import PendingResult
from urlab_client.errors import URLabRPCError

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = [
    pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for external render smoke"),
]


def _claim(client: RenderClient):
    value = client.attach_owner()
    while isinstance(value, PendingResult):
        value = client.collect_attach(value)
    return value.owner


def _command(connection: Connection, value):
    deadline = time.monotonic() + 30.0
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{value.ticket.op} remained pending")
        time.sleep(0.01)
        value = connection.execute(value.ticket)
    return value


def _open_render(endpoint: str, data: str) -> Connection:
    deadline = time.monotonic() + 30.0
    while True:
        connection = Connection(endpoint, data=data, timeout_ms=30_000)
        connection.connect()
        if "render" in connection.metadata.services:
            return connection
        connection.close()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{endpoint} did not advertise render")
        time.sleep(0.05)


def test_packaged_plugin_backed_flex_qpos_changes_pixels(tmp_path: Path) -> None:
    """The cooked elasticity plugin must compile a real flex and feed qpos rendering."""
    import mujoco

    xml = '''<mujoco model="elastic-render">
      <worldbody>
        <light name="key" pos="0 -1 1"/>
        <camera name="front" pos="0 0 0.6" xyaxes="1 0 0 0 1 0" resolution="96 64"/>
        <body name="parent"><geom type="sphere" size="0.05"/>
          <flexcomp name="elastic" type="grid" dim="2" count="3 3 1"
                    spacing="0.1 0.1 0.1" mass="0.5" radius="0.01">
            <elasticity young="1000" poisson="0.3" damping="0.01"/>
          </flexcomp>
        </body>
      </worldbody>
    </mujoco>'''
    local_model = mujoco.MjModel.from_xml_string(xml)
    assert local_model.nflex == 1 and local_model.nq > 0
    qpos = list(mujoco.MjData(local_model).qpos)

    server = RenderServer.launch(binary=_BINARY, target=_TARGET, auto_port=True,
        wait=True, command="zmq", data="network", _connect_session=False,
        log_dir=str(tmp_path))
    connection = client = owner = None
    try:
        connection = _open_render(server.endpoint, "network")
        client = RenderClient(connection, DataClient(connection))
        owner = _claim(client)
        installed = client.install_xml(owner, "", xml)
        revision = str(installed["scene_revision"])
        described = _command(connection, client.describe_scene(owner, revision))
        assert described["qpos_width"] == local_model.nq
        assert described["model_cameras"]
        camera = described["model_cameras"][0]["name"]
        images = []
        for frame_id, state in enumerate((qpos, [qpos[0] + 0.4, *qpos[1:]]), 1):
            handle = client.submit_qpos(owner, revision, state,
                cameras=[{"name": camera, "override": {"mode": "real",
                    "resolution": {"width": 96, "height": 64}}}],
                frame_id=frame_id, source_time=float(frame_id))
            result = client.wait_capture(handle, wait_timeout_s=30.0)
            assert result["state"] == "succeeded"
            assert result["frame"]["scene_revision"] == revision
            image = client.read_capture_payload(result)
            assert len(image) == 96 * 64 * 4 and max(image) > 0
            images.append(image)
            client.release_capture_payload(result)
            _command(connection, client.release_capture(handle))
        assert images[0] != images[1], "flex qpos motion did not change rendered pixels"
    finally:
        if connection is not None:
            connection.close()
        server.close()


@pytest.mark.parametrize("command,data", [
    ("grpc", "network"),
    ("zmq", "network"),
    ("zmq", "shm"),
])
def test_request_boot_xml_asset_qpos_rgb_capture(
    tmp_path: Path, command: str, data: str,
) -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "architecture_reference.xml"
    mesh = Path(__file__).parents[1] / "fixtures" / "architecture_reference_mesh.obj"
    xml = fixture.read_text(encoding="utf-8")
    assets = {mesh.name: mesh.read_bytes()}
    mjb = (Path(__file__).parents[1] / "fixtures" / "architecture_reference.mjb").read_bytes()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("model.xml", xml)
        bundle.writestr(mesh.name, assets[mesh.name])
    sources = (("xml", xml), ("mjb", mjb), ("mjz", archive.getvalue()))

    server = RenderServer.launch(
        binary=_BINARY,
        target=_TARGET,
        auto_port=True,
        wait=True,
        command=command,
        data=data,
        _connect_session=False,
        log_dir=str(tmp_path),
    )
    connection = None
    owner = handle = result = client = None
    connection_started = False
    try:
        connection = _open_render(server.endpoint, data)
        connection_started = True
        assert "render" in connection.metadata.services
        assert "editor" not in connection.metadata.services
        with pytest.raises((RuntimeError,URLabRPCError)):
            _command(connection,connection.rpc("editor_current_level", {}))
        assert connection.selected_data == data
        client = RenderClient(connection, DataClient(connection))
        owner = _claim(client)
        revision = ""
        for frame_id, (kind, source) in enumerate(sources, 1):
            if kind == "xml":
                installed = client.install_xml(owner, revision, source, assets=assets)
            else:
                installed = getattr(client, f"install_{kind}")(owner, revision, source)
            revision = str(installed["scene_revision"])
            described = _command(connection, client.describe_scene(owner, revision))
            cameras = described["model_cameras"]
            assert cameras, f"{kind} fixture must expose a model camera"
            assert tuple(described["light_names"]) == ("key",)
            width = int(described["qpos_width"])
            assert width == 8, f"{kind} fixture qpos width changed"
            qpos = [0.25, 0.1, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]
            handle = client.submit_qpos(
                owner, revision, qpos,
                cameras=[{"name": cameras[0]["name"], "override": {"mode": "real"}}],
                frame_id=frame_id,
                source_time=float(frame_id),
            )
            result = client.wait_capture(handle, wait_timeout_s=30.0)
            assert result["state"] == "succeeded"
            payload = client.read_capture_payload(result)
            assert payload
            camera_result = result["materialization"]["cameras"][0]
            resolution = camera_result["optics"]["resolution"]
            publish_camera_preview(
                payload, int(resolution["width"]), int(resolution["height"]),
                source=f"typed-mujoco-{kind}", camera=str(camera_result["name"]),
                mode=str(camera_result["mode"]), transport=f"{command}/{data}",
                frame=result["frame"]["frame_id"],
            )
            background = sum(max(payload[index:index + 3]) < 8
                             for index in range(0, len(payload), 4))
            distinct = len({bytes(payload[index:index + 3])
                            for index in range(0, len(payload), 4)})
            assert background > 10 and distinct > 10, (
                kind, background, distinct,
                tuple(max(payload[channel::4]) for channel in range(3)),
            )
            assert result["frame"]["scene_revision"] == revision
            history = client.query_capture_history(
                owner, revision, geometry_configuration_id=handle.geometry_configuration_id,
                cameras=[{"name":camera_result["name"],
                          "configuration_id":camera_result["configuration_id"]}],
                target_time=float(frame_id), clock_epoch=0)
            while isinstance(history,PendingResult):
                history=client.collect_capture_handle(history,owner)
            history_result=client.wait_capture(history,wait_timeout_s=30.0)
            assert history_result["state"] == "succeeded"
            assert client.read_capture_payload(history_result)
            client.release_capture_payload(history_result)
            _command(connection,client.release_capture(history))
            client.release_capture_payload(result)
            _command(connection, client.release_capture(handle))
            handle = None
            if kind == "xml":
                for mode, expected_bytes in (("depth",4),("instance",8)):
                    override={"mode":mode,"resolution":{"width":64,"height":48}}
                    if mode == "depth": override.update(depth_near_m=.02,depth_far_m=10.0)
                    handle=client.submit_qpos(owner,revision,qpos,cameras=[{"name":cameras[0]["name"],
                        "override":override}],
                        geom_overrides=[{"geom_index":0,"position_m":[0.,0.,0.],
                                        "quaternion_wxyz":[1.,0.,0.,0.]}],
                        frame_id=100+frame_id,source_time=100.+frame_id)
                    special=client.wait_capture(handle,wait_timeout_s=30.0)
                    raw=client.read_capture_payload(special)
                    assert len(raw)==64*48*expected_bytes
                    if mode=="depth":
                        values=struct.unpack(f"<{64*48}f",raw)
                        assert all(math.isfinite(value) and value>=0 for value in values)
                    else:
                        values=struct.unpack(f"<{64*48*2}i",raw)
                        assert any(value>=0 for value in values)
                    client.release_capture_payload(special)
                    _command(connection,client.release_capture(handle)); handle=None
        _command(connection, client.release_owner(owner))
        owner = None
    finally:
        # Exact cleanup remains best-effort when the assertion being diagnosed is
        # itself a transport/process failure.
        try:
            if connection_started and connection is not None:
                try:
                    if client is not None and handle is not None:
                        client.cancel_capture(handle)
                        _command(connection, client.release_capture(handle))
                    if client is not None and owner is not None:
                        _command(connection, client.release_owner(owner))
                finally:
                    connection.close()
        finally:
            server.close()


def test_qpos_capture_preserves_owner_scene_patch(tmp_path: Path) -> None:
    """A MuJoCo qpos frame must render against the owner's patched neutral scene."""
    fixture = Path(__file__).parents[1] / "fixtures" / "architecture_reference.xml"
    mesh = Path(__file__).parents[1] / "fixtures" / "architecture_reference_mesh.obj"
    server = RenderServer.launch(binary=_BINARY, target=_TARGET, auto_port=True,
        wait=True, command="zmq", data="network", _connect_session=False,
        log_dir=str(tmp_path))
    connection = client = owner = handle = None
    try:
        connection = _open_render(server.endpoint, "network")
        client = RenderClient(connection, DataClient(connection))
        owner = _claim(client)
        installed = client.install_xml(owner, "", fixture.read_text(encoding="utf-8"),
            assets={mesh.name: mesh.read_bytes()})
        old_revision = str(installed["scene_revision"])
        described = _command(connection, client.describe_scene(owner, old_revision))
        assert described["qpos_width"] == 8
        camera = described["model_cameras"][0]["name"]
        qpos = [0.25, 0.1, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]
        selection = [{"name": camera, "override": {"mode": "real",
            "resolution": {"width": 96, "height": 64}}}]

        def capture(revision: str, frame_id: int) -> bytes:
            nonlocal handle
            handle = client.submit_qpos(owner, revision, qpos, cameras=selection,
                frame_id=frame_id, source_time=float(frame_id))
            result = client.wait_capture(handle, wait_timeout_s=30.0)
            assert result["state"] == "succeeded"
            assert result["frame"]["scene_revision"] == revision
            pixels = client.read_capture_payload(result)
            assert len(pixels) == 96 * 64 * 4
            client.release_capture_payload(result)
            _command(connection, client.release_capture(handle)); handle = None
            return pixels

        original = capture(old_revision, 1)
        patched = _command(connection, client.patch_scene(owner, old_revision, {
            "geom_surfaces": [{"geom_index": 0, "rgba": [1.0, 0.0, 0.0, 1.0]}],
        }))
        new_revision = str(patched["scene_revision"])
        assert new_revision != old_revision
        with pytest.raises((RuntimeError, URLabRPCError)):
            client.submit_qpos(owner, old_revision, qpos, cameras=selection,
                frame_id=2, source_time=2.0)
        first = capture(new_revision, 3)
        second = capture(new_revision, 4)
        assert sum(abs(a - b) for a, b in zip(original, first)) > 1000
        assert sum(abs(a - b) for a, b in zip(original, second)) > 1000
    finally:
        if connection is not None:
            try:
                if client is not None and handle is not None:
                    client.cancel_capture(handle)
                    _command(connection, client.release_capture(handle))
                if client is not None and owner is not None:
                    _command(connection, client.release_owner(owner))
            finally:
                connection.close()
        server.close()
