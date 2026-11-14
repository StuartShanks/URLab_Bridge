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

"""Live packaged verification for L1, L3, L4, L6 on URLabTest.sh."""
from __future__ import annotations

import os
import struct
import time
from pathlib import Path

import pytest

from urlab_client import (
    Connection,
    DataClient,
    OutputReader,
    PoseStreamPublisher,
    RenderClient,
    RenderServer,
    StreamReopenRequired,
    ViewerClient,
)
from urlab_client.connection import PendingResult
from urlab_client.errors import URLabRPCError

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = [
    pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for external render smoke"),
]


def _wait_cmd(connection: Connection, value):
    deadline = time.monotonic() + 30.0
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{value.ticket.op} remained pending")
        time.sleep(0.01)
        value = connection.execute(value.ticket)
    return value


def _open_service(endpoint: str, service: str, data: str) -> Connection:
    deadline = time.monotonic() + 30.0
    while True:
        connection = Connection(endpoint, data=data, timeout_ms=30_000)
        connection.connect()
        if service in connection.metadata.services:
            return connection
        connection.close()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{endpoint} did not advertise {service}")
        time.sleep(0.05)


def test_live_render_history_nearest_selection_l6(tmp_path: Path) -> None:
    """L6: Out-of-order source_time captures return nearest <= target_time, not latest inserted."""
    fixture = Path(__file__).parents[1] / "fixtures" / "architecture_reference.xml"
    mesh = fixture.parent / "architecture_reference_mesh.obj"
    xml = fixture.read_text(encoding="utf-8")
    assets = {mesh.name: mesh.read_bytes()}

    server = RenderServer.launch(
        binary=_BINARY,
        target=_TARGET,
        auto_port=True,
        wait=True,
        command="zmq",
        data="shm",
        _connect_session=False,
        log_dir=str(tmp_path),
    )
    connection = None
    try:
        connection = _open_service(server.endpoint, "render", "shm")
        client = RenderClient(connection, DataClient(connection))
        claim = client.attach_owner()
        while isinstance(claim, PendingResult):
            claim = client.collect_attach(claim)
        owner = claim.owner

        installed = client.install_xml(owner, "", xml, assets=assets)
        revision = str(installed["scene_revision"])
        described = _wait_cmd(connection, client.describe_scene(owner, revision))
        camera = described["model_cameras"][0]["name"]
        selection = [{"name": camera, "override": {"mode": "real", "resolution": {"width": 64, "height": 48}}}]

        # Submit three captures out of source_time order:
        # frame_id=1 @ source_time=1.0
        # frame_id=2 @ source_time=3.0
        # frame_id=3 @ source_time=2.0 (inserted LAST, after 3.0)
        submissions = [
            (1, 1.0, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            (2, 3.0, [0.7, 0.3, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]),
            (3, 2.0, [-0.6, -0.3, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0]),
        ]
        handles = []
        pixels_by_frame = {}
        cam_config_id = None
        geom_config_id = None
        for frame_id, src_time, qpos in submissions:
            h = client.submit_qpos(
                owner, revision, qpos, cameras=selection,
                frame_id=frame_id, source_time=src_time,
            )
            res = client.wait_capture(h, wait_timeout_s=30.0)
            assert res["state"] == "succeeded"
            pixels_by_frame[frame_id] = client.read_capture_payload(res)
            cam_config_id = res["materialization"]["cameras"][0]["configuration_id"]
            geom_config_id = h.geometry_configuration_id
            client.release_capture_payload(res)
            handles.append(h)

        # Query target_time=2.5 -> should select frame_id=3 (source_time=2.0), not frame_id=2 (3.0)
        q25 = client.query_capture_history(
            owner, revision, geometry_configuration_id=geom_config_id,
            cameras=[{"name": camera, "configuration_id": cam_config_id}],
            target_time=2.5, clock_epoch=0,
        )
        while isinstance(q25, PendingResult):
            q25 = client.collect_capture_handle(q25, owner)
        res25 = client.wait_capture(q25, wait_timeout_s=30.0)
        assert res25["state"] == "succeeded"
        assert res25["frame"]["frame_id"] == 3
        assert res25["frame"]["source_time"] == pytest.approx(2.0)
        assert client.read_capture_payload(res25) == pixels_by_frame[3]
        client.release_capture_payload(res25)
        _wait_cmd(connection, client.release_capture(q25))

        # Query target_time=1.5 -> should select frame_id=1 (source_time=1.0), NOT latest inserted frame_id=3 (2.0)!
        q15 = client.query_capture_history(
            owner, revision, geometry_configuration_id=geom_config_id,
            cameras=[{"name": camera, "configuration_id": cam_config_id}],
            target_time=1.5, clock_epoch=0,
        )
        while isinstance(q15, PendingResult):
            q15 = client.collect_capture_handle(q15, owner)
        res15 = client.wait_capture(q15, wait_timeout_s=30.0)
        assert res15["state"] == "succeeded"
        assert res15["frame"]["frame_id"] == 1
        assert res15["frame"]["source_time"] == pytest.approx(1.0)
        assert client.read_capture_payload(res15) == pixels_by_frame[1]
        client.release_capture_payload(res15)
        _wait_cmd(connection, client.release_capture(q15))

        for h in handles:
            _wait_cmd(connection, client.release_capture(h))
        _wait_cmd(connection, client.release_owner(owner))
    finally:
        if connection is not None:
            connection.close()
        server.close()


@pytest.mark.parametrize("data", ["shm", "network"])
def test_live_viewer_streams_l1_l3_l4(tmp_path: Path, data: str) -> None:
    """L1, L3, L4 against a live packaged viewer process over SHM and network."""
    xml_v1 = """<mujoco model="viewer-stream-v1">
      <worldbody>
        <light name="key" pos="0 -1 1"/>
        <camera name="front" pos="0 -0.8 0.2" xyaxes="1 0 0 0 0 1" resolution="64 48"/>
        <camera name="huge" pos="0 -0.8 0.2" xyaxes="1 0 0 0 0 1" resolution="2048 2048"/>
        <body name="box" pos="0 0 0.2">
          <geom name="box_geom" type="box" size="0.1 0.1 0.1" rgba="0.9 0.2 0.2 1"/>
        </body>
      </worldbody>
    </mujoco>"""
    xml_v2 = """<mujoco model="viewer-stream-v2">
      <worldbody>
        <light name="key" pos="0 -1 1"/>
        <camera name="front" pos="0 -0.8 0.2" xyaxes="1 0 0 0 0 1" resolution="64 48"/>
        <body name="box" pos="0 0 0.2">
          <geom name="sphere_geom" type="sphere" size="0.12" rgba="0.2 0.9 0.2 1"/>
        </body>
      </worldbody>
    </mujoco>"""

    server = RenderServer.launch(
        binary=_BINARY,
        target=_TARGET,
        auto_port=True,
        wait=True,
        command="zmq",
        data=data,
        workflow="viewer",
        caps=("rpc", "camera_frames", "camera_rpc", "accept_model_load", "accept_input"),
        _connect_session=False,
        log_dir=str(tmp_path),
    )
    connection = None
    publisher = PoseStreamPublisher()
    try:
        connection = _open_service(server.endpoint, "viewer", data)
        viewer = ViewerClient(connection, DataClient(connection))
        claim = viewer.attach_owner()
        while isinstance(claim, PendingResult):
            claim = viewer.collect_attach(claim)
        owner = claim.owner

        status0 = _wait_cmd(connection, viewer.owner_status())
        prior_rev = str(status0["scene_revision"])
        installed1 = viewer.install_xml(owner, prior_rev, xml_v1)
        rev1 = str(installed1["scene_revision"])

        # L3: Configuring 2048x2048 RGBA camera (> 16 MiB capacity) is rejected with a clear error.
        with pytest.raises(URLabRPCError) as exc_info:
            _wait_cmd(connection, viewer.configure_camera_stream(owner, rev1, "huge", enabled=True))
        assert exc_info.value.code == "camera_invalid"
        assert "2048x2048" in str(exc_info.value)

        # L4: Publish pose frame with integer source_time=0 and verify live viewer accepts it.
        # xml_v1 has nbody=2 (world + box), ncam=2 (front + huge), nlight=1 (key) -> 5 poses.
        pose_5 = struct.pack("<35d", *([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] * 5))
        pub_id1 = publisher.commit_source(rev1)
        _wait_cmd(
            connection,
            viewer.bind_stream(
                owner, rev1, pub_id1, command_uri=publisher.service.command_uri, data=data,
            ),
        )
        publisher.publish(pose_5, frame_id=1, clock_epoch=0, source_time=0)  # int 0!

        deadline = time.monotonic() + 10.0
        while True:
            st = _wait_cmd(connection, viewer.owner_status())
            if st["stream_bound"] and not st["display_stale"]:
                break
            if time.monotonic() >= deadline:
                raise AssertionError(f"viewer did not accept int source_time=0 frame: {st}")
            time.sleep(0.02)

        # Enable front camera stream on rev1 and read a live frame via OutputReader
        _wait_cmd(
            connection,
            viewer.configure_camera_stream(owner, rev1, "front", enabled=True, rate_hz=30.0),
        )
        cam_reader1 = OutputReader(connection)
        try:
            cam_id1 = cam_reader1.open_camera("front")
            assert cam_id1["stream_generation"] == 1
            cam_frame1 = cam_reader1.read_latest(timeout_ms=5000)
            assert cam_frame1 is not None
            assert cam_frame1.frame_id == 1
            assert cam_frame1.has_source_time is True
            assert cam_frame1.source_time == 0.0
        finally:
            cam_reader1.close()

        # Also open a pose OutputReader on rev1 (for ZMQ network, this tests idle repeat to late subscriber!)
        pose_conn = Connection(publisher.service.command_uri, data=data)
        pose_conn.connect()
        pose_reader1 = OutputReader(pose_conn)
        try:
            pose_reader1.open()
            pf1 = pose_reader1.read_latest(timeout_ms=2000)
            assert pf1 is not None and pf1.frame_id == 1 and pf1.source_time == 0.0

            # L1: Scene change (rev1 -> rev2).
            installed2 = viewer.install_xml(owner, rev1, xml_v2)
            rev2 = str(installed2["scene_revision"])
            pub_id2 = publisher.commit_source(rev2)
            assert pub_id2["stream_generation"] == 2

            # A new pose reader opened right after commit_source (before any rev2 frame is published)
            # must NOT raise StreamReopenRequired!
            pose_reader2 = OutputReader(pose_conn)
            try:
                pose_reader2.open()
                assert pose_reader2.read_latest(timeout_ms=50) is None

                # Bind viewer to rev2 and publish a rev2 frame (xml_v2 has nbody=2, ncam=1, nlight=1 -> 4 poses)
                pose_4 = struct.pack("<28d", *([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] * 4))
                _wait_cmd(
                    connection,
                    viewer.bind_stream(
                        owner, rev2, pub_id2, command_uri=publisher.service.command_uri, data=data,
                    ),
                )
                _wait_cmd(
                    connection,
                    viewer.configure_camera_stream(owner, rev2, "front", enabled=True, rate_hz=30.0),
                )
                cam_reader2 = OutputReader(connection)
                try:
                    cam_id2 = cam_reader2.open_camera("front")
                    assert cam_id2["stream_generation"] == 2
                    publisher.publish(pose_4, frame_id=2, clock_epoch=0, source_time=1)
                    pf2 = pose_reader2.read_latest(timeout_ms=2000)
                    assert pf2 is not None and pf2.frame_id == 2 and pf2.stream_generation == 2
                    with pytest.raises(StreamReopenRequired):
                        pose_reader1.read_latest(timeout_ms=1500)
                    cam_deadline = time.monotonic() + 5.0
                    cam_frame2 = None
                    while time.monotonic() < cam_deadline:
                        f = cam_reader2.read_latest(timeout_ms=1000)
                        if f is not None:
                            assert f.stream_generation == 2
                            assert f.source_revision == rev2
                            if f.frame_id == 2:
                                cam_frame2 = f
                                break
                    assert cam_frame2 is not None and cam_frame2.frame_id == 2 and cam_frame2.source_time == 1.0
                finally:
                    cam_reader2.close()
            finally:
                pose_reader2.close()
        finally:
            pose_reader1.close()
            pose_conn.close()

        _wait_cmd(connection, viewer.release_owner(owner))
    finally:
        publisher.close()
        if connection is not None:
            connection.close()
        server.close()
