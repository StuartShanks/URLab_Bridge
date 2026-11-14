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

"""Live two-viewer camera-stream lifecycle against packaged viewer processes.

Two independent packaged viewers are launched, each driven by its own
``PoseStreamPublisher`` and streaming its ``front`` camera. Passive
``OutputReader`` instances on their own command sessions verify:

1. every reader receives the camera frame for each pose frame its viewer is
   fed, and readers of different viewers see different producers;
2. closing one of two readers of the same viewer leaves the other receiving;
3. replacing viewer A's source (new scene revision, new pose-stream generation,
   camera stream reconfigured) makes A's open reader raise
   ``StreamReopenRequired``; a reopened reader sees the next stream generation
   and the new revision's frames;
4. throughout, the reader of viewer B keeps receiving frames from its original
   stream generation.

Parametrized over network and shared-memory data.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import pytest

from urlab_client import (
    Connection,
    DataClient,
    OutputReader,
    PoseStreamPublisher,
    RenderServer,
    StreamReopenRequired,
    ViewerClient,
)
from urlab_client.connection import PendingResult
from urlab_client.render_client import poses_from_mjdata

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = [
    pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for live viewer lifecycle smoke"),
]

_CAMERA = "front"
_XML_V1 = """<mujoco model="two-viewer-v1">
  <worldbody>
    <light name="key" type="directional" pos="0 -1 1" dir="0 1 -1" intensity="80000"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.5 0.5 0.5 1"/>
    <camera name="front" pos="0 -0.8 0.2" xyaxes="1 0 0 0 0 1" resolution="64 48"/>
    <camera name="side" pos="0.8 0 0.2" xyaxes="0 1 0 0 0 1" resolution="64 48"/>
    <body name="box" pos="0 0 0.2">
      <geom name="box_geom" type="box" size="0.1 0.1 0.1" rgba="0.9 0.2 0.2 1"/>
    </body>
  </worldbody>
</mujoco>"""
_XML_V2 = """<mujoco model="two-viewer-v2">
  <worldbody>
    <light name="key" type="directional" pos="0 -1 1" dir="0 1 -1" intensity="80000"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.5 0.5 0.5 1"/>
    <camera name="front" pos="0 -0.8 0.2" xyaxes="1 0 0 0 0 1" resolution="64 48"/>
    <camera name="side" pos="0.8 0 0.2" xyaxes="0 1 0 0 0 1" resolution="64 48"/>
    <body name="box" pos="0 0 0.2">
      <geom name="sphere_geom" type="sphere" size="0.12" rgba="0.2 0.9 0.2 1"/>
    </body>
  </worldbody>
</mujoco>"""


def _scene_poses(xml: str) -> bytes:
    """The scene's world poses in the viewer layout: bodies, cameras, lights.

    ``poses_from_mjdata`` runs ``mj_camlight`` after ``mj_kinematics``. Kinematics
    alone leaves ``cam_xpos``/``cam_xmat`` and ``light_xpos``/``light_xdir`` zero,
    which would put the camera and the light at the origin. Lights are oriented
    with their local +X along ``light_xdir``, as the viewer expects.
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    state = poses_from_mjdata(model, data)
    rows = [np.column_stack((state[pos].reshape(-1, 3), state[quat].reshape(-1, 4)))
            for pos, quat in (("bxpos", "bxquat"), ("cxpos", "cxquat"), ("lxpos", "lxquat"))]
    return np.concatenate(rows).astype("<f8", copy=False).tobytes()


_CAPS = ("rpc", "camera_frames", "camera_rpc", "accept_model_load", "accept_input")


def _center_rgb(frame) -> tuple[float, float, float]:
    """Mean RGB of the central quarter of an rgba8 camera frame."""
    assert frame.encoding == "rgba8", frame.encoding
    w, h, stride, px = frame.width, frame.height, frame.stride_bytes, bytes(frame.pixels)
    sums, n = [0, 0, 0], 0
    for y in range(h // 4, 3 * h // 4):
        row = y * stride
        for x in range(w // 4, 3 * w // 4):
            i = row + 4 * x
            sums[0] += px[i]; sums[1] += px[i + 1]; sums[2] += px[i + 2]
            n += 1
    return tuple(s / n for s in sums)


def _assert_dominant(frame, channel: int) -> None:
    """The lit object in front of the camera shows its own colour."""
    rgb = _center_rgb(frame)
    others = [rgb[i] for i in range(3) if i != channel]
    assert rgb[channel] > 40 and rgb[channel] > 1.5 * max(others), rgb


def _settle(connection: Connection, value):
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


@dataclass
class _Viewer:
    """One packaged viewer: its owner session, pose source and camera stream."""

    endpoint: str
    data: str
    connection: Connection
    client: ViewerClient
    owner: object
    publisher: PoseStreamPublisher
    revision: str = ""
    poses: bytes = b""
    camera_stream: dict | None = None

    @classmethod
    def start(cls, endpoint: str, data: str) -> _Viewer:
        connection = _open_service(endpoint, "viewer", data)
        client = ViewerClient(connection, DataClient(connection))
        claim = client.attach_owner()
        deadline = time.monotonic() + 30.0
        while isinstance(claim, PendingResult):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{endpoint} owner attach remained pending")
            time.sleep(0.01)
            claim = client.collect_attach(claim)
        status = _settle(connection, client.owner_status())
        return cls(endpoint, data, connection, client, claim.owner, PoseStreamPublisher(),
                   revision=str(status["scene_revision"]))

    def install(self, xml: str, first_frame_id: int) -> dict:
        """Install ``xml``, bind a new pose-stream generation and stream the camera."""
        installed = self.client.install_xml(self.owner, self.revision, xml)
        self.revision = str(installed["scene_revision"])
        self.poses = _scene_poses(xml)
        source = self.publisher.commit_source(self.revision)
        _settle(self.connection, self.client.bind_stream(
            self.owner, self.revision, source,
            command_uri=self.publisher.service.command_uri, data=self.data,
        ))
        self.publish(first_frame_id)
        deadline = time.monotonic() + 10.0
        while True:
            status = _settle(self.connection, self.client.owner_status())
            if (status["stream_bound"] and not status["display_stale"]
                    and str(status["scene_revision"]) == self.revision):
                break
            if time.monotonic() >= deadline:
                raise AssertionError(f"viewer did not display revision {self.revision}: {status}")
            time.sleep(0.02)
        configured = _settle(self.connection, self.client.configure_camera_stream(
            self.owner, self.revision, _CAMERA, enabled=True, rate_hz=30.0))
        assert configured["enabled"] is True
        self.camera_stream = dict(configured["stream"])
        assert self.camera_stream["source_revision"] == self.revision
        return source

    def publish(self, frame_id: int) -> None:
        self.publisher.publish(self.poses, frame_id=frame_id, clock_epoch=0, source_time=float(frame_id))

    def close(self) -> None:
        try:
            if not self.connection.closed:
                _settle(self.connection, self.client.release_owner(self.owner))
        finally:
            self.publisher.close()
            self.connection.close()


class _Reader:
    """A passive camera reader on its own command session."""

    def __init__(self, endpoint: str, data: str) -> None:
        self.connection = _open_service(endpoint, "viewer", data)
        self.reader = OutputReader(self.connection)
        self.identity: dict = {}

    def open(self) -> dict:
        self.identity = self.reader.open_camera(_CAMERA)
        return self.identity

    def reopen(self) -> dict:
        self.reader.close()
        return self.open()

    def frame(self, frame_id: int):
        """Wait for the camera frame rendered from pose frame ``frame_id``."""
        deadline = time.monotonic() + 10.0
        seen = []
        while time.monotonic() < deadline:
            frame = self.reader.read_latest(timeout_ms=1000)
            if frame is None:
                continue
            seen.append(frame.frame_id)
            assert frame.stream_generation == self.identity["stream_generation"]
            assert frame.source_revision == self.identity["source_revision"]
            assert len(frame.pixels) == frame.stride_bytes * frame.height
            if frame.frame_id == frame_id:
                return frame
            assert frame.frame_id < frame_id, f"skipped past frame {frame_id}: {seen}"
        raise AssertionError(f"no camera frame {frame_id}; saw {seen[-10:]}")

    def expect_reopen(self) -> None:
        """Read until the reader reports that its stream was replaced."""
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                frame = self.reader.read_latest(timeout_ms=500)
            except StreamReopenRequired:
                return
            if frame is not None:
                assert frame.stream_generation == self.identity["stream_generation"]
        raise AssertionError("replaced camera stream never raised StreamReopenRequired")

    def close(self) -> None:
        self.reader.close()
        self.connection.close()


@pytest.mark.parametrize("data", ["network", "shm"])
def test_live_two_viewers_camera_reader_lifecycle(tmp_path: Path, data: str) -> None:
    farm = RenderServer.launch_pool(
        2,
        binary=_BINARY,
        target=_TARGET,
        auto_port=True,
        command="zmq",
        data=data,
        workflow="viewer",
        caps=_CAPS,
        log_dir=str(tmp_path),
    )
    viewers: list[_Viewer] = []
    readers: list[_Reader] = []
    try:
        viewer_a = _Viewer.start(farm[0].endpoint, data)
        viewers.append(viewer_a)
        viewer_b = _Viewer.start(farm[1].endpoint, data)
        viewers.append(viewer_b)
        viewer_a.install(_XML_V1, first_frame_id=1)
        viewer_b.install(_XML_V1, first_frame_id=1)

        reader_a = _Reader(viewer_a.endpoint, data)
        readers.append(reader_a)
        peer_a = _Reader(viewer_a.endpoint, data)
        readers.append(peer_a)
        reader_b = _Reader(viewer_b.endpoint, data)
        readers.append(reader_b)
        id_a, id_peer, id_b = reader_a.open(), peer_a.open(), reader_b.open()
        for reader in readers:
            assert reader.connection.selected_data == data
        assert id_a == id_peer == viewer_a.camera_stream
        assert id_b == viewer_b.camera_stream
        assert id_a["producer_boot_id"] != id_b["producer_boot_id"]
        assert id_a["source_revision"] == viewer_a.revision
        generation_b = id_b["stream_generation"]

        # 1. Every reader receives its viewer's current and next frames.
        for reader in readers:
            first = reader.frame(1)
            assert first.camera_name == _CAMERA
            _assert_dominant(first, 0)
        viewer_a.publish(2)
        viewer_b.publish(2)
        frame_a, frame_peer = reader_a.frame(2), peer_a.frame(2)
        assert frame_a.stream_id == frame_peer.stream_id
        assert frame_a.source_time == frame_peer.source_time == 2.0
        assert reader_b.frame(2).producer_boot_id == id_b["producer_boot_id"]

        # 2. Closing one reader of viewer A leaves the other one receiving.
        peer_a.close()
        readers.remove(peer_a)
        viewer_a.publish(3)
        assert reader_a.frame(3).source_time == 3.0

        # 3. Replace viewer A's source: the open reader must be told to reopen.
        source_a2 = viewer_a.install(_XML_V2, first_frame_id=4)
        assert source_a2["stream_generation"] == 2
        assert viewer_a.camera_stream["stream_generation"] > id_a["stream_generation"]
        reader_a.expect_reopen()

        # 4. Viewer B is untouched by A's replacement.
        viewer_b.publish(3)
        frame_b3 = reader_b.frame(3)
        assert frame_b3.stream_generation == generation_b
        _assert_dominant(frame_b3, 0)
        assert frame_b3.source_revision == id_b["source_revision"]

        reopened = reader_a.reopen()
        assert reopened == viewer_a.camera_stream
        assert reopened["stream_generation"] == id_a["stream_generation"] + 1
        assert reopened["source_revision"] == viewer_a.revision != id_a["source_revision"]
        assert reopened["producer_boot_id"] == id_a["producer_boot_id"]
        frame_a4 = reader_a.frame(4)
        assert frame_a4.scene_revision == viewer_a.revision
        _assert_dominant(frame_a4, 1)
        viewer_a.publish(5)
        assert reader_a.frame(5).source_time == 5.0

        viewer_b.publish(4)
        assert reader_b.frame(4).stream_generation == generation_b
    finally:
        for reader in readers:
            reader.close()
        for viewer in viewers:
            viewer.close()
        farm.close()
    for server in farm:
        assert not server.is_alive()
