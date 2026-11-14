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

"""External typed neutral-source smoke; contains no MuJoCo model or kinematics path."""
from __future__ import annotations

import hashlib
import os
import struct
import time
from dataclasses import replace
from pathlib import Path

import pytest

from urlab_client import Connection, DataClient, RenderClient, RenderServer
from urlab_client.connection import PendingResult
from urlab_client.errors import URLabRPCError

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for external neutral render smoke")


def _wait(connection: Connection, value):
    deadline = time.monotonic() + 30.0
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{value.ticket.op} remained pending")
        time.sleep(0.01)
        value = connection.execute(value.ticket)
    return value


def _open(endpoint: str, data: str) -> Connection:
    deadline = time.monotonic() + 30.0
    while True:
        connection = Connection(endpoint, data=data, timeout_ms=30_000)
        connection.connect()
        if "render" in connection.metadata.services:
            return connection
        connection.close()
        if time.monotonic() >= deadline:
            raise TimeoutError("render service was not advertised")
        time.sleep(0.05)


def _upload(connection: Connection, data_client: DataClient, content: bytes):
    def data_wait(value):
        deadline = time.monotonic() + 30.0
        while isinstance(value, PendingResult):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{value.ticket.op} remained pending")
            time.sleep(0.01)
            value = data_client.collect(value)
        return value
    upload = data_wait(data_client.begin_bytes(content))
    limit = data_client.limits.max_chunk_bytes
    for offset in range(0, len(content), limit):
        data_wait(data_client.write(upload, offset, content[offset:offset + limit]))
    return data_wait(data_client.commit(upload))


@pytest.mark.parametrize("command,data,scene_kind", [
    pytest.param("grpc", "network", "lit", id=f"{_TARGET}-grpc-network-lit"),
    pytest.param("zmq", "network", "lit", id=f"{_TARGET}-zmq-network-lit"),
    pytest.param("zmq", "shm", "lit", id=f"{_TARGET}-zmq-shm-lit"),
    pytest.param("zmq", "network", "emission_no_light_probe",
                 id=f"{_TARGET}-zmq-network-emission-no-light-probe"),
])
def test_neutral_cartesian_rgb_capture_without_physics_model(
    tmp_path: Path, command: str, data: str, scene_kind: str,
) -> None:
    # One packed immutable blob backs both a 1x1 RGBA texture and initial poses.
    texture = bytes((255, 4, 4, 255))
    poses = [
        (0, 0, 0, 1, 0, 0, 0),       # world body
        (-.60, 0, -3, 1, 0, 0, 0),   # solid sphere
        (.60, 0, -3, 1, 0, 0, 0),    # textured sphere
        (0, 0, -3, 1, 0, 0, 0),      # green sphere
        (0, 0, 0, 1, 0, 0, 0),       # RH optical camera, looking -Z
        (0, 0, -1.5, 1, 0, 0, 0),    # white point light
    ]
    if scene_kind == "emission_no_light_probe":
        poses = poses[:-1]
    pose_bytes = b"".join(struct.pack("<7d", *pose) for pose in poses)
    topology = struct.pack("<3I", 0, 1, 2)
    offscreen = struct.pack("<9f", 1000, 0, -250, 1020, 0, -250, 1000, 20, -250)
    onscreen = struct.pack("<9f", -35, -35, -250, 35, -35, -250, 0, 35, -250)
    dynamic_offset = len(texture) + len(pose_bytes)
    packed = texture + pose_bytes
    if scene_kind == "lit":
        packed += topology + offscreen + onscreen

    server = RenderServer.launch(binary=_BINARY, target=_TARGET, auto_port=True,
                                 wait=True, command=command, data=data,
                                 _connect_session=False, log_dir=str(tmp_path))
    connection = client = owner = handle = result = descriptor = None
    try:
        connection = _open(server.endpoint, data)
        data_client = DataClient(connection)
        client = RenderClient(connection, data_client)
        claim = client.attach_owner()
        while isinstance(claim, PendingResult):
            claim = client.collect_attach(claim)
        owner = claim.owner
        descriptor = _upload(connection, data_client, packed)
        payload = {"blob_id": descriptor.blob_id, "sha256": hashlib.sha256(packed).hexdigest()}
        view = lambda offset, length: {"payload": payload, "byte_offset": offset,
                                       "byte_length": length}
        identity_pose = {"position_m": [0.0, 0.0, 0.0],
                         "rotation_wxyz": [1.0, 0.0, 0.0, 0.0]}
        source = {
            "format": "neutral",
            "bodies": [{"name": "world"}, {"name": "solid"}, {"name": "textured"},
                       {"name": "green"}],
            "geoms": [{"body_index": 1, "name": "solid red sphere", "group": 0,
                       "kind": "sphere", "body_local_pose": identity_pose,
                       "size": [0.20], "surface": {"material_index": 0,
                                                     "rgba": [1.0, .01, .01, 1.0]}},
                      {"body_index": 2, "name": "textured red sphere", "group": 0,
                       "kind": "sphere", "body_local_pose": identity_pose,
                       "size": [0.20], "surface": {"material_index": 1,
                                                     "rgba": [1.0, 1.0, 1.0, 1.0]}},
                      {"body_index": 3, "name": "green sphere", "group": 0,
                       "kind": "sphere", "body_local_pose": identity_pose,
                       "size": [0.20], "surface": {"material_index": 2,
                                                     "rgba": [.01, 1.0, .01, 1.0]}}],
            "meshes": [],
            "textures": [{"name": "red", "width": 1, "height": 1,
                          "rgba8": view(0, len(texture))}],
            "materials": [{"name": "solid red", "rgba": [1.0, .01, .01, 1.0],
                           "emission": 0.0,
                           "roughness": 1.0,
                           "texture_roles": {}},
                          {"name": "textured red", "rgba": [1.0, 1.0, 1.0, 1.0],
                           "emission": (3.0 if scene_kind == "emission_no_light_probe" else 0.0),
                           "roughness": 1.0,
                           "texture_roles": {"rgb": 0}},
                          {"name": "green", "rgba": ([1.0, .01, .01, 1.0]
                                                       if scene_kind == "emission_no_light_probe"
                                                       else [.01, 1.0, .01, 1.0]),
                           "emission": 0.0,
                           "roughness": 1.0, "texture_roles": {}}],
            "lights": [] if scene_kind == "emission_no_light_probe" else [{"name": "key", "kind": "point", "enabled": True,
                        "color_rgb": [1.0, 1.0, 1.0],
                        "intensity": 2500.0,
                        "cast_shadows": True, "range_m": 10.0,
                        "source_radius_m": 0.1, "inner_cone_degrees": 0.0,
                        "outer_cone_degrees": 0.0}],
            "model_cameras": [{"canonical_name": "neutral-camera", "mode": "real",
                               "resolution": {"width": 96, "height": 64},
                               "projection": "orthographic",
                               "orthographic_width_m": 4.0,
                               "clip_near_m": 0.02, "clip_far_m": 10.0}],
            "initial_frame": {"frame_id": 0, "clock_epoch": 1,
                              "has_source_time": True, "source_time": 0.0,
                              "poses": view(len(texture), len(pose_bytes))},
        }
        offscreen_visualization = onscreen_visualization = None
        if scene_kind == "lit":
            topology_view = view(dynamic_offset, len(topology))
            offscreen_view = view(dynamic_offset + len(topology), len(offscreen))
            onscreen_view = view(dynamic_offset + len(topology) + len(offscreen), len(onscreen))
            source["deformable_surfaces"] = [{"material_index": 0,
                "rgba": [1.0, 0.0, 0.0, 1.0]}]
            source["deformables"] = [{"name": "cloth", "vertex_count": 3,
                "triangles": topology_view, "surface_index": 0}]
            source["visualization"] = {"features": ["deformables", "debug_meshes"]}
            offscreen_visualization = {"deformables": [{"name": "cloth",
                "vertex_positions_cm": offscreen_view}]}
            onscreen_visualization = {"deformables": [{"name": "cloth",
                "vertex_positions_cm": onscreen_view}],
                "debug_meshes": [{"name": "triangle", "rgba": [0.0, 0.0, 1.0, 1.0],
                    "positions_cm": onscreen_view, "triangles": topology_view}]}
            source["initial_frame"]["visualization"] = offscreen_visualization
        installed = _wait(connection, client.install_neutral(owner, "", source))
        revision = str(installed["scene_revision"])
        described = _wait(connection, client.describe_scene(owner, revision))
        assert described["supports_qpos"] is False
        assert tuple(described["body_names"]) == (
            "world", "solid", "textured", "green")

        # Diagnostic-only probe: distinguish a bad material graph from capture
        # that races the editor's asynchronous shader finalization.
        if delay_s := os.environ.get("URLAB_TEST_CAPTURE_DELAY_S"):
            time.sleep(float(delay_s))

        handle = client.submit_cartesian(
            owner, revision, poses, cameras=[{"name": "neutral-camera", "override": {
                "mode": "real", "resolution": {"width": 96, "height": 64}}}],
            visualization=offscreen_visualization,
            frame_id=1, clock_epoch=1, source_time=1.0,
        )
        result = client.wait_capture(handle, wait_timeout_s=30.0)
        assert result["state"] == "succeeded"
        pixels = client.read_capture_payload(result)
        camera = result["materialization"]["cameras"][0]
        assert camera["mode"] == "real"
        assert camera["optics"]["resolution"] == {"width": 96, "height": 64}
        assert len(pixels) == 96 * 64 * 4
        from urlab_client.camera_monitor_feed import publish_camera_preview
        publish_camera_preview(
            pixels, 96, 64, source=f"neutral-{scene_kind}", camera=str(camera["name"]),
            mode=str(camera["mode"]), transport=f"{command}+{data}", frame=1,
        )
        red = sum(pixels[index] > pixels[index + 1] + 30 and
                  pixels[index] > pixels[index + 2] + 30
                  for index in range(0, len(pixels), 4))
        green = sum(pixels[index + 1] > pixels[index] + 30 and
                    pixels[index + 1] > pixels[index + 2] + 30
                    for index in range(0, len(pixels), 4))
        red_halves = [0, 0]
        for pixel_index in range(96 * 64):
            index = pixel_index * 4
            if (pixels[index] > pixels[index + 1] + 30 and
                    pixels[index] > pixels[index + 2] + 30):
                red_halves[(pixel_index % 96) >= 48] += 1
        channels = tuple(max(pixels[channel::4]) for channel in range(3))
        unique_rgb = len({bytes(pixels[index:index + 3]) for index in range(0, len(pixels), 4)})
        if scene_kind == "emission_no_light_probe":
            assert red_halves[1] > 10, (red, red_halves, channels, unique_rgb)
        else:
            assert min(red_halves) > 10, (red, red_halves, channels, unique_rgb,
                                        pixels[(32 * 96 + 24) * 4:(32 * 96 + 24) * 4 + 4],
                                        pixels[(32 * 96 + 72) * 4:(32 * 96 + 72) * 4 + 4])
        assert red < 96 * 64 - 10, (red, red_halves, channels, unique_rgb,
                                               pixels[(32 * 96 + 48) * 4:(32 * 96 + 48) * 4 + 4])
        background = sum(max(pixels[index:index + 3]) < 12
                         for index in range(0, len(pixels), 4))
        if scene_kind == "emission_no_light_probe":
            assert green < 10, (green, channels, unique_rgb)
        else:
            assert green > 10, (green, channels, unique_rgb)
        assert background > 10, (background, channels, unique_rgb)

        if scene_kind == "lit":
            with pytest.raises(URLabRPCError):
                _wait(connection, client.patch_scene(replace(owner, _token="invalid-token"),
                    revision, {"environment": {"ambient_intensity": 0.2}}))
            # A rejected late patch item cannot mutate an earlier valid item.
            with pytest.raises(URLabRPCError):
                _wait(connection, client.patch_scene(owner, revision, {
                    "materials": [{"material_index": 2, "rgba": [0.01, 0.01, 1.0, 1.0]}],
                    "lights": [{"name": "missing-light", "intensity": 100.0}],
                }))
            assert _wait(connection, client.describe_scene(owner, revision))["supports_qpos"] is False

            baseline = pixels
            client.release_capture_payload(result)
            _wait(connection, client.release_capture(handle)); handle = None
            handle = client.submit_cartesian(owner, revision, poses,
                cameras=[{"name": "neutral-camera", "override": {
                    "mode": "real", "resolution": {"width": 96, "height": 64}}}],
                visualization=onscreen_visualization,
                frame_id=2, clock_epoch=1, source_time=2.0)
            result = client.wait_capture(handle, wait_timeout_s=30.0)
            assert result["state"] == "succeeded"
            dynamic_pixels = client.read_capture_payload(result)
            assert sum(abs(a - b) for a, b in zip(baseline, dynamic_pixels)) > 1000
            client.release_capture_payload(result)
            _wait(connection, client.release_capture(handle)); handle = None
            patched = _wait(connection, client.patch_scene(owner, revision, {
                "materials": [{"material_index": 2, "rgba": [0.01, 0.01, 1.0, 1.0]}],
                "geom_surfaces": [{"geom_index": 2, "rgba": [0.01, 0.01, 1.0, 1.0]}],
                "lights": [{"name": "key", "intensity": 1800.0}],
                "environment": {"ambient_intensity": 0.1},
            }))
            next_revision = str(patched["scene_revision"])
            assert next_revision != revision
            with pytest.raises(URLabRPCError):
                _wait(connection, client.patch_scene(owner, revision,
                    {"environment": {"ambient_intensity": 0.2}}))
            revision = next_revision
            for frame_id in (3, 4):
                handle = client.submit_cartesian(owner, revision, poses,
                    cameras=[{"name": "neutral-camera", "override": {
                        "mode": "real", "resolution": {"width": 96, "height": 64}}}],
                    visualization=onscreen_visualization,
                    frame_id=frame_id, clock_epoch=1, source_time=float(frame_id))
                result = client.wait_capture(handle, wait_timeout_s=30.0)
                assert result["state"] == "succeeded"
                assert result["frame"]["scene_revision"] == revision
                patched_pixels = client.read_capture_payload(result)
                assert sum(abs(a - b) for a, b in zip(baseline, patched_pixels)) > 1000
                client.release_capture_payload(result)
                _wait(connection, client.release_capture(handle)); handle = None
            result = None

        if scene_kind == "emission_no_light_probe":
            # Reinstall the same named/indexed geometry with only its material's
            # emission changed.  This compares one object at emission 0 then 3
            # in the same no-light camera, avoiding cross-object lighting or
            # projection differences as an explanation for the result.
            zero_pixels = pixels
            client.release_capture_payload(result)
            _wait(connection, client.release_capture(handle)); handle = None
            source["materials"][0]["emission"] = 3.0
            installed = _wait(connection, client.install_neutral(owner, revision, source))
            revision = str(installed["scene_revision"])
            handle = client.submit_cartesian(
                owner, revision, poses, cameras=[{"name": "neutral-camera", "override": {
                    "mode": "real", "resolution": {"width": 96, "height": 64}}}],
                frame_id=2, clock_epoch=1, source_time=2.0,
            )
            result = client.wait_capture(handle, wait_timeout_s=30.0)
            assert result["state"] == "succeeded"
            emission_pixels = client.read_capture_payload(result)

            def left_red_quantile(image: bytes) -> int:
                values = sorted(image[(y * 96 + x) * 4]
                                for y in range(22, 43) for x in range(13, 36))
                return values[(len(values) * 9) // 10]

            emission_zero_red = left_red_quantile(zero_pixels)
            emission_three_red = left_red_quantile(emission_pixels)
            assert emission_three_red > emission_zero_red + 20, (
                emission_zero_red, emission_three_red,
                tuple(max(emission_pixels[channel::4]) for channel in range(3)))
        if result is not None:
            client.release_capture_payload(result)
        if handle is not None:
            _wait(connection, client.release_capture(handle)); handle = None
        _wait(connection, data_client.release(descriptor)); descriptor = None
        _wait(connection, client.release_owner(owner)); owner = None
    finally:
        if connection is not None:
            try:
                if client is not None and handle is not None:
                    client.cancel_capture(handle)
                    _wait(connection, client.release_capture(handle))
                if descriptor is not None:
                    _wait(connection, DataClient(connection).release(descriptor))
                if client is not None and owner is not None:
                    _wait(connection, client.release_owner(owner))
            finally:
                connection.close()
        server.close()
