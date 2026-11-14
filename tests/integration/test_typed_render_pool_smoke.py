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

"""Opt-in two-process typed RenderPool smoke over ZMQ network data."""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from urlab_client import RenderPoolError, RenderServer
from urlab_client.camera_monitor_feed import publish_camera_preview
from urlab_farm import launcher

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = pytest.mark.skipif(
    not _BINARY, reason="set URLAB_RENDER_SERVER for external render-pool smoke"
)


def _scene_pixel_evidence(data: bytes, width: int, height: int) -> tuple[int, int, int]:
    assert len(data) == width * height * 4
    assert all(data[index] == 255 for index in range(3, len(data), 4))
    blue = orange = background = 0
    for index in range(0, len(data), 4):
        red, green, value_blue = data[index:index + 3]
        if value_blue > red + 30 and value_blue > green + 20:
            blue += 1
        elif red > green + 20 and green > value_blue + 20:
            orange += 1
        else:
            background += 1
    return blue, orange, background


def test_two_worker_pool_parallel_named_camera_capture(tmp_path: Path) -> None:
    fixture_dir = Path(__file__).parents[1] / "fixtures"
    xml = (fixture_dir / "robot_workbench.xml").read_text(encoding="utf-8")

    with RenderServer.launch_pool(
        2,
        binary=_BINARY,
        target=_TARGET,
        auto_port=True,
        wait=True,
        command="zmq",
        data="network",
        log_dir=str(tmp_path),
    ) as farm:
        pool = farm.pool(data="network")
        revisions = pool.install_xml(xml)
        assert set(revisions) == set(farm.endpoints)
        described = pool.describe_scenes()
        for endpoint, scene in described.items():
            assert scene["scene_revision"] == revisions[endpoint]
            assert [camera["name"] for camera in scene["model_cameras"]][:2] == [
                "hero", "overhead",
            ]

        frame_id = 41
        qpos = tuple(math.radians(value) for value in (18, -28, -52, 22)) + (
            0.54, -0.22, 0.68, 1, 0, 0, 0,
            0.82, 0.36, 0.69, 1, 0, 0, 0,
            0.12, -0.48, 0.72, 1, 0, 0, 0,
        )
        capture = pool.submit_qpos(
            qpos,
            cameras=[
                {"name": "hero", "override": {
                    "mode": "real", "resolution": {"width": 96, "height": 64},
                }},
                {"name": "overhead", "override": {
                    "mode": "real", "resolution": {"width": 96, "height": 64},
                }},
            ],
            frame_id=frame_id,
        )
        assert len(capture.parts) == 2
        assert {part.endpoint for part in capture.parts} == set(farm.endpoints)
        results = pool.collect(capture, wait_timeout_s=30.0)
        assert set(results) == {"hero", "overhead"}
        assert {value.endpoint for value in results.values()} == set(farm.endpoints)
        evidence = [0, 0, 0]
        for result in results.values():
            assert result.frame["frame_id"] == frame_id
            assert result.frame["scene_revision"] == revisions[result.endpoint]
            assert result.metadata["mode"] == "real"
            publish_camera_preview(
                result.data, 96, 64, source="robot_workbench.xml",
                camera=str(result.metadata["name"]), mode="real",
                transport="zmq/network", frame=frame_id,
            )
            pixels = result.data
            chromatic = sum(max(pixels[index:index + 3]) - min(pixels[index:index + 3]) > 20
                            for index in range(0, len(pixels), 4))
            distinct = len({bytes(pixels[index:index + 3]) for index in range(0, len(pixels), 4)})
            assert chromatic > 100 and distinct > 100, (
                result.metadata["name"], chromatic, distinct)
            for index, count in enumerate(_scene_pixel_evidence(result.data, 96, 64)):
                evidence[index] += count
        assert all(count > 10 for count in evidence), tuple(evidence)

        # Abruptly kill the exact owned process group, including a staged shell
        # launcher's native child. The helper refuses unowned/current groups.
        dead=farm.servers[0]
        assert dead._process is not None and dead.process_group == dead.pid
        assert launcher.kill_owned_process_group(
            dead._process, dead.process_group, force=True
        )
        with pytest.raises(RenderPoolError):
            pool.describe_scenes()

    with RenderServer.launch_pool(2,binary=_BINARY,target=_TARGET,auto_port=True,
            wait=True,command="zmq",data="network",log_dir=str(tmp_path/"restart")) as replacement:
        restarted=replacement.pool(data="network")
        revisions=restarted.install_xml(xml)
        assert set(revisions)==set(replacement.endpoints)
        assert all(scene["scene_revision"]==revisions[endpoint]
                   for endpoint,scene in restarted.describe_scenes().items())
