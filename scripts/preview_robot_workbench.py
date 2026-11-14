#!/usr/bin/env python3
"""Render the reusable robot-workbench hero camera through the typed service."""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

from urlab_client import Connection, DataClient, RenderClient, RenderServer
from urlab_client.camera_monitor_feed import publish_camera_preview
from urlab_client.connection import PendingResult


def wait(connection: Connection, value):
    deadline = time.monotonic() + 30.0
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{value.ticket.op} remained pending")
        time.sleep(0.01)
        value = connection.execute(value.ticket)
    return value


def main() -> None:
    fixture = Path(__file__).parents[1] / "tests" / "fixtures" / "robot_workbench.xml"
    binary = os.environ["URLAB_RENDER_SERVER"]
    target = os.environ.get("URLAB_RENDER_TARGET", "editor")
    server = RenderServer.launch(
        binary=binary, target=target, project=os.environ.get("URLAB_UPROJECT"),
        auto_port=True, wait=True, command="grpc", data="network",
        _connect_session=False,
    )
    connection = client = owner = handle = result = None
    try:
        connection = Connection(server.endpoint, data="network", timeout_ms=30_000)
        connection.connect()
        client = RenderClient(connection, DataClient(connection))
        attached = client.attach_owner()
        while isinstance(attached, PendingResult):
            attached = client.collect_attach(attached)
        owner = attached.owner
        installed = wait(connection, client.install_xml(owner, "", fixture.read_text()))
        revision = str(installed["scene_revision"])
        described = wait(connection, client.describe_scene(owner, revision))
        print("lights:", tuple(described["light_names"]))
        print("cameras:", tuple(camera["name"] for camera in described["model_cameras"]))
        qpos = [math.radians(value) for value in (18, -28, -52, 22)]
        qpos += [0.54, -0.22, 0.68, 1, 0, 0, 0]
        qpos += [0.82, 0.36, 0.69, 1, 0, 0, 0]
        qpos += [0.12, -0.48, 0.72, 1, 0, 0, 0]
        if len(qpos) != int(described["qpos_width"]):
            raise RuntimeError(f"fixture qpos width changed: {described['qpos_width']}")
        handle = client.submit_qpos(
            owner, revision, qpos,
            cameras=[{"name": "hero", "override": {
                "mode": "real", "resolution": {"width": 800, "height": 600}}}],
            frame_id=1,
        )
        result = client.wait_capture(handle, wait_timeout_s=30.0)
        if result["state"] != "succeeded":
            raise RuntimeError(f"capture failed: {result}")
        pixels = client.read_capture_payload(result)
        camera = result["materialization"]["cameras"][0]
        resolution = camera["optics"]["resolution"]
        publish_camera_preview(
            pixels, int(resolution["width"]), int(resolution["height"]),
            source="robot-workbench", camera=str(camera["name"]), mode=str(camera["mode"]),
            transport="grpc/network", frame=result["frame"]["frame_id"],
        )
        chromatic = sum(
            max(pixels[index:index + 3]) - min(pixels[index:index + 3]) > 20
            for index in range(0, len(pixels), 4)
        )
        dark = sum(max(pixels[index:index + 3]) < 8 for index in range(0, len(pixels), 4))
        distinct = len({pixels[index:index + 3] for index in range(0, len(pixels), 4)})
        print(f"hero pixels: chromatic={chromatic} dark={dark} distinct={distinct}")
        if chromatic <= 100 or dark <= 10 or distinct <= 100:
            raise RuntimeError("hero image lacks colored geometry/background contrast")
        client.release_capture_payload(result)
        wait(connection, client.release_capture(handle))
        handle = None
        wait(connection, client.release_owner(owner))
        owner = None
    finally:
        if connection is not None:
            try:
                if client is not None and handle is not None:
                    client.cancel_capture(handle)
                    wait(connection, client.release_capture(handle))
                if client is not None and owner is not None:
                    wait(connection, client.release_owner(owner))
            finally:
                connection.close()
        server.close()


if __name__ == "__main__":
    main()
