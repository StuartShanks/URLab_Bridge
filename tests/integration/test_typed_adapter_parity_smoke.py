# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in external pixel and semantic parity smoke against ``mujoco.Renderer``."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")

from urlab_client import Connection, DataClient, RenderClient, Renderer, RenderServer
from urlab_client.connection import PendingResult

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = [
    pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for external render smoke"),
]

PARITY_XML = """
<mujoco model="parity">
  <visual>
    <global fovy="50" offwidth="320" offheight="240"/>
    <map znear="0.01" zfar="20"/>
    <headlight ambient=".4 .4 .4" diffuse=".6 .6 .6"/>
  </visual>
  <statistic extent="1" center="0 0 0"/>
  <asset>
    <material name="green" rgba="0 1 0 1"/>
    <mesh name="tet" vertex="0 0 0  .2 0 0  0 .2 0  0 0 .2"
      normal="-1 -1 -1  1 0 0  0 1 0  0 0 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="3 3 .1" rgba=".3 .3 .3 1" pos="0 0 -0.3"/>
    <geom name="red_left" type="box" size=".08 .08 .08" pos="-0.4 0.25 0" material="green" rgba="1 0 0 1"/>
    <geom name="green_mat" type="box" size=".08 .08 .08" pos="0 0.25 0" material="green"/>
    <geom name="blue_right" type="box" size=".08 .08 .08" pos="0.4 0.25 0" rgba="0 0 1 1"/>
    <geom name="hidden" type="box" size=".2 .2 .2" pos="0 -0.3 0" material="green" rgba="0 0 0 0"/>
    <geom name="sdf" type="sdf" mesh="tet" pos="-0.45 -0.35 0" rgba="1 1 0 1"/>
    <body name="target" mocap="true" pos="0.4 -0.3 0">
      <geom name="mocap_ball" type="sphere" size=".07" rgba="1 0 1 1"/>
    </body>
    <body name="arm" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom name="link" type="capsule" fromto="0 0 0 0.15 0 0" size="0.03" rgba="0 1 1 1"/>
    </body>
    <camera name="top" pos="0 0 2" xyaxes="1 0 0 0 1 0" resolution="320 240" fovy="50"/>
    <camera name="offset" pos="0 0 2" xyaxes="1 0 0 0 1 0" resolution="200 100"
      sensorsize="0.01 0.005" focal="0.01 0.01" principal="0.002 0.001"/>
  </worldbody>
</mujoco>
"""

FLEX_XML = """
<mujoco model="flex_free_camera">
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1"
      pos="0 0 0.5" radius="0.01" rgba="1 0.2 0.2 1"/>
  </worldbody>
</mujoco>
"""

COLOURS = {
    "red_left": (1, 0, 0),
    "green_mat": (0, 1, 0),
    "blue_right": (0, 0, 1),
    "mocap_ball": (1, 0, 1),
    "sdf": (1, 1, 0),
    "link": (0, 1, 1),
}


def _wait(connection: Connection, value, timeout_s: float = 30.0):
    deadline = time.monotonic() + timeout_s
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{value.ticket.op} remained pending")
        time.sleep(0.002)
        value = connection.execute(value.ticket)
    return value


def _centroid(image: np.ndarray, rgb: tuple[float, float, float]):
    f = image.astype(np.float32) / 255.0
    target = np.asarray(rgb, np.float32)
    mn = f.min(axis=2, keepdims=True)
    mx = f.max(axis=2, keepdims=True)
    chroma = mx - mn
    hue = (f - mn) / (chroma + 1e-6)
    mask = (np.abs(hue - target).max(axis=2) < 0.35) & (chroma[..., 0] > 0.15)
    if int(mask.sum()) < 4:
        return None, int(mask.sum())
    ys, xs = np.nonzero(mask)
    return (float(xs.mean() + 0.5), float(ys.mean() + 0.5)), int(mask.sum())


def _mj_render(model, data, camera: str, width: int, height: int, mode: str) -> np.ndarray:
    renderer = mujoco.Renderer(model, height, width)
    try:
        if mode == "depth":
            renderer.enable_depth_rendering()
        elif mode == "seg":
            renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera)
        return renderer.render().copy()
    finally:
        renderer.close()


def test_packaged_adapter_fidelity_and_parity(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string(PARITY_XML)
    data = mujoco.MjData(model)
    data.qpos[:] = [0.6]
    data.mocap_pos[0] = [0.3, -0.15, 0.1]
    mujoco.mj_forward(model, data)

    server = RenderServer.launch(
        binary=_BINARY,
        target=_TARGET,
        auto_port=True,
        wait=True,
        command="grpc",
        data="network",
        _connect_session=False,
        log_dir=tmp_path,
    )
    connection = Connection(server.endpoint, data="network", timeout_ms=30_000)
    connection.connect()
    client = RenderClient(connection, DataClient(connection))
    try:
        owner = client.claim_owner()
        installed = client.install_xml(owner, "", PARITY_XML, include_user_camera=True)
        revision = str(installed["scene_revision"])
        described = _wait(connection, client.describe_scene(owner, revision))
        assert described["qpos_width"] == 1
        assert described["mocap_count"] == 1

        user_camera = described["user_camera"]
        user_optics = user_camera["optics"]
        assert dict(user_optics["resolution"]) == {"width": 320, "height": 240}
        assert user_optics["vertical_fov_degrees"] == pytest.approx(50.0)
        assert user_optics["clip_near_m"] == pytest.approx(0.01)
        assert user_optics["clip_far_m"] == pytest.approx(20.0)
        assert user_camera["depth_near_m"] == pytest.approx(0.01)
        assert user_camera["depth_far_m"] == pytest.approx(20.0)

        cameras = {item["name"]: item for item in described["model_cameras"]}
        assert dict(cameras["offset"]["optics"]["intrinsics"]) == pytest.approx(
            {"fx": 200.0, "fy": 200.0, "cx": 60.0, "cy": 30.0}
        )

        frame_counter = [0]

        def capture(camera: str, mode: str, width: int, height: int, *, mocap: bool = True):
            frame_counter[0] += 1
            mocap_arg = None
            if mocap:
                mocap_arg = [
                    [*map(float, data.mocap_pos[i]), *map(float, data.mocap_quat[i])]
                    for i in range(model.nmocap)
                ]
            override = {"mode": mode, "resolution": {"width": width, "height": height}}
            handle = client.submit_qpos(
                owner,
                revision,
                data.qpos.reshape(-1),
                mocap=mocap_arg,
                cameras=[{"name": camera, "override": override}],
                frame_id=frame_counter[0],
            )
            result = client.wait_capture(handle)
            material = result.get("materialization") or {}
            assert material.get("state") == "succeeded"
            meta = dict(material["cameras"][0])
            raw_payload = client.read_capture_payload(result)
            offset = int(meta["byte_offset"])
            length = int(meta["byte_length"])
            client.release_capture_payload(result)
            _wait(connection, client.release_capture(handle))
            raw = raw_payload[offset : offset + length]
            if mode == "real":
                return np.frombuffer(raw, np.uint8).reshape(height, width, 4)[..., :3].copy(), meta
            if mode == "depth":
                return np.frombuffer(raw, "<f4").reshape(height, width).copy(), meta
            return np.frombuffer(raw, "<i4").reshape(height, width, 2).copy(), meta

        # 1. RGB orientation, rgba override, alpha-0 hiding, SDF geom, mocap, and FK
        ue_rgb, _ = capture("top", "real", 320, 240)
        mj_rgb = _mj_render(model, data, "top", 320, 240, "rgb")
        for name, colour in COLOURS.items():
            cu, nu = _centroid(ue_rgb, colour)
            cm, nm = _centroid(mj_rgb, colour)
            assert cu is not None and cm is not None, f"missing object {name} (ue={nu}, mj={nm})"
            assert np.hypot(cu[0] - cm[0], cu[1] - cm[1]) < 2.5, f"{name}: ue={cu}, mj={cm}"
        assert _centroid(ue_rgb[120:, 100:220], (0, 1, 0))[1] == 0

        ue_nomocap, _ = capture("top", "real", 320, 240, mocap=False)
        default_mocap, _ = _centroid(ue_nomocap, COLOURS["mocap_ball"])
        moved_mocap, _ = _centroid(ue_rgb, COLOURS["mocap_ball"])
        assert default_mocap is not None and moved_mocap is not None
        assert np.hypot(default_mocap[0] - moved_mocap[0], default_mocap[1] - moved_mocap[1]) > 15.0

        # 2. Depth axial metres and default clip bounds
        ue_depth, meta_depth = capture("top", "depth", 320, 240)
        mj_depth = _mj_render(model, data, "top", 320, 240, "depth")
        assert meta_depth["depth_near_m"] == pytest.approx(0.01)
        assert meta_depth["depth_far_m"] == pytest.approx(20.0)
        fg = mj_depth < 2.25
        assert float(np.median(np.abs(ue_depth[fg] - mj_depth[fg]))) < 0.005
        assert float(np.percentile(np.abs(ue_depth[fg] - mj_depth[fg]), 95)) < 0.05

        # 3. Instance segmentation parity
        ue_seg, _ = capture("top", "instance", 320, 240)
        mj_seg = _mj_render(model, data, "top", 320, 240, "seg")
        assert float(np.mean(ue_seg[..., 0] == mj_seg[..., 0])) > 0.995
        assert sorted(set(map(int, np.unique(ue_seg[..., 0])))) == sorted(
            set(map(int, np.unique(mj_seg[..., 0])))
        )

        # 4. Principal point OpenCV convention
        ue_offset, _ = capture("offset", "real", 200, 100)
        mj_offset = _mj_render(model, data, "offset", 200, 100, "rgb")
        for colour in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            cu, _ = _centroid(ue_offset, colour)
            cm, _ = _centroid(mj_offset, colour)
            assert cu is not None and cm is not None
            assert np.hypot(cu[0] - cm[0], cu[1] - cm[1]) < 2.0

        _wait(connection, client.release_owner(owner))

        # 5. Deformable flex cloth with free camera (camera=-1) via drop-in Renderer
        flex_model = mujoco.MjModel.from_xml_string(FLEX_XML)
        flex_data = mujoco.MjData(flex_model)
        mujoco.mj_forward(flex_model, flex_data)
        with Renderer(flex_model, height=120, width=160, client=client, model_xml=FLEX_XML) as renderer:
            renderer.update_scene(flex_data, camera=-1)
            flex_rgb = renderer.render()
            assert flex_rgb.shape == (120, 160, 3)
            assert int((flex_rgb.max(axis=2) > 8).sum()) > 500
    finally:
        connection.close()
        server.close()
