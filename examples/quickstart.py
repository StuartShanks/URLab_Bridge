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
"""Quickstart: render a MuJoCo scene through Unreal from Python.

Walks the three layers of the API against one render server and writes PNGs:

1. ``Renderer`` -- a drop-in for ``mujoco.Renderer`` (colour, depth, segmentation).
2. ``Renderer.render_batch`` -- several cameras in one round trip.
3. ``RenderServer`` + ``RenderClient`` -- the typed API: install, submit, collect.

Start a packaged render server first (see docs/getting_started.md), then::

    uv run python examples/quickstart.py --endpoint grpc://127.0.0.1:50051

or let the script launch one::

    uv run python examples/quickstart.py --binary /path/to/URLabTest

Exits non-zero if any frame comes back empty or malformed.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
import zlib

import mujoco
import numpy as np

from urlab_client import Renderer, RenderServer

SCENE_XML = """
<mujoco model="quickstart">
  <visual>
    <headlight active="0" ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.8 0.9"
             rgb2="0.2 0.25 0.3" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.55 0.55 0.55"
             rgb2="0.35 0.35 0.35" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="8 8" roughness="0.8"/>
    <material name="red" rgba="0.8 0.15 0.1 1" roughness="0.4"/>
    <material name="steel" rgba="0.75 0.75 0.78 1" metallic="1" roughness="0.25"/>
    <material name="glass" rgba="0.6 0.8 0.9 0.35" roughness="0.05"/>
  </asset>
  <worldbody>
    <!-- Physical units: the image light is the environment, the key is a
         spot in candela (~50 klx at the objects, 3.2 m away). -->
    <light name="sky" type="image" texture="sky" intensity="20000"/>
    <light name="key" type="spot" pos="1.5 -1.5 2.5" dir="-0.47 0.47 -0.75"
           cutoff="70" intensity="500000" bulbradius="0.2" castshadow="true"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="floor"/>
    <geom name="box" type="box" pos="0.3 0.2 0.15" size="0.15 0.15 0.15" material="red"/>
    <geom name="ball" type="sphere" pos="-0.3 0.25 0.12" size="0.12" material="steel"/>
    <geom name="cup" type="cylinder" pos="0.05 -0.3 0.1" size="0.08 0.1" material="glass"/>
    <body name="pendulum" pos="0 0 0.9">
      <joint name="swing" type="hinge" axis="1 0 0" damping="0.01"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -0.45" size="0.015" material="steel"/>
      <geom name="bob" type="sphere" pos="0 0 -0.5" size="0.06" material="red"/>
    </body>
    <camera name="front" pos="0 -2.2 1.0" xyaxes="1 0 0 0 0.42 0.91" fovy="45"/>
    <camera name="side" pos="2.2 0 1.0" xyaxes="0 1 0 -0.42 0 0.91" fovy="45"/>
  </worldbody>
</mujoco>
"""


def write_png(path: str, image: np.ndarray) -> None:
    """Write an HxWx3 uint8 or HxW uint8 image as PNG using only the stdlib."""
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    colour = 2 if image.ndim == 3 else 0
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(
            ">I", zlib.crc32(tag + data) & 0xFFFFFFFF
        )

    with open(path, "wb") as stream:
        stream.write(b"\x89PNG\r\n\x1a\n")
        stream.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, colour, 0, 0, 0)))
        stream.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        stream.write(chunk(b"IEND", b""))


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"FAIL: {message}", file=sys.stderr)
        sys.exit(1)
    print(f"ok   {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("URLAB_ENDPOINT"),
        help="running server, e.g. grpc://127.0.0.1:50051 (default: $URLAB_ENDPOINT)",
    )
    parser.add_argument("--binary", help="packaged server binary to launch instead")
    parser.add_argument("--out", default="quickstart_out", help="output directory")
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.binary:
        server = RenderServer.launch(binary=args.binary)
    elif args.endpoint:
        server = RenderServer.attach(args.endpoint)
    else:
        parser.error("pass --endpoint (or set URLAB_ENDPOINT) or --binary")

    model = mujoco.MjModel.from_xml_string(SCENE_XML)
    data = mujoco.MjData(model)
    data.qpos[0] = 0.8  # start the pendulum swinging

    with server:
        # -- 1. Drop-in Renderer -------------------------------------------------
        with Renderer(model, height=480, width=640, server=server, model_xml=SCENE_XML) as renderer:
            print(f"model reached the server via route {renderer.model_route!r}")
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="front")
            rgb = renderer.render()
            check(rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8, "colour frame is 480x640x3 uint8")
            check(float(rgb.std()) > 5.0, "colour frame has content")
            write_png(os.path.join(args.out, "front_rgb.png"), rgb)

            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            check(depth.shape == (480, 640) and np.isfinite(depth).all(), "depth frame is finite metres")
            near, far = float(depth.min()), float(depth.max())
            check(0.0 < near < far, f"depth spans {near:.2f}..{far:.2f} m")
            shown = np.clip((depth - near) / (min(far, 6.0) - near), 0.0, 1.0)
            write_png(os.path.join(args.out, "front_depth.png"), (255 * (1 - shown)).astype(np.uint8))

            renderer.enable_segmentation_rendering()
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            ids = set(np.unique(seg[..., 0]).tolist()) - {-1}
            box_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box")
            check(box_id in ids, f"segmentation sees the box (geom ids {sorted(ids)})")

            # Simulate and render a short clip, timing the round trip.
            start = time.perf_counter()
            for frame in range(args.frames):
                mujoco.mj_step(model, data, nstep=10)
                renderer.update_scene(data, camera="front")
                rgb = renderer.render()
                write_png(os.path.join(args.out, f"clip_{frame:03d}.png"), rgb)
            elapsed = time.perf_counter() - start
            print(f"rendered {args.frames} frames in {elapsed:.2f}s "
                  f"({args.frames / elapsed:.1f} fps incl. PNG writes)")

            # -- 2. Several cameras in one round trip ---------------------------
            frames = renderer.render_batch(["front", "side"], data=data)
            check(set(frames) == {"front", "side"}, "render_batch returns both cameras")
            for name, image in frames.items():
                check(float(image.std()) > 5.0, f"{name} camera has content")
                write_png(os.path.join(args.out, f"batch_{name}.png"), image)

        # -- 3. Typed API: explicit install, submit and collect ----------------
        server.load_xml(SCENE_XML)
        client, owner, revision = server.client, server.attach_owner(), server.scene_revision
        handle = client.submit_qpos(
            owner, revision, data.qpos,
            cameras=[{"name": "side", "override": {"resolution": {"width": 320, "height": 240}}}],
            frame_id=1,
        )
        try:
            result = client.wait_capture(handle)
            check(result["state"] == "succeeded", "typed capture succeeded")
            camera = result["materialization"]["cameras"][0]
            payload = client.read_capture_payload(result)
            start, length = int(camera["byte_offset"]), int(camera["byte_length"])
            rgba = np.frombuffer(payload, np.uint8, count=length, offset=start).reshape(240, 320, 4)
            check(float(rgba[..., :3].std()) > 5.0, "typed RGBA frame has content")
            write_png(os.path.join(args.out, "typed_side.png"), rgba[..., :3])
        finally:
            client.release_capture(handle)

    print(f"all checks passed; images in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
