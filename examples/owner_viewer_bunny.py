#!/usr/bin/env python3
"""Run MuJoCo's deformable bunny in Python and display it in one URLab viewer.

From URLab_Bridge:
  uv run python examples/owner_viewer_bunny.py --launcher /abs/StagedBuilds/Linux/URLabTest.sh
(or set URLAB_RENDER_SERVER instead of --launcher). Press Ctrl-C to stop. Use
--duration 10 for a finite run, or --xml to select a flex-only MJCF scene. The press box is
removed; one fixed directional light and one orbiting spotlight illuminate it.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import mujoco
import numpy as np

from urlab_client import (
    Connection,
    DataClient,
    PoseStreamPublisher,
    RenderServer,
    ViewerClient,
)
from urlab_client._model_upload import flatten_model
from urlab_client.connection import PendingResult
from urlab_client.render_client import poses_from_mjdata

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XML = ROOT / "UnrealRoboticsLab/third_party/MuJoCo/src/model/flex/bunny.xml"
DEFAULT_LAUNCHER = os.environ.get("URLAB_RENDER_SERVER")


def frame_from_data(model: mujoco.MjModel, data: mujoco.MjData,
                    visual: mujoco.MjvScene, option: mujoco.MjvOption,
                    camera: mujoco.MjvCamera, face_counts: tuple[int, ...]) -> tuple[bytes, dict]:
    """Body poses plus MuJoCo's rendered flex face positions and corner normals."""
    state = poses_from_mjdata(model, data, refresh_kinematics=False)
    rows = [np.column_stack((state[pos].reshape(-1, 3), state[quat].reshape(-1, 4)))
            for pos, quat in (("bxpos", "bxquat"), ("cxpos", "cxquat"), ("lxpos", "lxquat"))]
    payload = np.concatenate(rows).astype("<f8", copy=False).tobytes()
    mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, visual)
    deformables = []
    for flex_id, count in enumerate(face_counts):
        if not count:
            continue
        if int(visual.flexfaceused[flex_id]) != count:
            raise RuntimeError(f"flex {flex_id} visual topology changed; reinstall scene")
        first = int(visual.flexfaceadr[flex_id]) * 9
        last = first + 9 * count
        # The wire uses right-handed centimetres. The viewer reflects Y once.
        positions = np.ascontiguousarray(visual.flexface[first:last] * 100, dtype="<f4")
        normals = np.ascontiguousarray(visual.flexnormal[first:last], dtype="<f4")
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, flex_id) or f"flex_{flex_id}"
        deformables.append({"name": name, "vertex_positions_cm": positions.tobytes(),
                            "vertex_normals": normals.tobytes()})
    return payload, {"deformables": deformables}


def light_test_scene(source_xml: str, asset_paths: dict[str, str],
                     with_robot: bool = False,
                     geometry_demo: bool = False) -> tuple[str, str | None]:
    """Keep the official flex/ground; replace press and lighting for inspection."""
    root = ET.fromstring(source_xml)
    worlds = root.findall("worldbody")
    if not worlds:
        raise ValueError("MJCF needs a worldbody")
    for world in worlds:
        for child in list(world):
            if child.tag == "light" or (child.tag == "body" and
                    any(j.get("name") == "press" for j in child.iter("joint"))):
                world.remove(child)
    for actuator in root.findall("actuator"):
        root.remove(actuator)
    for material in root.iter("material"):
        if material.get("name") == "matplane":
            material.attrib.pop("texture", None)
            material.set("rgba", ".22 .25 .28 1")
            material.set("reflectance", "0")
    for visual in root.findall("visual"):
        for headlight in visual.findall("headlight"):
            visual.remove(headlight)
    ET.SubElement(root.findall("visual")[0], "headlight", active="0",
                  ambient="0 0 0", diffuse="0 0 0", specular="0 0 0")
    ET.SubElement(worlds[0], "light", name="key_directional", directional="true",
                  pos="0 0 2", dir="-.5 0 -1", diffuse=".8 .8 .8",
                  specular=".15 .15 .15", intensity="20000", castshadow="true")
    orbit = ET.SubElement(worlds[0], "body", name="orbit_spot", mocap="true",
                          pos="1.25 .35 1.2")
    ET.SubElement(orbit, "light", name="orbit_spotlight", pos="0 0 0",
                  dir="-1 0 -.8", cutoff="38", exponent="3",
                  diffuse=".8 .8 .8", specular=".1 .1 .1",
                  intensity="160000", castshadow="true")
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    if geometry_demo:
        flex = root.find(".//flexcomp[@name='softbody']")
        if flex is None:
            raise ValueError("geometry demo requires the official softbody flexcomp")
        flex.set("file", "bunny_with_uv.obj")
        flex.set("rgba", "1 1 1 1")
        flex.set("material", "matflexcheck")
        ET.SubElement(asset, "texture", name="texflexcheck", type="2d",
                      builtin="checker", rgb1=".05 .78 .82", rgb2=".78 .12 .14",
                      width="128", height="128")
        ET.SubElement(asset, "material", name="matflexcheck", texture="texflexcheck",
                      texrepeat="2 2", rgba="1 1 1 1")
        ET.SubElement(asset, "hfield", name="asymmetric_ridge", nrow="2", ncol="3",
                      size=".28 .20 .09 .03", elevation="0 .3 1 .6 .2 .8")
        ET.SubElement(worlds[0], "geom", name="test_asymmetric_heightfield",
                      type="hfield", hfield="asymmetric_ridge",
                      pos=".55 -.45 .04", rgba=".72 .75 .28 1")
    ET.SubElement(asset, "mesh", name="rigid_bunny_mesh", file="bunny.obj")
    lineup = (
        ("test_box", "box", "-.9", ".08 .06 .1", ".85 .35 .28 1"),
        ("test_sphere", "sphere", "-.6", ".09", ".85 .62 .28 1"),
        ("test_capsule", "capsule", "-.3", ".055 .09", ".42 .8 .36 1"),
        ("test_cylinder", "cylinder", ".3", ".075 .1", ".28 .65 .9 1"),
        ("test_ellipsoid", "ellipsoid", ".6", ".09 .06 .12", ".68 .45 .85 1"),
    )
    for name, kind, y, size, rgba in lineup:
        height = {"box": ".11", "sphere": ".1", "capsule": ".15",
                  "cylinder": ".11", "ellipsoid": ".13"}[kind]
        ET.SubElement(worlds[0], "geom", name=name, type=kind,
                      pos=f"0 {y} {height}", size=size, rgba=rgba)
    ET.SubElement(worlds[0], "geom", name="test_rigid_bunny", type="mesh",
                  mesh="rigid_bunny_mesh", pos="0 .9 .15", euler="90 0 0",
                  rgba=".95 .48 .7 1")
    robot_name = None
    if with_robot:
        from menagerie_robot import add_robot
        robot_name, texture_name = add_robot(root, asset_paths)
        robot_name = f"{robot_name} (UV texture {texture_name})"
    return ET.tostring(root, encoding="unicode"), robot_name


def set_orbit_light(model: mujoco.MjModel, data: mujoco.MjData, seconds: float) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "orbit_spot")
    mocap_id = int(model.body_mocapid[body_id])
    phase = 0.35 * seconds
    data.mocap_pos[mocap_id] = (1.25 * math.cos(phase),
                                .35 + 1.25 * math.sin(phase), 1.2)
    data.mocap_quat[mocap_id] = (math.cos(phase / 2), 0, 0, math.sin(phase / 2))
    mujoco.mj_forward(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--launcher", type=Path,
                        default=Path(DEFAULT_LAUNCHER) if DEFAULT_LAUNCHER else None,
                        help="packaged URLabTest.sh launcher (default: $URLAB_RENDER_SERVER)")
    parser.add_argument("--duration", type=float, default=0, help="seconds; 0 runs until Ctrl-C")
    parser.add_argument("--fps", type=float, default=60)
    parser.add_argument("--pause-physics", action="store_true",
                        help="hold bunny pose while the spotlight continues to orbit")
    parser.add_argument("--robot", action="store_true",
                        help="add locally installed UV-textured Menagerie WXAI arm")
    parser.add_argument("--geometry-demo", action="store_true",
                        help="use the UV-checkered official bunny and an asymmetric MuJoCo heightfield")
    args = parser.parse_args()
    if args.fps <= 0 or not math.isfinite(args.fps) or args.duration < 0 or not math.isfinite(args.duration):
        parser.error("--fps must be positive and --duration nonnegative; both must be finite")
    if args.launcher is None:
        parser.error("pass --launcher or set URLAB_RENDER_SERVER to a packaged URLabTest.sh")
    xml_path, launcher = args.xml.resolve(), args.launcher.resolve()
    if not xml_path.is_file() or not launcher.is_file():
        parser.error(f"model or viewer launcher missing: {xml_path}, {launcher}")

    source_xml, files = flatten_model(xml_path)
    if args.geometry_demo:
        uv_bunny = xml_path.parent / "asset/bunny_with_uv.obj"
        if not uv_bunny.is_file():
            parser.error(f"geometry demo needs the official UV bunny asset: {uv_bunny}")
        files["bunny_with_uv.obj"] = str(uv_bunny)
    xml, robot_name = light_test_scene(source_xml, files, args.robot, args.geometry_demo)
    assets = {name: Path(path).read_bytes() for name, path in files.items()}
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    if not model.nflex or model.nskin:
        parser.error("this example requires flex deformation and does not implement skin vertices")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_vertices = np.array(data.flexvert_xpos, copy=True)
    visual = mujoco.MjvScene(model, maxgeom=4096)
    option = mujoco.MjvOption()  # same default flex skin/face flags as the installed C++ adapter
    camera = mujoco.MjvCamera()
    mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, visual)
    face_counts = tuple(int(n) for n in visual.flexfaceused)
    if not any(face_counts):
        parser.error("MuJoCo visualizer produced no flex faces")
    print(f"MuJoCo owns {xml_path.name}: {model.nflex} flex, {sum(model.flex_vertnum)} vertices; "
          f"{model.ngeom} geoms, {model.nlight} moving/fixed lights"
          + (f"; {robot_name}" if robot_name else ""), flush=True)

    server = connection = publisher = viewer = owner = None
    try:
        server = RenderServer.launch(
            binary=str(launcher), target="packaged", workflow="viewer",
            caps=("rpc", "camera_frames", "accept_model_load", "accept_input", "free_fly_pawn"),
            command="zmq", data="network", auto_port=True, headless=False,
            _connect_session=False,
        )
        connection = Connection(server.endpoint, data="network", timeout_ms=30_000)
        connection.connect()
        viewer = ViewerClient(connection, DataClient(connection))
        claim = viewer.attach_owner()
        while isinstance(claim, PendingResult):
            claim = viewer.collect_attach(claim)
        owner = claim.owner
        if args.robot:
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr("model.xml", xml)
                for name, blob in assets.items():
                    bundle.writestr(name, blob)
            installed = viewer.install_mjz(owner, "", archive.getvalue(), label=xml_path.name)
        else:
            installed = viewer.install_xml(owner, "", xml, assets=assets, label=xml_path.name)
        revision = installed["scene_revision"]
        publisher = PoseStreamPublisher()
        stream = publisher.commit_source(f"{xml_path.name}-python-owner")
        bound = viewer.bind_stream(owner, revision, stream,
                                   command_uri=publisher.service.command_uri, data="network")
        while isinstance(bound, PendingResult):
            bound = connection.execute(bound.ticket)
        print(f"Viewer pid {server.pid}; scene {revision}; Ctrl-C stops both", flush=True)

        period, next_frame = 1 / args.fps, time.monotonic()
        frame_id, last_renew = 0, next_frame
        while args.duration == 0 or frame_id * period < args.duration:
            # The Python process alone advances physics. The viewer receives only
            # Cartesian transforms and explicit flex vertices from this mjData.
            target_time = (frame_id + 1) * period
            if not args.pause_physics:
                while data.time < target_time:
                    mujoco.mj_step(model, data)
            set_orbit_light(model, data, target_time)
            frame_id += 1
            payload, visualization = frame_from_data(model, data, visual, option, camera, face_counts)
            publisher.publish(payload, frame_id=frame_id, source_time=target_time,
                              visualization=visualization)
            now = time.monotonic()
            if now - last_renew > 10:
                renewed = viewer.renew_owner(owner)
                while isinstance(renewed, PendingResult):
                    renewed = connection.execute(renewed.ticket)
                last_renew = now
            if not server.is_alive():
                raise RuntimeError("viewer exited; see its Unreal log")
            next_frame += period
            time.sleep(max(0, next_frame - time.monotonic()))
        time.sleep(0.05)  # allow the latest published frame to reach the viewer
        status = viewer.owner_status()
        while isinstance(status, PendingResult):
            status = connection.execute(status.ticket)
        if not status["stream_bound"] or status["display_stale"]:
            raise RuntimeError(f"viewer did not accept the live pose stream: {status}")
        displacement = np.linalg.norm(data.flexvert_xpos - initial_vertices, axis=1).max()
        print(f"Displayed {frame_id} frames; maximum flex vertex displacement {displacement:.4f} m", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None and owner is not None:
            try:
                viewer.release_owner(owner)
            except Exception:
                pass
        if connection is not None:
            connection.close()
        if publisher is not None:
            publisher.close()
        if server is not None:
            server.close()  # only the viewer process launched above


if __name__ == "__main__":
    main()
