"""Attach one UV-textured Menagerie arm to the bunny inspection scene.

The robot is composed with MuJoCo's spec API, then welded at its supplied
keyframe pose.  This keeps the example a physics owner for the bunny without
needing a robot controller or separate simulation process.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


ROBOT_XML = Path(__file__).resolve().parents[2] / "mujoco_menagerie/trossen_wxai/wxai_follower.xml"
ROBOT_PREFIX = "wxai_"
ROBOT_TEXTURE = "assets/materials/1k_textures/trossen_BaseColor.png"


def _numbers(values: np.ndarray) -> str:
    return " ".join(f"{float(value):.17g}" for value in values)


def _relative_quat(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    # MuJoCo quaternions use (w, x, y, z).
    w, x, y, z = float(parent[0]), -float(parent[1]), -float(parent[2]), -float(parent[3])
    a, b, c, d = (float(value) for value in child)
    relative = np.array((w*a-x*b-y*c-z*d, w*b+x*a+y*d-z*c,
                         w*c-x*d+y*a+z*b, w*d+x*c-y*b+z*a))
    return relative / np.linalg.norm(relative)


def add_robot(root: ET.Element, asset_paths: dict[str, str]) -> tuple[str, str]:
    """Mutate *root* and *asset_paths* with a fixed, textured Trossen WXAI arm.

    Assets remain at their Menagerie paths on disk.  The caller sends their
    bytes with the XML through the existing owner model-upload path.
    """
    if not ROBOT_XML.is_file():
        raise FileNotFoundError(ROBOT_XML)
    if ROBOT_TEXTURE not in ET.parse(ROBOT_XML).getroot().find("asset").find("texture").get("file", ""):
        # The visual texture is the reason for selecting this model.  Fail if
        # the local Menagerie copy no longer has that contract.
        raise ValueError("Menagerie WXAI visual texture declaration changed")

    # MjSpec needs file-backed flexcomp meshes at parse time.  Give only the
    # private parse copy absolute paths; restore upload-relative names later.
    parse_root = ET.fromstring(ET.tostring(root, encoding="unicode"))
    absolute_to_upload: dict[str, str] = {}
    for element in parse_root.iter():
        name = element.get("file")
        if name in asset_paths:
            absolute = str(Path(asset_paths[name]).resolve())
            element.set("file", absolute)
            absolute_to_upload[absolute] = name

    scene_spec = mujoco.MjSpec.from_string(ET.tostring(parse_root, encoding="unicode"))
    robot_spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    # The bunny owns global solver settings; the robot contributes its bodies,
    # meshes and defaults, and should not trigger an attach option conflict.
    robot_spec.option.impratio = scene_spec.option.impratio
    robot_spec.option.cone = scene_spec.option.cone
    mounting_frame = scene_spec.worldbody.add_frame(pos=[0, 1.6, 0])
    scene_spec.attach(robot_spec, prefix=ROBOT_PREFIX, frame=mounting_frame)
    combined = ET.fromstring(scene_spec.to_xml())

    pending_paths = dict(asset_paths)
    for element in combined.findall("./asset/*"):
        name = element.get("file")
        if not name:
            continue
        if name in absolute_to_upload:
            element.set("file", absolute_to_upload[name])
        else:
            candidate = ROBOT_XML.parent / name
            if not candidate.is_file():
                raise FileNotFoundError(candidate)
            pending_paths[name] = str(candidate)
    if ROBOT_TEXTURE not in pending_paths:
        raise ValueError("Menagerie WXAI texture did not survive MjSpec attachment")

    def compile_scene(xml_root: ET.Element) -> mujoco.MjModel:
        assets = {name: Path(path).read_bytes() for name, path in pending_paths.items()}
        return mujoco.MjModel.from_xml_string(ET.tostring(xml_root, encoding="unicode"), assets=assets)

    moving_model = compile_scene(combined)
    pose_key = mujoco.mj_name2id(moving_model, mujoco.mjtObj.mjOBJ_KEY, ROBOT_PREFIX)
    if pose_key < 0:
        raise ValueError("Menagerie WXAI keyframe was not preserved by attachment")
    posed = mujoco.MjData(moving_model)
    mujoco.mj_resetDataKeyframe(moving_model, posed, pose_key)
    mujoco.mj_forward(moving_model, posed)

    expected_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for body in combined.iter("body"):
        name = body.get("name", "")
        if not name.startswith(ROBOT_PREFIX):
            continue
        body_id = mujoco.mj_name2id(moving_model, mujoco.mjtObj.mjOBJ_BODY, name)
        parent_id = int(moving_model.body_parentid[body_id])
        parent_rotation = posed.xmat[parent_id].reshape(3, 3)
        local_pos = parent_rotation.T @ (posed.xpos[body_id] - posed.xpos[parent_id])
        local_quat = _relative_quat(posed.xquat[parent_id], posed.xquat[body_id])
        body.set("pos", _numbers(local_pos))
        body.set("quat", _numbers(local_quat))
        expected_poses[name] = (posed.xpos[body_id].copy(), posed.xquat[body_id].copy())
        for child in list(body):
            if child.tag in ("joint", "freejoint"):
                body.remove(child)

    # The robot's joints are welded at the keyframe.  Remove only its controls,
    # constraints and keyframe; any bunny controls remain the caller's choice.
    for section_name in ("actuator", "equality", "keyframe"):
        section = combined.find(section_name)
        if section is None:
            continue
        for child in list(section):
            if any(value.startswith(ROBOT_PREFIX) for key, value in child.attrib.items()
                   if key in ("name", "joint", "joint1", "joint2")):
                section.remove(child)

    fixed_model = compile_scene(combined)
    fixed_data = mujoco.MjData(fixed_model)
    mujoco.mj_forward(fixed_model, fixed_data)
    if fixed_model.nflex != moving_model.nflex or fixed_model.ntex != moving_model.ntex:
        raise ValueError("welding the robot changed bunny flex or texture resources")
    for name, (position, quaternion) in expected_poses.items():
        body_id = mujoco.mj_name2id(fixed_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if not np.allclose(fixed_data.xpos[body_id], position, atol=1e-7) or not np.allclose(
                np.abs(np.dot(fixed_data.xquat[body_id], quaternion)), 1.0, atol=1e-7):
            raise ValueError(f"welded robot pose changed at {name}")

    root.clear()
    root.attrib.update(combined.attrib)
    root.extend(combined)
    asset_paths.update(pending_paths)
    return "Trossen WXAI", Path(ROBOT_TEXTURE).name
