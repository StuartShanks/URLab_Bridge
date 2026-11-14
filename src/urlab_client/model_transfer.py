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

"""Get an **in-memory** ``MjModel`` onto a render server, honestly.

:class:`urlab_client.Renderer` is handed an already-compiled ``MjModel``, but
the wire carries model *source*: MJCF (which the server compiles with its own
libmujoco) or a compiled MJB (which it loads verbatim). Neither is free:

* **MJB is version-locked.** A compiled model is a memory image of one MuJoCo
  build. The render server reports the MuJoCo it runs in its connect metadata
  (``mujoco_version``), so this module refuses the MJB route unless the two
  builds match, and says which two versions disagree, instead of shipping bytes
  that deserialise into a plausible-looking wrong scene.

* **XML + in-memory assets can be recovered or synthesized directly from
  ``MjModel``.** When ``mj_saveLastXML`` matches the model, any external mesh,
  texture, or heightfield references are replaced in memory with binary ``.msh``
  and ``.png`` assets extracted directly from the compiled ``MjModel`` buffers
  (preserving all vertex positions, normals, UV coordinates, materials, and
  skyboxes). When ``mj_saveLastXML`` is unavailable (for example when the model
  was loaded from ``.mjb``, compiled from ``MjSpec``, or another XML was parsed
  afterward), an equivalent MJCF + asset bundle is synthesized directly from
  the ``MjModel`` arrays.
"""
from __future__ import annotations

import logging
import os
import struct
import tempfile
import xml.etree.ElementTree as ET
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = [
    "ModelTransferError",
    "ModelVersionMismatch",
    "compiled_model_bytes",
    "local_mujoco_version",
    "model_fingerprint",
    "recover_xml",
    "recover_xml_and_assets",
    "send_model",
    "server_mujoco_version",
    "synthesize_xml_and_assets",
]

logger = logging.getLogger(__name__)

# Fallback for a server whose connect metadata predates ``mujoco_version``.
ENV_SERVER_MUJOCO_VERSION = "URLAB_SERVER_MUJOCO_VERSION"


class ModelTransferError(RuntimeError):
    """An in-memory model could not be put on the wire safely."""


class ModelVersionMismatch(ModelTransferError):
    """The compiled (MJB) route was needed but the two MuJoCos differ.

    ``client_version`` / ``server_version`` are the two builds, so the message
    names both rather than leaving the caller to guess which end is wrong.
    """

    def __init__(self, client_version: str, server_version: Optional[str], reason: str) -> None:
        server = (f"runs {server_version}" if server_version
                  else "did not report its MuJoCo version")
        super().__init__(
            f"cannot ship this model as a compiled MJB: this process runs "
            f"MuJoCo {client_version} but the render server {server}. An MJB "
            f"is a memory image of one build, so the server could load a "
            f"corrupt scene. {reason} Fixes, in order: pass model_xml=<path to "
            f"the MJCF> (the server compiles it with its own libmujoco and "
            f"version skew stops mattering); or install the server's MuJoCo "
            f"version in this environment; or allow_version_skew=True to send "
            f"it anyway."
        )
        self.client_version = client_version
        self.server_version = server_version


def local_mujoco_version() -> str:
    """MuJoCo version of *this* process."""
    import mujoco  # lazy: the client core does not require mujoco

    return str(mujoco.__version__)


def server_mujoco_version(server: Any = None) -> Optional[str]:
    """MuJoCo version the render server reports, or ``None`` when unknown.

    ``server`` may be a :class:`~urlab_client.RenderServer`, a
    :class:`~urlab_client.RenderClient`, a ``Connection``, its
    ``ConnectionMetadata``, or a version string. The connect metadata's
    ``mujoco_version`` is authoritative; ``$URLAB_SERVER_MUJOCO_VERSION`` is
    consulted only for a server that does not report one.
    """
    if isinstance(server, str):
        return server or None
    reported = _reported_version(server)
    if reported:
        return reported
    return os.environ.get(ENV_SERVER_MUJOCO_VERSION) or None


_VERSION_PATHS = (
    ("mujoco_version",),
    ("metadata", "mujoco_version"),
    ("connection", "metadata", "mujoco_version"),
    ("_connection", "metadata", "mujoco_version"),
)


def _reported_version(server: Any) -> str:
    """``mujoco_version`` from the connect metadata ``server`` leads to."""
    if server is None:
        return ""
    for path in _VERSION_PATHS:
        value = server
        for attr in path:
            value = getattr(value, attr, None)
            if value is None:
                break
        if isinstance(value, str) and value:
            return value
    return ""


def model_fingerprint(model: Any) -> Dict[str, Any]:
    """A cheap structural identity for an ``MjModel``.

    Counts plus body and camera names: enough to catch ``mj_saveLastXML``
    handing back a *different* model's XML, which is the failure this guards.
    """
    import mujoco  # lazy

    def names(objtype, count: int) -> Tuple[str, ...]:
        out = []
        for i in range(int(count)):
            name = mujoco.mj_id2name(model, objtype, i)
            out.append(name or "")
        return tuple(out)

    return {
        "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
        "nbody": int(model.nbody), "ngeom": int(model.ngeom),
        "ncam": int(model.ncam), "njnt": int(model.njnt),
        "nmesh": int(model.nmesh), "nlight": int(model.nlight),
        "body_names": names(mujoco.mjtObj.mjOBJ_BODY, model.nbody),
        "camera_names": names(mujoco.mjtObj.mjOBJ_CAMERA, model.ncam),
    }


def _visual_fingerprint(model: Any) -> Dict[str, Any]:
    """Structural identity for rendering (ignoring actuator count ``nu``)."""
    fp = dict(model_fingerprint(model))
    fp.pop("nu", None)
    return fp


def _references_files(xml_text: str) -> bool:
    """True if the MJCF points at asset files on disk."""
    return (
        "file=" in xml_text
        or "fileright=" in xml_text
        or "fileleft=" in xml_text
        or "fileup=" in xml_text
        or "filedown=" in xml_text
        or "filefront=" in xml_text
        or "fileback=" in xml_text
    )


def _encode_png(image: np.ndarray) -> bytes:
    """Encode an ``(H, W, C)`` uint8 array (``C`` in 1..4) as a standard PNG."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    height, width, channels = arr.shape
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}.get(channels)
    if color_type is None:
        raise ValueError(f"Unsupported PNG channel count: {channels}")
    raw = np.empty((height, width * channels + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(height, width * channels)
    compressed = zlib.compress(raw.tobytes(), level=1)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _encode_mesh_msh(
    model: Any, mesh_id: int, *, bake_transform: bool = True
) -> Tuple[bytes, bool]:
    """Serialize compiled mesh ``mesh_id`` from ``model`` into MuJoCo ``.msh`` bytes.

    Returns ``(msh_bytes, has_positive_volume)``.
    """
    import mujoco  # lazy

    v_adr = int(model.mesh_vertadr[mesh_id])
    v_num = int(model.mesh_vertnum[mesh_id])
    n_adr = int(model.mesh_normaladr[mesh_id])
    n_num = int(model.mesh_normalnum[mesh_id])
    uv_adr = int(model.mesh_texcoordadr[mesh_id])
    uv_num = int(model.mesh_texcoordnum[mesh_id])
    f_adr = int(model.mesh_faceadr[mesh_id])
    f_num = int(model.mesh_facenum[mesh_id])

    verts = np.asarray(
        model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float64
    ).reshape(v_num, 3)
    normals = np.asarray(
        model.mesh_normal[n_adr : n_adr + n_num], dtype=np.float64
    ).reshape(n_num, 3)

    if bake_transform:
        mesh_pos = np.asarray(model.mesh_pos[mesh_id], dtype=np.float64).reshape(3)
        mesh_quat = np.asarray(model.mesh_quat[mesh_id], dtype=np.float64).reshape(4)
        rot_mat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_mat, mesh_quat)
        rot = rot_mat.reshape(3, 3)
        verts = verts @ rot.T + mesh_pos
        normals = normals @ rot.T

    verts_f32 = np.ascontiguousarray(verts, dtype=np.float32)
    norms_f32 = np.ascontiguousarray(normals, dtype=np.float32)

    has_uv = uv_adr >= 0 and uv_num > 0
    if has_uv:
        uvs_f32 = np.ascontiguousarray(
            model.mesh_texcoord[uv_adr : uv_adr + uv_num], dtype=np.float32
        ).reshape(uv_num, 2)
    else:
        uvs_f32 = np.zeros((0, 2), dtype=np.float32)

    f_v = np.asarray(model.mesh_face[f_adr : f_adr + f_num], dtype=np.int32).reshape(
        f_num, 3
    )
    f_n = np.asarray(
        model.mesh_facenormal[f_adr : f_adr + f_num], dtype=np.int32
    ).reshape(f_num, 3)
    if has_uv:
        f_uv = np.asarray(
            model.mesh_facetexcoord[f_adr : f_adr + f_num], dtype=np.int32
        ).reshape(f_num, 3)
    else:
        f_uv = np.zeros_like(f_v)

    # Check if mesh has non-trivial enclosed volume for inertia mode selection.
    v0 = verts[f_v[:, 0]]
    v1 = verts[f_v[:, 1]]
    v2 = verts[f_v[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(np.sum(areas))
    has_volume = False
    if total_area > 1e-12:
        tri_centers = (v0 + v1 + v2) / 3.0
        facecen = np.sum(tri_centers * areas[:, None], axis=0) / total_area
        signed_vol = float(
            np.sum(np.einsum("ij,ij->i", tri_centers - facecen, cross)) / 6.0
        )
        has_volume = abs(signed_vol) > 1e-11

    corners = np.column_stack([f_v.reshape(-1), f_n.reshape(-1), f_uv.reshape(-1)])
    unique_corners, inverse = np.unique(corners, axis=0, return_inverse=True)

    # Ensure any unreferenced vertices (e.g. hull-only vertices) are also kept.
    used_v = np.zeros(v_num, dtype=bool)
    used_v[unique_corners[:, 0]] = True
    missing_v = np.flatnonzero(~used_v)
    if missing_v.size > 0:
        extra = np.column_stack(
            [
                missing_v.astype(np.int32),
                np.zeros(missing_v.size, dtype=np.int32),
                np.zeros(missing_v.size, dtype=np.int32),
            ]
        )
        unique_corners = np.vstack([unique_corners, extra])

    if len(unique_corners) < 4:
        pad_count = 4 - len(unique_corners)
        pad = np.repeat(unique_corners[:1], pad_count, axis=0)
        unique_corners = np.vstack([unique_corners, pad])

    nvbuf = int(len(unique_corners))
    nnbuf = nvbuf
    ntbuf = nvbuf if has_uv else 0
    nfbuf = f_num

    out_v = np.ascontiguousarray(verts_f32[unique_corners[:, 0]], dtype="<f4")
    out_n = np.ascontiguousarray(norms_f32[unique_corners[:, 1]], dtype="<f4")
    out_f = np.ascontiguousarray(inverse.reshape(f_num, 3), dtype="<i4")

    parts = [
        struct.pack("<4i", nvbuf, nnbuf, ntbuf, nfbuf),
        out_v.tobytes(),
        out_n.tobytes(),
    ]
    if has_uv:
        out_uv = np.ascontiguousarray(uvs_f32[unique_corners[:, 2]], dtype="<f4")
        parts.append(out_uv.tobytes())
    parts.append(out_f.tobytes())
    return b"".join(parts), has_volume


def _encode_texture_png(
    model: Any, tex_id: int
) -> Tuple[bytes, str, Optional[str], Optional[str]]:
    """Serialize compiled texture ``tex_id`` from ``model`` into PNG bytes.

    Returns ``(png_bytes, type_str, gridsize, gridlayout)``.
    """
    import mujoco  # lazy

    h = int(model.tex_height[tex_id])
    w = int(model.tex_width[tex_id])
    c = int(model.tex_nchannel[tex_id])
    adr = int(model.tex_adr[tex_id])
    if adr < 0:
        if not hasattr(mujoco, "mj_loadTexture"):
            raise ValueError(
                f"Texture {tex_id} is by-reference (tex_adr={adr}) and this MuJoCo build lacks mj_loadTexture"
            )
        pixels, _colorspace = mujoco.mj_loadTexture(model, tex_id)
        raw = np.ascontiguousarray(pixels, dtype=np.uint8)
        h, w, c = raw.shape
    else:
        raw = np.asarray(model.tex_data[adr : adr + h * w * c], dtype=np.uint8).reshape(
            h, w, c
        )

    tex_type = int(model.tex_type[tex_id])
    if tex_type == int(mujoco.mjtTexture.mjTEXTURE_CUBE):
        type_str = "cube"
    elif tex_type == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        type_str = "skybox"
    else:
        type_str = "2d"

    gridsize: Optional[str] = None
    gridlayout: Optional[str] = None
    if type_str in ("cube", "skybox"):
        if c != 3:
            # MuJoCo requires 3 channels for cube/skybox textures loaded from PNG.
            if c == 4:
                raw = raw[:, :, :3]
            elif c == 1:
                raw = np.repeat(raw, 3, axis=2)
            elif c == 2:
                raw = np.dstack([raw[:, :, :1], raw[:, :, :1], raw[:, :, 1:2]])
        if h == 6 * w:
            gridsize = "6 1"
            gridlayout = "RLUDFB"
        else:
            gridsize = "1 1"

    return _encode_png(raw), type_str, gridsize, gridlayout


def _rewrite_xml_with_extracted_assets(
    model: Any, xml_text: str
) -> Tuple[str, Dict[str, bytes]]:
    """Rewrite ``xml_text`` so all meshes, textures, and hfields use in-memory assets."""
    import mujoco  # lazy

    root = ET.fromstring(xml_text)
    assets: Dict[str, bytes] = {}

    for compiler in root.findall("compiler"):
        for attr in ("meshdir", "texturedir", "assetdir", "strippath"):
            compiler.attrib.pop(attr, None)

    # Also neutralize any default mesh scale/refpos/refquat so baked meshes aren't rescaled.
    for def_mesh in root.findall(".//default//mesh"):
        def_mesh.attrib.pop("scale", None)
        def_mesh.attrib.pop("refpos", None)
        def_mesh.attrib.pop("refquat", None)

    mesh_idx = 0
    for asset_sec in root.findall("asset"):
        for elem in list(asset_sec):
            if elem.tag == "mesh":
                if elem.find("plugin") is not None:
                    mesh_idx += 1
                    continue
                name = elem.get("name")
                mid = -1
                if name:
                    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, name)
                if mid < 0 and mesh_idx < int(model.nmesh):
                    mid = mesh_idx
                mesh_idx += 1
                if mid < 0 or mid >= int(model.nmesh):
                    continue

                msh_name = f"__urlab_mesh_{mid}.msh"
                msh_bytes, has_volume = _encode_mesh_msh(
                    model, mid, bake_transform=True
                )
                assets[msh_name] = msh_bytes

                old_inertia = elem.get("inertia")
                old_material = elem.get("material")
                old_class = elem.get("class")
                old_maxhullvert = elem.get("maxhullvert")
                elem.attrib.clear()
                if name:
                    elem.set("name", name)
                if old_class:
                    elem.set("class", old_class)
                elem.set("file", msh_name)
                elem.set("scale", "1 1 1")
                elem.set("refpos", "0 0 0")
                elem.set("refquat", "1 0 0 0")
                if old_inertia == "shell" or not has_volume:
                    elem.set("inertia", "shell")
                elif old_inertia in ("convex", "legacy"):
                    elem.set("inertia", old_inertia)
                else:
                    elem.set("inertia", "legacy")
                if old_maxhullvert:
                    elem.set("maxhullvert", old_maxhullvert)
                if old_material:
                    elem.set("material", old_material)

            elif elem.tag == "texture":
                name = elem.get("name")
                tid = -1
                if name:
                    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, name)
                if tid < 0:
                    # Match by order among texture elements
                    all_tex = asset_sec.findall("texture")
                    try:
                        idx = all_tex.index(elem)
                        if idx < int(model.ntex):
                            tid = idx
                    except ValueError:
                        pass
                if tid < 0 or tid >= int(model.ntex):
                    continue

                png_name = f"__urlab_tex_{tid}.png"
                png_bytes, type_str, gridsize, gridlayout = _encode_texture_png(
                    model, tid
                )
                assets[png_name] = png_bytes

                old_colorspace = elem.get("colorspace")
                old_class = elem.get("class")
                elem.attrib.clear()
                if name:
                    elem.set("name", name)
                if old_class:
                    elem.set("class", old_class)
                elem.set("type", type_str)
                elem.set("file", png_name)
                elem.set("content_type", "image/png")
                if old_colorspace:
                    elem.set("colorspace", old_colorspace)
                if gridsize:
                    elem.set("gridsize", gridsize)
                if gridlayout:
                    elem.set("gridlayout", gridlayout)

            elif elem.tag == "hfield":
                name = elem.get("name")
                hid = -1
                if name:
                    hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, name)
                if hid < 0:
                    all_hf = asset_sec.findall("hfield")
                    try:
                        idx = all_hf.index(elem)
                        if idx < int(model.nhfield):
                            hid = idx
                    except ValueError:
                        pass
                if hid < 0 or hid >= int(model.nhfield):
                    continue
                nrow = int(model.hfield_nrow[hid])
                ncol = int(model.hfield_ncol[hid])
                adr = int(model.hfield_adr[hid])
                data = np.asarray(
                    model.hfield_data[adr : adr + nrow * ncol], dtype=np.float32
                ).reshape(nrow, ncol)
                flipped = data[::-1, :].reshape(-1)
                elem.attrib.pop("file", None)
                elem.attrib.pop("content_type", None)
                elem.set("nrow", str(nrow))
                elem.set("ncol", str(ncol))
                elem.set("elevation", " ".join(f"{float(x):.7g}" for x in flipped))

    return ET.tostring(root, encoding="unicode"), assets


def _fmt_floats(values: Any) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.asarray(values).reshape(-1))


def synthesize_xml_and_assets(model: Any) -> Tuple[str, Dict[str, bytes]]:
    """Synthesize a self-contained ``(xml_text, assets)`` bundle directly from ``MjModel``.

    Used when ``mj_saveLastXML`` is unavailable (for example when ``model`` was
    loaded from ``.mjb``, compiled via ``MjSpec.compile()``, or when another XML
    model was parsed later in the same process).
    """
    import mujoco  # lazy

    assets: Dict[str, bytes] = {}
    root = ET.Element("mujoco", {"model": "synthesized"})
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "autolimits": "true", "inertiafromgeom": "false"},
    )

    # Visual settings
    vis = getattr(model, "vis", None)
    if vis is not None:
        vis_elem = ET.SubElement(root, "visual")
        glob = getattr(vis, "global_", None)
        if glob is not None:
            ET.SubElement(
                vis_elem,
                "global",
                {
                    "fovy": f"{float(glob.fovy):.6g}",
                    "ipd": f"{float(glob.ipd):.6g}",
                    "azimuth": f"{float(glob.azimuth):.6g}",
                    "elevation": f"{float(glob.elevation):.6g}",
                    "glow": f"{float(glob.glow):.6g}",
                    "offwidth": str(max(int(glob.offwidth), 64)),
                    "offheight": str(max(int(glob.offheight), 64)),
                },
            )
        hl = getattr(vis, "headlight", None)
        if hl is not None:
            ET.SubElement(
                vis_elem,
                "headlight",
                {
                    "ambient": _fmt_floats(hl.ambient),
                    "diffuse": _fmt_floats(hl.diffuse),
                    "specular": _fmt_floats(hl.specular),
                    "active": str(int(hl.active)),
                },
            )
        vmap = getattr(vis, "map", None)
        if vmap is not None:
            ET.SubElement(
                vis_elem,
                "map",
                {
                    "znear": f"{float(vmap.znear):.6g}",
                    "zfar": f"{float(vmap.zfar):.6g}",
                    "fogstart": f"{float(vmap.fogstart):.6g}",
                    "fogend": f"{float(vmap.fogend):.6g}",
                    "haze": f"{float(vmap.haze):.6g}",
                    "shadowclip": f"{float(vmap.shadowclip):.6g}",
                    "shadowscale": f"{float(vmap.shadowscale):.6g}",
                },
            )

    # Assets: textures, materials, meshes, hfields
    if (
        int(model.ntex) > 0
        or int(model.nmat) > 0
        or int(model.nmesh) > 0
        or int(model.nhfield) > 0
    ):
        asset_elem = ET.SubElement(root, "asset")
        tex_names: Dict[int, str] = {}
        for tid in range(int(model.ntex)):
            tname = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, tid)
                or f"__tex_{tid}"
            )
            tex_names[tid] = tname
            png_name = f"__urlab_tex_{tid}.png"
            png_bytes, type_str, gridsize, gridlayout = _encode_texture_png(model, tid)
            assets[png_name] = png_bytes
            t_attrib = {
                "name": tname,
                "type": type_str,
                "file": png_name,
                "content_type": "image/png",
            }
            if hasattr(model, "tex_colorspace"):
                cs = int(model.tex_colorspace[tid])
                if cs == int(mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR):
                    t_attrib["colorspace"] = "linear"
                elif cs == int(mujoco.mjtColorSpace.mjCOLORSPACE_SRGB):
                    t_attrib["colorspace"] = "srgb"
            if gridsize:
                t_attrib["gridsize"] = gridsize
            if gridlayout:
                t_attrib["gridlayout"] = gridlayout
            ET.SubElement(asset_elem, "texture", t_attrib)

        mat_names: Dict[int, str] = {}
        role_map = {
            1: "rgb",
            2: "normal",
            3: "occlusion",
            4: "roughness",
            5: "metallic",
            6: "opacity",
            7: "emissive",
            8: "orm",
        }
        for mid in range(int(model.nmat)):
            mname = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mid)
                or f"__mat_{mid}"
            )
            mat_names[mid] = mname
            m_attrib = {
                "name": mname,
                "rgba": _fmt_floats(model.mat_rgba[mid]),
                "specular": f"{float(model.mat_specular[mid]):.6g}",
                "shininess": f"{float(model.mat_shininess[mid]):.6g}",
                "reflectance": f"{float(model.mat_reflectance[mid]):.6g}",
                "emission": f"{float(model.mat_emission[mid]):.6g}",
                "texrepeat": _fmt_floats(model.mat_texrepeat[mid]),
                "texuniform": "true" if int(model.mat_texuniform[mid]) else "false",
            }
            if hasattr(model, "mat_metallic") and float(model.mat_metallic[mid]) >= 0:
                m_attrib["metallic"] = f"{float(model.mat_metallic[mid]):.6g}"
            if hasattr(model, "mat_roughness") and float(model.mat_roughness[mid]) >= 0:
                m_attrib["roughness"] = f"{float(model.mat_roughness[mid]):.6g}"

            texids = np.asarray(model.mat_texid[mid]).reshape(-1)
            non_rgb = [
                (role_idx, int(texids[role_idx]))
                for role_idx in range(1, len(texids))
                if role_idx != 1 and int(texids[role_idx]) >= 0
            ]
            if not non_rgb and len(texids) > 1 and int(texids[1]) >= 0:
                m_attrib["texture"] = tex_names[int(texids[1])]
            elif not non_rgb and len(texids) == 1 and int(texids[0]) >= 0:
                m_attrib["texture"] = tex_names[int(texids[0])]
            mat_el = ET.SubElement(asset_elem, "material", m_attrib)
            if non_rgb:
                for role_idx in range(1, len(texids)):
                    tid = int(texids[role_idx])
                    if tid >= 0 and role_idx in role_map:
                        ET.SubElement(
                            mat_el,
                            "layer",
                            {"role": role_map[role_idx], "texture": tex_names[tid]},
                        )

        mesh_names: Dict[int, str] = {}
        for mesh_id in range(int(model.nmesh)):
            ms_name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
                or f"__mesh_{mesh_id}"
            )
            mesh_names[mesh_id] = ms_name
            msh_file = f"__urlab_mesh_{mesh_id}.msh"
            msh_bytes, has_volume = _encode_mesh_msh(
                model, mesh_id, bake_transform=True
            )
            assets[msh_file] = msh_bytes
            ET.SubElement(
                asset_elem,
                "mesh",
                {
                    "name": ms_name,
                    "file": msh_file,
                    "scale": "1 1 1",
                    "refpos": "0 0 0",
                    "refquat": "1 0 0 0",
                    "inertia": "legacy" if has_volume else "shell",
                },
            )

        hfield_names: Dict[int, str] = {}
        for hid in range(int(model.nhfield)):
            hname = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_HFIELD, hid)
                or f"__hfield_{hid}"
            )
            hfield_names[hid] = hname
            nrow = int(model.hfield_nrow[hid])
            ncol = int(model.hfield_ncol[hid])
            adr = int(model.hfield_adr[hid])
            data = np.asarray(
                model.hfield_data[adr : adr + nrow * ncol], dtype=np.float32
            ).reshape(nrow, ncol)
            flipped = data[::-1, :].reshape(-1)
            ET.SubElement(
                asset_elem,
                "hfield",
                {
                    "name": hname,
                    "size": _fmt_floats(model.hfield_size[hid]),
                    "nrow": str(nrow),
                    "ncol": str(ncol),
                    "elevation": " ".join(f"{float(x):.7g}" for x in flipped),
                },
            )
    else:
        mat_names = {}
        mesh_names = {}
        hfield_names = {}

    geom_type_map = {
        int(mujoco.mjtGeom.mjGEOM_PLANE): ("plane", 3),
        int(mujoco.mjtGeom.mjGEOM_HFIELD): ("hfield", 0),
        int(mujoco.mjtGeom.mjGEOM_SPHERE): ("sphere", 1),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): ("capsule", 2),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): ("ellipsoid", 3),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): ("cylinder", 2),
        int(mujoco.mjtGeom.mjGEOM_BOX): ("box", 3),
        int(mujoco.mjtGeom.mjGEOM_MESH): ("mesh", 0),
        int(mujoco.mjtGeom.mjGEOM_SDF): ("sdf", 0),
    }
    jnt_type_map = {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }

    def _add_body_elements(parent_elem: ET.Element, body_id: int) -> None:
        # Joints
        for jid in range(int(model.njnt)):
            if int(model.jnt_bodyid[jid]) != body_id:
                continue
            jtype = jnt_type_map.get(int(model.jnt_type[jid]), "hinge")
            j_attrib: Dict[str, str] = {"type": jtype}
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if jname:
                j_attrib["name"] = jname
            if jtype != "free":
                j_attrib["pos"] = _fmt_floats(model.jnt_pos[jid])
                if jtype != "ball":
                    j_attrib["axis"] = _fmt_floats(model.jnt_axis[jid])
                if int(model.jnt_limited[jid]):
                    j_attrib["limited"] = "true"
                    j_attrib["range"] = _fmt_floats(model.jnt_range[jid])
            ET.SubElement(parent_elem, "joint", j_attrib)

        # Geoms
        for gid in range(int(model.ngeom)):
            if int(model.geom_bodyid[gid]) != body_id:
                continue
            gtype_id = int(model.geom_type[gid])
            gtype_str, nsize = geom_type_map.get(gtype_id, ("sphere", 1))
            g_pos = np.asarray(model.geom_pos[gid], dtype=np.float64).copy()
            g_quat = np.asarray(model.geom_quat[gid], dtype=np.float64).copy()
            dataid = int(model.geom_dataid[gid])

            if gtype_str in ("mesh", "sdf") and dataid >= 0:
                m_pos = np.asarray(model.mesh_pos[dataid], dtype=np.float64)
                m_quat = np.asarray(model.mesh_quat[dataid], dtype=np.float64)
                neg_pos = np.empty(3, dtype=np.float64)
                neg_quat = np.empty(4, dtype=np.float64)
                out_pos = np.empty(3, dtype=np.float64)
                out_quat = np.empty(4, dtype=np.float64)
                mujoco.mju_negPose(neg_pos, neg_quat, m_pos, m_quat)
                mujoco.mju_mulPose(out_pos, out_quat, g_pos, g_quat, neg_pos, neg_quat)
                g_pos, g_quat = out_pos, out_quat

            g_attrib: Dict[str, str] = {
                "type": gtype_str,
                "pos": _fmt_floats(g_pos),
                "quat": _fmt_floats(g_quat),
                "group": str(int(model.geom_group[gid])),
                "contype": str(int(model.geom_contype[gid])),
                "conaffinity": str(int(model.geom_conaffinity[gid])),
                "rgba": _fmt_floats(model.geom_rgba[gid]),
            }
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if gname:
                g_attrib["name"] = gname
            if nsize > 0:
                sz = np.asarray(model.geom_size[gid], dtype=np.float64)[:nsize]
                if gtype_str == "plane":
                    sz = np.maximum(sz, np.array([1e-3, 1e-3, 1e-3]))
                g_attrib["size"] = _fmt_floats(sz)
            if gtype_str in ("mesh", "sdf") and dataid in mesh_names:
                g_attrib["mesh"] = mesh_names[dataid]
            elif gtype_str == "hfield" and dataid in hfield_names:
                g_attrib["hfield"] = hfield_names[dataid]
            matid = int(model.geom_matid[gid])
            if matid >= 0 and matid in mat_names:
                g_attrib["material"] = mat_names[matid]
            ET.SubElement(parent_elem, "geom", g_attrib)

        # Sites
        for sid in range(int(model.nsite)):
            if int(model.site_bodyid[sid]) != body_id:
                continue
            stype_id = int(model.site_type[sid])
            stype_str, nsize = geom_type_map.get(stype_id, ("sphere", 1))
            s_attrib: Dict[str, str] = {
                "type": stype_str,
                "pos": _fmt_floats(model.site_pos[sid]),
                "quat": _fmt_floats(model.site_quat[sid]),
                "group": str(int(model.site_group[sid])),
                "rgba": _fmt_floats(model.site_rgba[sid]),
            }
            sname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid)
            if sname:
                s_attrib["name"] = sname
            if nsize > 0:
                s_attrib["size"] = _fmt_floats(np.asarray(model.site_size[sid])[:nsize])
            matid = int(model.site_matid[sid])
            if matid >= 0 and matid in mat_names:
                s_attrib["material"] = mat_names[matid]
            ET.SubElement(parent_elem, "site", s_attrib)

        # Cameras
        for cid in range(int(model.ncam)):
            if int(model.cam_bodyid[cid]) != body_id:
                continue
            c_attrib: Dict[str, str] = {
                "pos": _fmt_floats(model.cam_pos[cid]),
                "quat": _fmt_floats(model.cam_quat[cid]),
                "fovy": f"{float(model.cam_fovy[cid]):.6g}",
                "ipd": f"{float(model.cam_ipd[cid]):.6g}",
            }
            cname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
            if cname:
                c_attrib["name"] = cname
            if hasattr(model, "cam_orthographic") and int(model.cam_orthographic[cid]):
                c_attrib["orthographic"] = "true"
            if hasattr(model, "cam_resolution"):
                res = np.asarray(model.cam_resolution[cid]).reshape(-1)
                if len(res) == 2 and int(res[0]) > 0 and int(res[1]) > 0:
                    c_attrib["resolution"] = f"{int(res[0])} {int(res[1])}"
            if hasattr(model, "cam_sensorsize") and hasattr(model, "cam_intrinsic"):
                ss = np.asarray(model.cam_sensorsize[cid]).reshape(-1)
                intr = np.asarray(model.cam_intrinsic[cid]).reshape(-1)
                if len(ss) == 2 and float(ss[0]) > 0 and float(ss[1]) > 0:
                    c_attrib["sensorsize"] = _fmt_floats(ss)
                    c_attrib["focal"] = _fmt_floats(intr[:2])
                    c_attrib["principal"] = _fmt_floats(intr[2:4])
                    if "resolution" not in c_attrib:
                        c_attrib["resolution"] = "640 480"
                    c_attrib.pop("fovy", None)
            ET.SubElement(parent_elem, "camera", c_attrib)

        # Lights
        for lid in range(int(model.nlight)):
            if int(model.light_bodyid[lid]) != body_id:
                continue
            if hasattr(model, "light_directional"):
                is_directional = bool(int(model.light_directional[lid]))
            elif hasattr(model, "light_type"):
                dir_enum = int(
                    getattr(
                        getattr(mujoco, "mjtLightType", None),
                        "mjLIGHT_DIRECTIONAL",
                        1,
                    )
                )
                is_directional = int(model.light_type[lid]) == dir_enum
            else:
                is_directional = False
            l_attrib: Dict[str, str] = {
                "pos": _fmt_floats(model.light_pos[lid]),
                "dir": _fmt_floats(model.light_dir[lid]),
                "directional": "true" if is_directional else "false",
                "castshadow": "true" if int(model.light_castshadow[lid]) else "false",
                "active": "true" if int(model.light_active[lid]) else "false",
                "diffuse": _fmt_floats(model.light_diffuse[lid]),
                "ambient": _fmt_floats(model.light_ambient[lid]),
                "specular": _fmt_floats(model.light_specular[lid]),
                "cutoff": f"{float(model.light_cutoff[lid]):.6g}",
                "exponent": f"{float(model.light_exponent[lid]):.6g}",
                "attenuation": _fmt_floats(model.light_attenuation[lid]),
            }
            lname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_LIGHT, lid)
            if lname:
                l_attrib["name"] = lname
            if hasattr(model, "light_bulbradius"):
                l_attrib["bulbradius"] = f"{float(model.light_bulbradius[lid]):.6g}"
            if hasattr(model, "light_intensity"):
                l_attrib["intensity"] = f"{float(model.light_intensity[lid]):.6g}"
            ET.SubElement(parent_elem, "light", l_attrib)

        # Child bodies
        for child_id in range(1, int(model.nbody)):
            if int(model.body_parentid[child_id]) != body_id:
                continue
            b_attrib: Dict[str, str] = {
                "pos": _fmt_floats(model.body_pos[child_id]),
                "quat": _fmt_floats(model.body_quat[child_id]),
            }
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, child_id)
            if bname:
                b_attrib["name"] = bname
            if int(model.body_mocapid[child_id]) >= 0:
                b_attrib["mocap"] = "true"
            body_el = ET.SubElement(parent_elem, "body", b_attrib)
            mass = float(model.body_mass[child_id])
            inertia = np.asarray(model.body_inertia[child_id], dtype=np.float64)
            if mass > 0 and np.all(inertia > 0):
                ET.SubElement(
                    body_el,
                    "inertial",
                    {
                        "pos": _fmt_floats(model.body_ipos[child_id]),
                        "quat": _fmt_floats(model.body_iquat[child_id]),
                        "mass": f"{mass:.9g}",
                        "diaginertia": _fmt_floats(inertia),
                    },
                )
            _add_body_elements(body_el, child_id)

    worldbody = ET.SubElement(root, "worldbody")
    _add_body_elements(worldbody, 0)

    return ET.tostring(root, encoding="unicode"), assets


def recover_xml_and_assets(
    model: Any, spec: Any = None
) -> Optional[Tuple[str, Dict[str, bytes]]]:
    """Recover or synthesize ``(xml_text, assets)`` from an in-memory ``MjModel``.

    1. If ``mj_saveLastXML`` succeeds and matches ``model``'s fingerprint, any
       external mesh/texture/hfield references are replaced in memory with binary
       ``.msh`` and ``.png`` assets extracted from ``model``.
    2. Otherwise, falls back to :func:`synthesize_xml_and_assets` directly from
       ``model``'s compiled buffers.
    """
    import mujoco  # lazy

    if spec is None:
        spec = getattr(model, "_urlab_spec", None)

    with tempfile.TemporaryDirectory(prefix="urlab_xml_") as tmp:
        path = os.path.join(tmp, "recovered.xml")
        raw_xml: Optional[str] = None
        try:
            mujoco.mj_saveLastXML(path, model)
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as handle:
                    raw_xml = handle.read()
        except (ValueError, RuntimeError, mujoco.FatalError) as exc:
            logger.debug("mj_saveLastXML failed: %s", exc)

    if raw_xml:
        if (
            not _references_files(raw_xml)
            and int(model.nmesh) == 0
            and int(model.ntex) == 0
            and int(model.nhfield) == 0
        ):
            try:
                round_trip = mujoco.MjModel.from_xml_string(raw_xml)
                if model_fingerprint(round_trip) == model_fingerprint(model):
                    return raw_xml, {}
            except (ValueError, mujoco.FatalError):
                pass
        try:
            rewritten_xml, assets = _rewrite_xml_with_extracted_assets(model, raw_xml)
            round_trip = mujoco.MjModel.from_xml_string(rewritten_xml, assets=assets)
            if model_fingerprint(round_trip) == model_fingerprint(model):
                return rewritten_xml, assets
        except Exception as exc:
            logger.debug("rewritten XML did not round-trip: %s", exc)

    try:
        synth_xml, synth_assets = synthesize_xml_and_assets(model)
        round_trip = mujoco.MjModel.from_xml_string(synth_xml, assets=synth_assets)
        if _visual_fingerprint(round_trip) == _visual_fingerprint(model):
            return synth_xml, synth_assets
    except Exception as exc:
        logger.debug("synthesized XML did not round-trip: %s", exc)
    return None


def export_compiled_model_bundle(model: Any) -> Tuple[bytes, Dict[str, bytes]]:
    """Export ``(xml_bytes, assets)`` in memory from any compiled ``MjModel``."""
    recovered = recover_xml_and_assets(model)
    if recovered is not None:
        xml_text, assets = recovered
        return xml_text.encode("utf-8"), assets
    xml_text, assets = synthesize_xml_and_assets(model)
    return xml_text.encode("utf-8"), assets


def recover_xml(model: Any) -> Optional[str]:
    """MJCF text for ``model``, or ``None`` when it cannot be recovered without assets."""
    import mujoco  # lazy

    with tempfile.TemporaryDirectory(prefix="urlab_xml_") as tmp:
        path = os.path.join(tmp, "recovered.xml")
        try:
            mujoco.mj_saveLastXML(path, model)
        except (ValueError, RuntimeError, mujoco.FatalError) as exc:
            logger.debug("mj_saveLastXML failed: %s", exc)
            return None
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        if _references_files(text):
            logger.debug("recovered XML references asset files; not usable "
                         "without their directory")
            return None
        try:
            round_trip = mujoco.MjModel.from_xml_string(text)
        except (ValueError, mujoco.FatalError) as exc:
            logger.debug("recovered XML did not recompile: %s", exc)
            return None
    if model_fingerprint(round_trip) != model_fingerprint(model):
        logger.debug("recovered XML is a different model; discarding")
        return None
    return text


def compiled_model_bytes(
    model: Any, *, server: Any = None, allow_version_skew: bool = False,
) -> bytes:
    """Serialise ``model`` to MJB bytes, refusing an unvouched version skew."""
    import mujoco  # lazy

    client_version = local_mujoco_version()
    server_version = server_mujoco_version(server)
    if not allow_version_skew and client_version != server_version:
        raise ModelVersionMismatch(
            client_version, server_version,
            "The model could not be sent as MJCF either (no model_xml= was "
            "given and its XML could not be recovered from memory).",
        )
    size = int(mujoco.mj_sizeModel(model))
    buffer = np.empty(size, dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return buffer.tobytes()


def send_model(
    server: Any,
    model: Any,
    *,
    model_xml: Optional[Any] = None,
    asset_root: Optional[str] = None,
    allow_version_skew: bool = False,
) -> str:
    """Put ``model`` on a :class:`~urlab_client.RenderServer` and return the
    route taken.

    Routes, in preference order (the returned string is one of these):

    ``"xml"``
        ``model_xml`` was supplied -- a path, XML text, or bytes. The server
        compiles it with its own libmujoco, so version skew cannot bite.
    ``"xml_recovered"``
        ``model``'s MJCF was recovered from MuJoCo and *verified* to recompile
        into the same model (see :func:`recover_xml`), or an equivalent MJCF and
        asset bundle was synthesized from the compiled model
        (see :func:`recover_xml_and_assets`).
    ``"mjb"``
        Last resort: a compiled model, gated by :func:`compiled_model_bytes`
        on the MuJoCo version the server reports.
    """
    if model_xml is not None:
        server.load_xml(model_xml, asset_root=asset_root)
        return "xml"

    recovered = recover_xml(model)
    if recovered is not None:
        server.load_xml(recovered, asset_root=asset_root)
        return "xml_recovered"

    recovered_bundle = recover_xml_and_assets(model)
    if recovered_bundle is not None:
        xml_text, assets = recovered_bundle
        server.load_xml(xml_text, assets=assets)
        return "xml_recovered"

    mjb = compiled_model_bytes(model, server=server, allow_version_skew=allow_version_skew)
    server.load_mjb(mjb)
    return "mjb"
