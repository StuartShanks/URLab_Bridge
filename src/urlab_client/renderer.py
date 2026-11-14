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

"""A drop-in replacement for ``mujoco.Renderer`` that renders through Unreal.

Same constructor, same ``update_scene`` / ``render`` / depth+segmentation
toggles, same ``HxWx3`` uint8 RGB out -- so a stock MuJoCo script changes one
import line (plan step 12, decision D11)::

    # from mujoco import Renderer
    from urlab_client import Renderer

    renderer = Renderer(model, height=480, width=640)   # spawns a server
    renderer.update_scene(data, camera="wrist")
    rgb = renderer.render()

and ``patch_mujoco()`` does even that much for you.

**This is a network round trip, not a local rasterise.** Every ``render()``
pushes the model's body/camera world poses to a separate Unreal process and
waits for pixels to come back: expect single-digit-to-tens of milliseconds per
frame on localhost against tens of microseconds for MuJoCo's own OpenGL path,
and a real network's latency off-box. What you buy is photorealism, not speed.
Render fewer cameras, keep the process alive across frames (constructing a
``Renderer`` boots Unreal, which takes tens of seconds), and use
:class:`~urlab_client.RenderPool` when one instance's serial camera loop is the
bottleneck.

Deliberate differences from ``mujoco.Renderer``, all of them because the
rendering happens elsewhere:

* ``render()`` requires a prior ``update_scene(data)``. MuJoCo would happily
  rasterise an empty scene; we have no state to push, so this raises rather
  than sending a poseless frame.
* No offscreen-framebuffer size check. ``model.vis.global_.offwidth`` bounds
  MuJoCo's own GL buffer and means nothing to Unreal, so a size MuJoCo would
  reject renders fine here.
* Requested ``height``/``width`` and RGB mode are job-scoped camera overrides;
  the installed scene configuration is restored by the server after capture.
* ``font_scale`` is accepted and ignored: there is no ``mjr`` text overlay on
  this path.
* ``enable_depth_rendering()`` returns camera-forward axial depth in metres.
  Invalid native samples fail materialization; background and values beyond the
  effective range are represented by the effective far distance.
* ``enable_segmentation_rendering()`` returns MuJoCo-compatible ``HxWx2`` int32
  pairs. The typed service carries neutral geometry/body kinds; this facade is
  the boundary that translates them to ``mjOBJ_GEOM`` / ``mjOBJ_BODY``.
* ``scene_option`` steers the *local* ``MjvScene`` (so ``.scene`` stays
  faithful and camera resolution is exact); Unreal draws its own materials, so
  visualisation flags such as contact points or transparency do not cross the
  wire. Overlays that do exist server-side are the debug tier, not this.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import socket
import threading
import weakref
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Type, Union

import numpy as np

from . import viewer_sync
from .model_transfer import compiled_model_bytes, recover_xml, recover_xml_and_assets
from .errors import URLabRPCError, URLabTimeoutError
from .render_client import USER_CAMERA, OwnerLease, RenderClient, _direction_quaternion
from .render_server import RenderServer

__all__ = ["Renderer", "patch_mujoco", "unpatch_mujoco"]

logger = logging.getLogger(__name__)

# Typed per-job camera override token used by the supported RGB path.
_MODE_COLOUR = "real"
_MODE_DEPTH = "depth"
_MODE_INSTANCE = "instance"
_NEUTRAL_GEOMETRY = 1
_NEUTRAL_BODY = 2

_DEFAULT_PROBE_ENDPOINTS: Tuple[str, ...] = (
    "tcp://127.0.0.1:8086",
    "grpc://127.0.0.1:8085",
    "tcp://127.0.0.1:5559",
    "grpc://127.0.0.1:50055",
    "grpc://127.0.0.1:50051",
)
_LAST_AUTO_ATTACHED_RENDERER: Optional["weakref.ReferenceType[Renderer]"] = None


def _normalize_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip()
    if "://" not in endpoint:
        return f"grpc://{endpoint}"
    return endpoint


def _probe_tcp_endpoint(endpoint: str, timeout_s: float = 0.05) -> bool:
    host_port = endpoint.split("://", 1)[-1]
    if ":" not in host_port:
        return False
    host, port_str = host_port.rsplit(":", 1)
    try:
        port = int(port_str)
    except ValueError:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _discover_default_endpoint() -> Optional[str]:
    for env_key in ("URLAB_ENDPOINT", "URLAB_RENDER_ENDPOINT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return _normalize_endpoint(val)
    for candidate in _DEFAULT_PROBE_ENDPOINTS:
        if _probe_tcp_endpoint(candidate):
            return candidate
    return None


_DECODE_POOL_LOCK = threading.Lock()
_DECODE_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _get_decode_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _DECODE_POOL
    if _DECODE_POOL is None:
        with _DECODE_POOL_LOCK:
            if _DECODE_POOL is None:
                _DECODE_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=12, thread_name_prefix="urlab_rgb_decode"
                )
    return _DECODE_POOL


def _copy_rgb_strip(src: np.ndarray, dst: np.ndarray, y0: int, y1: int) -> None:
    if not _fast_rgb_copy(src[y0:y1], dst[y0:y1]):
        dst[y0:y1] = src[y0:y1, :, :3]


def _fast_rgb_copy_impl(src: np.ndarray, dst: np.ndarray) -> None:
    """RGBA->RGB via overlapping unaligned uint32 stores (4 bytes per pixel).

    NumPy has no vectorised 4->3 byte strided kernel, so ``src[..., :3]`` runs a
    scalar per-byte loop. Writing each pixel's whole uint32 at a 3-byte stride
    lets the copy run as one word per pixel; the stray alpha byte is overwritten
    by the next pixel's red. The final pixel is written separately so nothing is
    stored past the end of ``dst``.
    """
    n = src.shape[0] * src.shape[1]
    words = src.reshape(-1).view(np.uint32)
    flat = dst.reshape(-1)
    if n > 1:
        sink = np.ndarray(
            shape=(n - 1,), dtype=np.uint32, buffer=flat, offset=0, strides=(3,)
        )
        sink[...] = words[: n - 1]
    flat[3 * (n - 1) : 3 * n] = src.reshape(-1, 4)[n - 1, :3]


def _probe_fast_rgb_copy() -> bool:
    try:
        rng = np.random.default_rng(0)
        probe = rng.integers(0, 256, size=(7, 13, 4), dtype=np.uint8)
        out = np.empty((7, 13, 3), dtype=np.uint8)
        _fast_rgb_copy_impl(probe, out)
        return bool(np.array_equal(out, probe[:, :, :3]))
    except (TypeError, ValueError):
        return False


_FAST_RGB_OK: Optional[bool] = None


def _fast_rgb_copy(src: np.ndarray, dst: np.ndarray) -> bool:
    """Returns True if the fast path handled the copy."""
    global _FAST_RGB_OK
    if _FAST_RGB_OK is None:
        _FAST_RGB_OK = _probe_fast_rgb_copy()
    if (
        not _FAST_RGB_OK
        or not src.flags.c_contiguous
        or not dst.flags.c_contiguous
        or src.size == 0
    ):
        return False
    _fast_rgb_copy_impl(src, dst)
    return True


def _rgba_to_rgb(rgba: np.ndarray, *, strips: int = 8) -> np.ndarray:
    height, width = int(rgba.shape[0]), int(rgba.shape[1])
    if height * width < 500_000 or strips <= 1:
        out = np.empty((height, width, 3), dtype=np.uint8)
        if not _fast_rgb_copy(rgba, out):
            out[...] = rgba[:, :, :3]
        return out
    out = np.empty((height, width, 3), dtype=np.uint8)
    pool = _get_decode_pool()
    n = min(strips, height)
    step = (height + n - 1) // n
    futs = [
        pool.submit(_copy_rgb_strip, rgba, out, i * step, min((i + 1) * step, height))
        for i in range(n)
        if i * step < height
    ]
    for fut in futs:
        fut.result()
    return out


class Renderer:
    """Renders MuJoCo scenes through a URLab (Unreal) render server.

    Signature-compatible with :class:`mujoco.Renderer`; see the module
    docstring for the handful of deliberate behavioural differences and for the
    latency this trades away.

    Beyond the MuJoCo signature (all keyword-only, all optional):

    ``client``
        An existing :class:`~urlab_client.RenderClient` to render through.
    ``endpoint``
        ``host`` / ``host:port`` of an already-running server to attach to.
    ``server``
        An existing :class:`~urlab_client.RenderServer`.
    ``launch``
        Keyword arguments for :meth:`RenderServer.launch` when none of the
        above is given (the default: **spawn a server**, step 11).
    ``model_xml`` / ``asset_root``
        The MJCF this model was compiled from. Strongly preferred: it removes
        every version-lock question (see :mod:`urlab_client.model_transfer`).
    ``delay``
        Seconds of server-side latency-ring sampling; 0 (default) is an
        exact, blocking, fresh render of the state just pushed.
    """

    def __init__(
        self,
        model: Any,
        height: int = 240,
        width: int = 320,
        max_geom: int = 10000,
        font_scale: Any = None,
        *,
        client: Optional[RenderClient] = None,
        endpoint: Optional[str] = None,
        uri: Optional[str] = None,
        server: Optional[RenderServer] = None,
        launch: Optional[Dict[str, Any]] = None,
        model_xml: Optional[Any] = None,
        asset_root: Optional[str] = None,
        spec: Optional[Any] = None,
        assets: Optional[Mapping[str, bytes]] = None,
        allow_version_skew: bool = False,
        delay: float = 0.0,
        timeout_ms: int = 10_000,
        load_model: bool = True,
    ) -> None:
        import mujoco  # lazy: urlab_client itself must import without mujoco

        del font_scale  # accepted for signature compatibility; no mjr text here
        if uri is not None:
            if endpoint is not None:
                raise ValueError("pass at most one of endpoint= or uri=")
            endpoint = uri

        self._client: Optional[RenderClient] = None
        self._server: Optional[RenderServer] = None
        self._owns_client = False
        self._owns_server = False
        self._lease: Optional[OwnerLease] = None
        self._closed = False

        self._model = model
        self._spec = spec
        self._explicit_assets: Optional[Dict[str, bytes]] = (
            dict(assets) if assets is not None else None
        )
        self._height = int(height)
        self._width = int(width)
        self._delay = float(delay)
        if self._delay != 0.0:
            raise NotImplementedError(
                "capture history/delivery delay is not part of the typed render contract yet"
            )
        self._timeout_ms = int(timeout_ms)
        self._scene = mujoco.MjvScene(model=model, maxgeom=int(max_geom))
        self._scene_option = mujoco.MjvOption()
        self._depth_rendering = False
        self._segmentation_rendering = False
        self._warned_resample = False
        self._warned_unnamed_camera = False
        self._owner = None
        self._revision = ""
        self._frame_id = 0
        self._depth_clip_cache: Dict[Tuple[str, str], Tuple[float, float]] = {}

        self._data: Any = None
        self._camera_name: str = USER_CAMERA
        self._user_pose: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

        self._route = ""
        try:
            self._connect(client=client, endpoint=endpoint, server=server,
                          launch=launch)
            if self._server is not None:
                self._owner = self._server.attach_owner()
            else:
                self._owner = self.client.claim_owner(wait_timeout_s=self._timeout_ms / 1000.0)
                self._lease = OwnerLease(self.client, self._owner)
            if load_model:
                self._route, installed = self._install_model(
                    model_xml, asset_root, allow_version_skew)
                self._revision = str(installed["scene_revision"])
        except BaseException:
            self.close()
            raise

    # -- connection --------------------------------------------------------
    def _connect(
        self,
        *,
        client: Optional[RenderClient],
        endpoint: Optional[str],
        server: Optional[RenderServer],
        launch: Optional[Dict[str, Any]],
    ) -> None:
        """Resolve where to render: an injected client, an existing server, an
        endpoint to attach to, or -- the default -- a server we spawn and own.

        Ownership is tracked so :meth:`close` never tears down a process or a
        connection the caller handed us.
        """
        global _LAST_AUTO_ATTACHED_RENDERER
        if sum(x is not None for x in (client, endpoint, server)) > 1:
            raise ValueError(
                "pass at most one of client=, endpoint=, server="
            )
        if client is not None:
            self._client = client
            return
        if server is not None:
            self._server = server
            self._client = server.client
            return
        if endpoint is None and launch is None:
            endpoint = _discover_default_endpoint()
        if endpoint is not None:
            endpoint = _normalize_endpoint(endpoint)
            # One auto-attached renderer per server: a new one closes the last.
            if _LAST_AUTO_ATTACHED_RENDERER is not None:
                prev = _LAST_AUTO_ATTACHED_RENDERER()
                if prev is not None and prev is not self and not prev._closed:
                    prev.close()
            self._server = RenderServer.attach(endpoint, data="auto")
            self._owns_server = True   # we made the wrapper; it kills nothing
            self._client = self._server.client
            _LAST_AUTO_ATTACHED_RENDERER = weakref.ref(self)
            return
        self._server = RenderServer.launch(**(launch or {}))
        self._owns_server = True
        self._client = self._server.client

    def _await(self, value: Any, timeout_s: float = 30.0) -> Any:
        return self.client.wait(value, wait_timeout_s=timeout_s)

    def _install_model(
        self, model_xml: Any, asset_root: Optional[str], allow_version_skew: bool
    ) -> Tuple[str, Any]:
        assert self._owner is not None
        if model_xml is not None:
            assets: Dict[str, bytes] = (
                dict(self._explicit_assets) if self._explicit_assets is not None else {}
            )
            if isinstance(model_xml, (str, os.PathLike)) and os.path.isfile(model_xml):
                path = os.fspath(model_xml)
                with open(path, "rb") as stream:
                    xml = stream.read()
                if not assets:
                    root = asset_root or os.path.dirname(os.path.abspath(path))
                    for directory, _, files in os.walk(root):
                        for filename in files:
                            full = os.path.join(directory, filename)
                            if os.path.abspath(full) == os.path.abspath(path):
                                continue
                            with open(full, "rb") as stream:
                                assets[os.path.relpath(full, root).replace(os.sep, "/")] = stream.read()
            else:
                xml = model_xml
            return "xml", self._install("install_xml", xml, assets=assets)
        recovered = recover_xml(self._model)
        if recovered is not None:
            return "xml_recovered", self._install("install_xml", recovered)
        recovered_bundle = recover_xml_and_assets(self._model, spec=self._spec)
        if recovered_bundle is not None:
            xml_text, bundle_assets = recovered_bundle
            if self._explicit_assets:
                bundle_assets = {**bundle_assets, **self._explicit_assets}
            return "xml_recovered", self._install("install_xml", xml_text, assets=bundle_assets)
        return "mjb", self._install("install_mjb", compiled_model_bytes(
            self._model, server=self.client, allow_version_skew=allow_version_skew))

    def _install(self, method: str, value: Any, **kwargs: Any) -> Mapping[str, Any]:
        kwargs.update(include_user_camera=True, wait_timeout_s=self._timeout_ms / 1000.0)
        if self._server is not None:
            return self._server._install(method, value, **kwargs)
        assert self._owner is not None
        return getattr(self.client, method)(self._owner, "", value, **kwargs)

    # -- mujoco.Renderer surface ------------------------------------------
    @property
    def model(self) -> Any:
        return self._model

    @property
    def scene(self) -> Any:
        """The local :class:`mujoco.MjvScene`, kept faithful so camera
        resolution and any viewer integration behave exactly as MuJoCo's."""
        return self._scene

    @property
    def height(self) -> int:
        return self._height

    @property
    def width(self) -> int:
        return self._width

    @property
    def client(self) -> RenderClient:
        assert self._client is not None
        return self._client

    @property
    def server(self) -> Optional[RenderServer]:
        return self._server

    @property
    def model_route(self) -> str:
        """How the model reached the server: ``xml`` / ``xml_recovered`` /
        ``mjb`` (URLab extension; see :mod:`urlab_client.model_transfer`)."""
        return self._route

    def enable_depth_rendering(self) -> None:
        self._depth_rendering = True
        self._segmentation_rendering = False

    def disable_depth_rendering(self) -> None:
        """Back to colour. The switch reaches the server on the next
        :meth:`render`, because the mode travels with the request."""
        self._depth_rendering = False

    def enable_segmentation_rendering(self) -> None:
        self._segmentation_rendering = True
        self._depth_rendering = False

    def disable_segmentation_rendering(self) -> None:
        self._segmentation_rendering = False

    def update_scene(
        self,
        data: Any,
        camera: Union[int, str, Any] = -1,
        scene_option: Optional[Any] = None,
    ) -> None:
        import mujoco  # lazy

        cam = self._resolve_camera(camera)
        options = scene_option if scene_option is not None else self._scene_option
        mujoco.mjv_updateScene(
            self._model, data, options, None, cam,
            mujoco.mjtCatBit.mjCAT_ALL.value, self._scene,
        )
        self._data = data
        self._camera_name, self._user_pose = self._wire_camera(cam)

    def _resolve_camera(self, camera: Union[int, str, Any]) -> Any:
        import mujoco  # lazy

        if isinstance(camera, mujoco.MjvCamera):
            return camera
        camera_id = camera
        if isinstance(camera_id, str):
            camera_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_CAMERA.value, camera_id
            )
            if camera_id == -1:
                raise ValueError(f'The camera "{camera}" does not exist.')
        if camera_id < -1 or camera_id >= self._model.ncam:
            raise ValueError(
                f'The camera id {camera_id} is out of'
                f' range [-1, {self._model.ncam}).'
            )
        cam = mujoco.MjvCamera()
        cam.fixedcamid = camera_id
        if camera_id == -1:
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            mujoco.mjv_defaultFreeCamera(self._model, cam)
        else:
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        return cam

    def _wire_camera(
        self, cam: Any
    ) -> Tuple[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        import mujoco  # lazy

        if int(cam.type) == int(mujoco.mjtCamera.mjCAMERA_FIXED):
            cam_id = int(cam.fixedcamid)
            name = mujoco.mj_id2name(
                self._model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id
            )
            if name:
                return name, None
            if not self._warned_unnamed_camera:
                self._warned_unnamed_camera = True
                logger.warning(
                    "model camera %d has no name; the wire addresses cameras by "
                    "name, so it is rendered through the free/user camera at the "
                    "same pose (its field of view will be the user camera's).",
                    cam_id,
                )
        return USER_CAMERA, viewer_sync.pose_from_scene(self._scene)

    def render(self, *, out: Optional[np.ndarray] = None) -> np.ndarray:
        if self._closed or self._client is None:
            raise RuntimeError("render cannot be called after close.")
        if self._data is None:
            raise RuntimeError(
                "call update_scene(data) before render(): the state to render "
                "is pushed to the server per frame, so there is nothing to "
                "send yet."
            )

        payload, metadata = self._request_frame()
        pixels = self._decode(payload, metadata)
        out_shape = ((self._height, self._width, 2) if self._segmentation_rendering
                     else (self._height, self._width) if self._depth_rendering
                     else (self._height, self._width, 3))
        out_dtype = (np.int32 if self._segmentation_rendering
                     else np.float32 if self._depth_rendering else np.uint8)
        if out is None:
            if pixels.shape == out_shape and pixels.dtype == out_dtype:
                return pixels
            out = np.empty(out_shape, dtype=out_dtype)
        elif out.shape != out_shape:
            raise ValueError(
                f'Expected `out.shape == {out_shape}`. Got `out.shape={out.shape}`'
                ' instead. When using depth rendering, the out array should be of'
                ' shape `(width, height)` and otherwise (width, height, 3).'
                f' Got `(self.height, self.width)={(self.height, self.width)}` and'
                f' `self._depth_rendering={self._depth_rendering}`.'
            )
        out[:] = pixels
        return out

    def render_batch(
        self,
        cameras: Sequence[str],
        *,
        data: Any = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Render multiple named cameras in a single batched RPC round trip."""
        if self._closed or self._client is None:
            raise RuntimeError("render_batch cannot be called after close.")
        if data is not None:
            self.update_scene(data)
        if self._data is None:
            raise RuntimeError("call update_scene(data) before render_batch().")
        if not self._revision or self._owner is None:
            raise RuntimeError("Renderer has no installed typed render source")

        h = int(height) if height is not None else self._height
        w = int(width) if width is not None else self._width
        mode = (
            _MODE_INSTANCE
            if self._segmentation_rendering
            else _MODE_DEPTH
            if self._depth_rendering
            else _MODE_COLOUR
        )
        cam_specs = [
            {
                "name": str(cam_name),
                "override": {
                    "mode": mode,
                    "resolution": {"width": w, "height": h},
                },
            }
            for cam_name in cameras
        ]
        self._frame_id += 1
        timeout_s = self._timeout_ms / 1000.0
        common: Dict[str, Any] = dict(
            cameras=cam_specs,
            frame_id=self._frame_id,
            source_time=float(self._data.time),
            timeout_s=timeout_s,
            wait_timeout_s=timeout_s,
        )
        geom_overrides = self._geom_pose_overrides()
        if geom_overrides:
            common["geom_overrides"] = geom_overrides

        has_deformables = (
            int(getattr(self._model, "nflex", 0)) > 0
            or int(getattr(self._model, "nskin", 0)) > 0
        )
        if int(getattr(self._model, "nq", 0)) > 0 or has_deformables:
            qpos_kwargs = dict(common)
            if int(getattr(self._model, "nmocap", 0)) > 0:
                qpos_kwargs["mocap"] = self._mocap_poses()
            handle = self.client.submit_qpos(
                self._owner,
                self._revision,
                np.asarray(self._data.qpos).reshape(-1),
                **qpos_kwargs,
            )
        else:
            handle = self.client.submit_cartesian(
                self._owner, self._revision, self._cartesian_poses(), **common
            )

        terminal = False
        try:
            result = self.client.wait_capture(handle, wait_timeout_s=timeout_s)
            terminal = True
            material = result.get("materialization")
            if (
                not isinstance(material, Mapping)
                or material.get("state") != "succeeded"
            ):
                raise RuntimeError(
                    f"render capture materialization failed: {material!r}"
                )
            cam_metas = material.get("cameras")
            if not isinstance(cam_metas, (list, tuple)):
                raise RuntimeError("render capture returned no camera metadata")
            saved_h, saved_w = self._height, self._width
            self._height, self._width = h, w
            read_fn = getattr(
                self.client, "view_capture_payload", self.client.read_capture_payload
            )
            try:
                payload = read_fn(result, wait_timeout_s=timeout_s)
                if (
                    len(cam_metas) > 1
                    and not self._depth_rendering
                    and not self._segmentation_rendering
                ):
                    return self._decode_batch_rgb(payload, cam_metas)
                return {
                    str(meta["name"]): self._decode(payload, dict(meta))
                    for meta in cam_metas
                }
            finally:
                self._height, self._width = saved_h, saved_w
                self._release_payload(result)
        finally:
            self._retire_capture(handle, cancel=not terminal)

    def _request_frame(self) -> Tuple[Union[bytes, memoryview], Dict[str, Any]]:
        if not self._revision or self._owner is None:
            raise RuntimeError("Renderer has no installed typed render source")
        self._frame_id += 1
        mode = (_MODE_INSTANCE if self._segmentation_rendering
                else _MODE_DEPTH if self._depth_rendering else _MODE_COLOUR)
        override: Dict[str, Any] = {
            "mode": mode,
            "resolution": {"width": self._width, "height": self._height},
        }
        if self._depth_rendering:
            near_m, far_m = self._depth_clip_range()
            override["depth_near_m"] = near_m
            override["depth_far_m"] = far_m
        camera = {"name": self._camera_name, "override": override}
        common: Dict[str, Any] = dict(cameras=[camera], frame_id=self._frame_id,
                      source_time=float(self._data.time), timeout_s=self._timeout_ms / 1000.0,
                      wait_timeout_s=self._timeout_ms / 1000.0)
        geom_overrides = self._geom_pose_overrides()
        if geom_overrides:
            common["geom_overrides"] = geom_overrides
        has_deformables = (
            int(getattr(self._model, "nflex", 0)) > 0
            or int(getattr(self._model, "nskin", 0)) > 0
        )
        if (self._user_pose is None and int(getattr(self._model, "nq", 0)) > 0) or has_deformables:
            qpos_kwargs = dict(common)
            if int(getattr(self._model, "nmocap", 0)) > 0:
                qpos_kwargs["mocap"] = self._mocap_poses()
            if self._user_pose is not None:
                qpos_kwargs["user_camera"] = self._user_camera_pose()
            handle = self.client.submit_qpos(
                self._owner, self._revision, np.asarray(self._data.qpos).reshape(-1), **qpos_kwargs)
        else:
            handle = self.client.submit_cartesian(
                self._owner, self._revision, self._cartesian_poses(), **common)
        timeout_s = self._timeout_ms / 1000.0
        terminal = False
        try:
            result = self.client.wait_capture(handle, wait_timeout_s=timeout_s)
            terminal = True
            material = result.get("materialization")
            if not isinstance(material, Mapping) or material.get("state") != "succeeded":
                raise RuntimeError(f"render capture materialization failed: {material!r}")
            cameras = material.get("cameras")
            if not isinstance(cameras, (list, tuple)) or len(cameras) != 1:
                raise RuntimeError("render capture returned no exact camera metadata")
            read_fn = getattr(self.client, "view_capture_payload", self.client.read_capture_payload)
            try:
                payload = read_fn(result, wait_timeout_s=timeout_s)
            finally:
                self._release_payload(result)
            return payload, dict(cameras[0])
        finally:
            self._retire_capture(handle, cancel=not terminal)

    def _geom_pose_overrides(self) -> list[Dict[str, Any]]:
        """Detect geoms whose body-local pose in ``data`` was modified dynamically."""
        if not hasattr(self, "_initial_geom_pos"):
            self._initial_geom_pos = np.asarray(
                self._model.geom_pos, dtype=np.float64
            ).copy()
            self._initial_geom_quat = np.asarray(
                self._model.geom_quat, dtype=np.float64
            ).copy()
            return []
        cur_pos = np.asarray(self._model.geom_pos, dtype=np.float64)
        cur_quat = np.asarray(self._model.geom_quat, dtype=np.float64)
        pos_diff = np.max(np.abs(cur_pos - self._initial_geom_pos), axis=1) > 1e-6
        quat_diff = np.max(np.abs(cur_quat - self._initial_geom_quat), axis=1) > 1e-6
        changed = np.flatnonzero(pos_diff | quat_diff)
        if changed.size == 0:
            return []
        overrides: list[Dict[str, Any]] = []
        for gid in changed:
            q = cur_quat[int(gid)]
            norm = float(np.linalg.norm(q))
            if norm > 0:
                q = q / norm
            else:
                q = np.array([1.0, 0.0, 0.0, 0.0])
            overrides.append(
                {
                    "geom_index": int(gid),
                    "position_m": [float(x) for x in cur_pos[int(gid)]],
                    "quaternion_wxyz": [float(x) for x in q],
                }
            )
        return overrides

    def _depth_clip_range(self) -> Tuple[float, float]:
        key = (self._revision, self._camera_name)
        cached = self._depth_clip_cache.get(key)
        if cached is not None:
            return cached
        described = self._await(
            self.client.describe_scene(self._owner, self._revision),
            self._timeout_ms / 1000.0,
        )
        candidates = list(described.get("model_cameras", ()))
        user = described.get("user_camera")
        if isinstance(user, Mapping):
            candidates.append(user)
        selected = next((item for item in candidates
                         if item.get("name") == self._camera_name), None)
        optics = selected.get("optics") if isinstance(selected, Mapping) else None
        if not isinstance(optics, Mapping):
            raise RuntimeError(
                f"scene describe omitted optics for depth camera {self._camera_name!r}"
            )
        clip = (float(optics["clip_near_m"]), float(optics["clip_far_m"]))
        if self._depth_clip_cache and next(iter(self._depth_clip_cache))[0] != self._revision:
            self._depth_clip_cache.clear()
        self._depth_clip_cache[key] = clip
        return clip

    def _release_payload(self, result: Mapping[str, Any]) -> None:
        """Drop the local view of a capture payload.

        The server frees the capture blob itself when ``render_capture_release``
        retires the job (the admission abort releases its producer), so a separate
        ``payload_release`` RPC per frame is redundant. Only the client-side
        sealed-view cache entry needs evicting.
        """
        forget = getattr(self.client, "forget_capture_payload", None)
        if forget is not None:
            forget(result)

    def _retire_capture(self, handle: Any, *, cancel: bool) -> None:
        """Free a capture job server-side; never masks the caller's own error."""
        timeout_s = self._timeout_ms / 1000.0
        try:
            if not cancel and hasattr(self.client, "release_capture_async"):
                # A terminal capture is only bookkeeping now; retire it off the
                # critical path so it overlaps decoding and the caller's next step.
                self.client.release_capture_async(handle)
                return
            if cancel:
                self._await(self.client.cancel_capture(handle), timeout_s)
            self._await(self.client.release_capture(handle), timeout_s)
        except (URLabRPCError, URLabTimeoutError, RuntimeError) as exc:
            logger.warning("render capture %s release failed: %s", handle.job_id, exc)

    def _mocap_poses(self) -> list[float]:
        poses: list[float] = []
        for position, quaternion in zip(
            np.asarray(getattr(self._data, "mocap_pos", ()), np.float64).reshape(-1, 3),
            np.asarray(getattr(self._data, "mocap_quat", ()), np.float64).reshape(-1, 4),
        ):
            poses.extend((*map(float, position), *map(float, quaternion)))
        return poses

    def _user_camera_pose(self) -> list[float]:
        import mujoco
        if self._user_pose is None:
            return [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        eye, forward, up = (np.asarray(value, np.float64) for value in self._user_pose)
        right = np.cross(forward, up)
        rotation = np.column_stack((
            right / np.linalg.norm(right),
            up / np.linalg.norm(up),
            -forward / np.linalg.norm(forward),
        ))
        temporary = np.zeros(4)
        mujoco.mju_mat2Quat(temporary, rotation.reshape(-1))
        return [*map(float, eye), *map(float, temporary)]

    def _cartesian_poses(self) -> list[list[float]]:
        import mujoco
        poses: list[list[float]] = []
        for position, quaternion in zip(np.asarray(self._data.xpos), np.asarray(self._data.xquat)):
            poses.append([*map(float, position), *map(float, quaternion)])
        temporary = np.zeros(4)
        for position, matrix in zip(np.asarray(self._data.cam_xpos), np.asarray(self._data.cam_xmat)):
            mujoco.mju_mat2Quat(temporary, matrix)
            poses.append([*map(float, position), *map(float, temporary)])
        poses.append(self._user_camera_pose())
        light_positions = np.asarray(getattr(self._data, "light_xpos", ()), np.float64).reshape(-1, 3)
        light_directions = np.asarray(getattr(self._data, "light_xdir", ()), np.float64).reshape(-1, 3)
        if light_positions.shape != light_directions.shape:
            raise ValueError("MuJoCo light position/direction arrays have different shapes")
        for position, direction in zip(light_positions, light_directions):
            quaternion = _direction_quaternion(direction, mujoco, np)
            poses.append([*map(float, position), *map(float, quaternion)])
        return poses

    def _decode(
        self, payload: Union[bytes, memoryview], metadata: Dict[str, Any]
    ) -> np.ndarray:
        expected_mode = (_MODE_INSTANCE if self._segmentation_rendering
                         else _MODE_DEPTH if self._depth_rendering else _MODE_COLOUR)
        if metadata.get("mode") != expected_mode:
            raise RuntimeError(
                f"render requested {expected_mode!r} but returned mode {metadata.get('mode')!r}"
            )
        optics = metadata.get("optics")
        resolution = (optics.get("resolution") if isinstance(optics, Mapping)
                      else metadata.get("resolution"))
        if not isinstance(resolution, Mapping):
            raise RuntimeError("render returned no effective resolution")
        width, height = int(resolution["width"]), int(resolution["height"])
        offset, length = int(metadata["byte_offset"]), int(metadata["byte_length"])
        bytes_per_pixel = 8 if self._segmentation_rendering else 4
        if length != width * height * bytes_per_pixel or offset < 0 or offset + length > len(payload):
            raise RuntimeError("capture metadata does not match payload bounds")
        if self._depth_rendering:
            depth = np.frombuffer(payload, dtype="<f4", count=width * height,
                                  offset=offset).reshape(height, width)
            return self._resample(np.ascontiguousarray(depth, dtype=np.float32))
        if self._segmentation_rendering:
            import mujoco
            segmentation = np.frombuffer(payload, dtype="<i4", count=width * height * 2,
                                         offset=offset).reshape(height, width, 2).copy()
            kinds = segmentation[:, :, 1]
            kinds[kinds == _NEUTRAL_GEOMETRY] = int(mujoco.mjtObj.mjOBJ_GEOM)
            kinds[kinds == _NEUTRAL_BODY] = int(mujoco.mjtObj.mjOBJ_BODY)
            return self._resample(np.ascontiguousarray(segmentation, dtype=np.int32))
        rgba = np.frombuffer(payload, np.uint8, count=length, offset=offset).reshape(height, width, 4)
        return self._resample(_rgba_to_rgb(rgba))

    def _decode_batch_rgb(
        self,
        payload: Union[bytes, memoryview],
        cam_metas: Sequence[Mapping[str, Any]],
    ) -> Dict[str, np.ndarray]:
        pool = _get_decode_pool()
        strips_per_cam = max(1, 12 // max(1, len(cam_metas)))
        outputs: Dict[str, np.ndarray] = {}
        futures: list[concurrent.futures.Future[None]] = []
        for meta in cam_metas:
            if meta.get("mode") != _MODE_COLOUR:
                raise RuntimeError(
                    f"render requested {_MODE_COLOUR!r} but returned mode"
                    f" {meta.get('mode')!r}"
                )
            optics = meta.get("optics")
            resolution = (
                optics.get("resolution")
                if isinstance(optics, Mapping)
                else meta.get("resolution")
            )
            if not isinstance(resolution, Mapping):
                raise RuntimeError("render returned no effective resolution")
            width, height = int(resolution["width"]), int(resolution["height"])
            offset, length = int(meta["byte_offset"]), int(meta["byte_length"])
            if (
                length != width * height * 4
                or offset < 0
                or offset + length > len(payload)
            ):
                raise RuntimeError("capture metadata does not match payload bounds")
            rgba = np.frombuffer(
                payload, np.uint8, count=length, offset=offset
            ).reshape(height, width, 4)
            out = np.empty((height, width, 3), dtype=np.uint8)
            outputs[str(meta["name"])] = out
            n = min(strips_per_cam, height)
            step = (height + n - 1) // n
            for i in range(n):
                y0 = i * step
                if y0 >= height:
                    break
                y1 = min((i + 1) * step, height)
                futures.append(pool.submit(_copy_rgb_strip, rgba, out, y0, y1))
        for fut in futures:
            fut.result()
        return {name: self._resample(arr) for name, arr in outputs.items()}

    def _resample(self, pixels: np.ndarray) -> np.ndarray:
        got = (int(pixels.shape[0]), int(pixels.shape[1]))
        want = (self._height, self._width)
        if got == want:
            return pixels
        if not self._warned_resample:
            self._warned_resample = True
            logger.warning(
                "render server returned %dx%d for camera %r but this Renderer "
                "was asked for %dx%d; resampling (nearest). Set the camera's "
                "resolution in the MJCF (<camera resolution=\"%d %d\">) to "
                "render natively.",
                got[1], got[0], self._camera_name, want[1], want[0],
                want[1], want[0],
            )
        rows = (np.arange(want[0]) * got[0] // want[0]).clip(0, got[0] - 1)
        cols = (np.arange(want[1]) * got[1] // want[1]).clip(0, got[1] - 1)
        return pixels[rows[:, None], cols[None, :]]

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        """Release what this renderer owns: the client and, if it spawned one,
        the server process. An injected client/server is left alone."""
        if self._closed:
            return
        self._closed = True
        lease, self._lease = self._lease, None
        if lease is not None:
            lease.stop()
            if self._client is not None and self._owner is not None:
                try:
                    self._await(self._client.release_owner(self._owner))
                except (URLabRPCError, URLabTimeoutError, RuntimeError):
                    logger.debug("render owner release failed during close", exc_info=True)
        self._owner = None
        server, self._server = self._server, None
        client, self._client = self._client, None
        if server is not None and self._owns_server:
            server.close()          # closes its own client too
        elif client is not None and self._owns_client:
            client.close()

    def __enter__(self) -> "Renderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        self.close()


# -- monkey patch -----------------------------------------------------------
_MISSING_RENDERER = object()
_ORIGINAL_RENDERER: Any = _MISSING_RENDERER


def patch_mujoco(**defaults: Any):
    """Swap ``mujoco.Renderer`` for :class:`Renderer`."""
    import mujoco  # lazy

    global _ORIGINAL_RENDERER
    if _ORIGINAL_RENDERER is _MISSING_RENDERER:
        _ORIGINAL_RENDERER = getattr(mujoco, "Renderer", None)

    if not defaults:
        setattr(mujoco, "Renderer", Renderer)
        return unpatch_mujoco

    class PatchedRenderer(Renderer):
        """``mujoco.Renderer`` rendered through Unreal (see urlab_client)."""

        def __init__(self, model, height=240, width=320, max_geom=10000,
                     font_scale=None, **kwargs):
            merged = dict(defaults)
            merged.update(kwargs)
            super().__init__(model, height, width, max_geom, font_scale, **merged)

    PatchedRenderer.__name__ = "Renderer"
    PatchedRenderer.__qualname__ = "Renderer"
    setattr(mujoco, "Renderer", PatchedRenderer)
    return unpatch_mujoco


def unpatch_mujoco() -> None:
    """Restore the stock ``mujoco.Renderer`` (no-op if never patched)."""
    global _ORIGINAL_RENDERER
    if _ORIGINAL_RENDERER is _MISSING_RENDERER:
        return
    import mujoco  # lazy

    if _ORIGINAL_RENDERER is None:
        if hasattr(mujoco, "Renderer"):
            delattr(mujoco, "Renderer")
    else:
        setattr(mujoco, "Renderer", _ORIGINAL_RENDERER)
    _ORIGINAL_RENDERER = _MISSING_RENDERER


class _UseUrlabRendererContext:
    """Context manager that temporarily patches ``mujoco.Renderer``."""

    def __init__(self, **defaults: Any) -> None:
        self._defaults = defaults

    def __enter__(self) -> Type[Renderer]:
        import mujoco  # lazy

        patch_mujoco(**self._defaults)
        return getattr(mujoco, "Renderer")

    def __exit__(self, *exc: Any) -> None:
        unpatch_mujoco()


def use_urlab_renderer(**defaults: Any) -> _UseUrlabRendererContext:
    """Context manager that swaps ``mujoco.Renderer`` for :class:`Renderer`."""
    return _UseUrlabRendererContext(**defaults)
