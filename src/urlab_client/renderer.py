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

import logging
import os
import time
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from . import viewer_sync
from .connection import PendingResult
from .model_transfer import compiled_model_bytes, recover_xml
from .render_client import USER_CAMERA, RenderClient, _direction_quaternion
from .render_server import RenderServer

__all__ = ["Renderer", "patch_mujoco", "unpatch_mujoco"]

logger = logging.getLogger(__name__)

# Typed per-job camera override token used by the supported RGB path.
_MODE_COLOUR = "real"
_MODE_DEPTH = "depth"
_MODE_INSTANCE = "instance"
_NEUTRAL_GEOMETRY = 1
_NEUTRAL_BODY = 2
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
        server: Optional[RenderServer] = None,
        launch: Optional[Dict[str, Any]] = None,
        model_xml: Optional[Any] = None,
        asset_root: Optional[str] = None,
        allow_version_skew: bool = False,
        delay: float = 0.0,
        timeout_ms: int = 10_000,
        load_model: bool = True,
    ) -> None:
        import mujoco  # lazy: urlab_client itself must import without mujoco

        del font_scale  # accepted for signature compatibility; no mjr text here

        # Assigned first so a failure below still leaves __del__ -> close() safe
        # (the same defensive ordering mujoco.Renderer uses).
        self._client: Optional[RenderClient] = None
        self._server: Optional[RenderServer] = None
        self._owns_client = False
        self._owns_server = False
        self._closed = False

        self._model = model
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

        # What update_scene() resolves and render() consumes.
        self._data: Any = None
        self._camera_name: str = USER_CAMERA
        self._user_pose: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

        self._connect(client=client, endpoint=endpoint, server=server,
                      launch=launch)
        self._owner = self._await(self.client.attach_owner()).owner
        self._route = ""
        if load_model:
            self._route, installed = self._install_model(
                model_xml, asset_root, allow_version_skew)
            self._revision = str(installed["scene_revision"])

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
        if endpoint is not None:
            self._server = RenderServer.attach(endpoint)
            self._owns_server = True   # we made the wrapper; it kills nothing
            self._client = self._server.client
            return
        self._server = RenderServer.launch(**(launch or {}))
        self._owns_server = True
        self._client = self._server.client

    def _await(self, value: Any, timeout_s: float = 30.0) -> Any:
        deadline = time.monotonic() + timeout_s
        while isinstance(value, PendingResult):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{value.ticket.op} remained pending")
            value = self.client.connection.execute(value.ticket)
        return value

    def _install_model(
        self, model_xml: Any, asset_root: Optional[str], allow_version_skew: bool
    ) -> Tuple[str, Any]:
        assert self._owner is not None
        if model_xml is not None:
            assets: Dict[str, bytes] = {}
            if isinstance(model_xml, (str, os.PathLike)) and os.path.isfile(model_xml):
                path = os.fspath(model_xml)
                with open(path, "rb") as stream:
                    xml = stream.read()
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
            return "xml", self.client.install_xml(
                self._owner, "", xml, assets=assets,
                wait_timeout_s=self._timeout_ms / 1000.0,
            )
        recovered = recover_xml(self._model)
        if recovered is not None:
            return "xml_recovered", self.client.install_xml(
                self._owner, "", recovered,
                wait_timeout_s=self._timeout_ms / 1000.0,
            )
        return "mjb", self.client.install_mjb(
            self._owner, "", compiled_model_bytes(
                self._model, allow_version_skew=allow_version_skew),
            wait_timeout_s=self._timeout_ms / 1000.0,
        )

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
        """The underlying render client (URLab extension)."""
        assert self._client is not None  # set by __init__ or already closed
        return self._client

    @property
    def server(self) -> Optional[RenderServer]:
        """The managed server, when this renderer spawned or was given one."""
        return self._server

    @property
    def model_route(self) -> str:
        """How the model reached the server: ``xml`` / ``xml_recovered`` /
        ``mjb`` (URLab extension; see :mod:`urlab_client.model_transfer`)."""
        return self._route

    def enable_depth_rendering(self) -> None:
        """Return camera-forward axial depth as ``HxW`` float32 metres."""
        self._depth_rendering = True
        self._segmentation_rendering = False

    def disable_depth_rendering(self) -> None:
        """Back to colour. The switch reaches the server on the next
        :meth:`render`, because the mode travels with the request."""
        self._depth_rendering = False

    def enable_segmentation_rendering(self) -> None:
        """Return MuJoCo ``(objid, objtype)`` pairs for visible geoms."""
        self._segmentation_rendering = True
        self._depth_rendering = False

    def disable_segmentation_rendering(self) -> None:
        """Return to colour rendering."""
        self._segmentation_rendering = False

    def update_scene(
        self,
        data: Any,
        camera: Union[int, str, Any] = -1,
        scene_option: Optional[Any] = None,
    ) -> None:
        """Record the state and camera the next :meth:`render` will send.

        Camera resolution and validation are MuJoCo's, byte for byte (same
        ``ValueError`` text for an unknown name or an out-of-range id), and the
        local ``MjvScene`` is updated so :attr:`scene` stays truthful.

        The camera then maps onto the wire two ways:

        * a **named model camera** (an id, a name, or an ``MjvCamera`` of type
          ``mjCAMERA_FIXED``) is requested by name; the server has the same
          camera and we push its world pose with the rest of the state;
        * anything **free or tracking** -- including an orbit ``MjvCamera``
          with ``lookat``/``azimuth``/``elevation``/``distance`` -- becomes the
          server's user camera, driven by the concrete ``(eye, forward, up)``
          that ``mjv_updateScene`` just computed for those orbit parameters.

        An *unnamed* model camera also falls back to the user camera (the wire
        addresses cameras by name), which matches its pose but not its field of
        view; that case warns once.
        """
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
        """MuJoCo's own camera resolution, error messages included."""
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
        """``(camera_name, user_pose)`` for the render request."""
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
        # Free / tracking / unnamed-fixed: the scene's stereo GL cameras already
        # hold the resolved eye for whatever orbit parameters were set.
        return USER_CAMERA, viewer_sync.pose_from_scene(self._scene)

    def render(self, *, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Render the scene last passed to :meth:`update_scene`.

        Returns ``HxWx3`` uint8 RGB, or ``HxW`` float32 metric depth when depth
        rendering is enabled. ``out``, if given, must already have that shape;
        it is filled and returned, exactly as :class:`mujoco.Renderer` does.

        One network round trip per call. Raises
        :class:`~urlab_client.RenderError` if the server reports a failure and
        :class:`NotImplementedError` for the modes it cannot serve.
        """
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

    def _request_frame(self) -> Tuple[bytes, Dict[str, Any]]:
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
            described = self._await(self.client.describe_scene(
                self._owner, self._revision), self._timeout_ms / 1000.0)
            candidates = list(described.get("model_cameras", []))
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
            override["depth_near_m"] = float(optics["clip_near_m"])
            override["depth_far_m"] = float(optics["clip_far_m"])
        camera = {"name": self._camera_name, "override": override}
        common = dict(cameras=[camera], frame_id=self._frame_id,
                      source_time=float(self._data.time), timeout_s=self._timeout_ms / 1000.0,
                      wait_timeout_s=self._timeout_ms / 1000.0)
        if self._user_pose is None:
            handle = self.client.submit_qpos(
                self._owner, self._revision, np.asarray(self._data.qpos).reshape(-1), **common)
        else:
            handle = self.client.submit_cartesian(
                self._owner, self._revision, self._cartesian_poses(), **common)
        result = self.client.wait_capture(
            handle, wait_timeout_s=self._timeout_ms / 1000.0)
        has_payload = False
        try:
            material = result.get("materialization")
            if not isinstance(material, Mapping) or material.get("state") != "succeeded":
                raise RuntimeError(f"render capture materialization failed: {material!r}")
            cameras = material.get("cameras")
            if not isinstance(cameras, list) or len(cameras) != 1:
                raise RuntimeError("render capture returned no exact camera metadata")
            has_payload = True
            payload = self.client.read_capture_payload(
                result, wait_timeout_s=self._timeout_ms / 1000.0)
            return payload, dict(cameras[0])
        finally:
            if has_payload:
                self.client.release_capture_payload(
                    result, wait_timeout_s=self._timeout_ms / 1000.0)
            self._await(self.client.release_capture(handle), self._timeout_ms / 1000.0)

    def _cartesian_poses(self) -> list[list[float]]:
        import mujoco
        poses: list[list[float]] = []
        for position, quaternion in zip(np.asarray(self._data.xpos), np.asarray(self._data.xquat)):
            poses.append([*map(float, position), *map(float, quaternion)])
        temporary = np.zeros(4)
        for position, matrix in zip(np.asarray(self._data.cam_xpos), np.asarray(self._data.cam_xmat)):
            mujoco.mju_mat2Quat(temporary, matrix)
            poses.append([*map(float, position), *map(float, temporary)])
        assert self._user_pose is not None
        eye, forward, up = (np.asarray(value, np.float64) for value in self._user_pose)
        right = np.cross(forward, up)
        rotation = np.column_stack((right / np.linalg.norm(right), up / np.linalg.norm(up), -forward / np.linalg.norm(forward)))
        mujoco.mju_mat2Quat(temporary, rotation.reshape(-1))
        poses.append([*map(float, eye), *map(float, temporary)])
        light_positions = np.asarray(getattr(self._data, "light_xpos", ()), np.float64).reshape(-1, 3)
        light_directions = np.asarray(getattr(self._data, "light_xdir", ()), np.float64).reshape(-1, 3)
        if light_positions.shape != light_directions.shape:
            raise ValueError("MuJoCo light position/direction arrays have different shapes")
        for position, direction in zip(light_positions, light_directions):
            quaternion = _direction_quaternion(direction, mujoco, np)
            poses.append([*map(float, position), *map(float, quaternion)])
        return poses

    def _decode(self, payload: bytes, metadata: Dict[str, Any]) -> np.ndarray:
        expected_mode = (_MODE_INSTANCE if self._segmentation_rendering
                         else _MODE_DEPTH if self._depth_rendering else _MODE_COLOUR)
        if metadata.get("mode") != expected_mode:
            raise RuntimeError(
                f"render requested {expected_mode!r} but returned mode {metadata.get('mode')!r}"
            )
        optics = metadata.get("optics")
        resolution = (optics.get("resolution") if isinstance(optics, Mapping)
                      else metadata.get("resolution"))
        if not isinstance(resolution, dict):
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
        return self._resample(np.ascontiguousarray(rgba[:, :, :3]))

    def _resample(self, pixels: np.ndarray) -> np.ndarray:
        """Nearest-neighbour resize to ``(height, width)``, warning once.

        The request carries an exact resolution override, so reaching this path
        indicates a server/result mismatch. Nearest neighbour preserves a usable
        RGB result while the warning makes that mismatch visible.
        """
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
        if self._client is not None and self._owner is not None:
            try:
                self._await(self._client.release_owner(self._owner))
            except Exception:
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
        # __init__ may have raised before the attributes existed.
        if getattr(self, "_closed", True):
            return
        self.close()


# -- monkey patch -----------------------------------------------------------
_ORIGINAL_RENDERER: Any = None


def patch_mujoco(**defaults: Any):
    """Swap ``mujoco.Renderer`` for :class:`Renderer`.

    A thin layer over the explicit class -- no import hook, no metaclass. Any
    keyword accepted by :class:`Renderer` can be bound as a default here::

        import mujoco, urlab_client
        urlab_client.patch_mujoco(endpoint="127.0.0.1:50051")
        # ... unmodified script from here on ...

    Returns a callable that restores the original, and is idempotent (a second
    call re-binds the defaults without losing the original). It rebinds the
    attribute on the ``mujoco`` module, so code that already did
    ``from mujoco import Renderer`` keeps the class it imported -- import the
    module, or use :class:`Renderer` explicitly.
    """
    import mujoco  # lazy

    global _ORIGINAL_RENDERER
    if _ORIGINAL_RENDERER is None:
        _ORIGINAL_RENDERER = mujoco.Renderer

    class PatchedRenderer(Renderer):
        """``mujoco.Renderer`` rendered through Unreal (see urlab_client)."""

        def __init__(self, model, height=240, width=320, max_geom=10000,
                     font_scale=None, **kwargs):
            merged = dict(defaults)
            merged.update(kwargs)
            super().__init__(model, height, width, max_geom, font_scale, **merged)

    PatchedRenderer.__name__ = "Renderer"
    PatchedRenderer.__qualname__ = "Renderer"
    mujoco.Renderer = PatchedRenderer
    return unpatch_mujoco


def unpatch_mujoco() -> None:
    """Restore the stock ``mujoco.Renderer`` (no-op if never patched)."""
    global _ORIGINAL_RENDERER
    if _ORIGINAL_RENDERER is None:
        return
    import mujoco  # lazy

    mujoco.Renderer = _ORIGINAL_RENDERER
    _ORIGINAL_RENDERER = None
