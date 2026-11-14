# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unit tests for the drop-in ``mujoco.Renderer`` replacement (plan step 12).

Offline throughout: a fake render client stands in for the server, so what is
asserted is signature parity with ``mujoco.Renderer``, the camera -> wire
mapping, pixel decoding, and the two gaps that must fail loudly rather than
quietly (depth, segmentation).
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from urlab_client import renderer as renderer_mod  # noqa: E402
from urlab_client.connection import Connection  # noqa: E402
from urlab_client.render_client import USER_CAMERA, CameraFrame  # noqa: E402
from urlab_client.renderer import Renderer, patch_mujoco, unpatch_mujoco  # noqa: E402

MODEL_XML = """
<mujoco>
  <worldbody>
    <camera name="cam0" pos="0 -2 1" xyaxes="1 0 0 0 0.5 0.9"/>
    <camera pos="1 0 0"/>
    <body name="b" pos="0 0 1">
      <joint type="free"/>
      <geom name="g" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

# Distinct per-channel values so a BGRA -> RGB mix-up cannot pass.
BLUE, GREEN, RED = 10, 20, 30


def _colour_frame(name: str, width: int, height: int) -> CameraFrame:
    bgra = np.zeros((height, width, 4), np.uint8)
    bgra[..., 0], bgra[..., 1], bgra[..., 2] = BLUE, GREEN, RED
    return CameraFrame(name=name, width=width, height=height, dtype="bgra8",
                       frame_id=1, sim_time=0.0, data=bgra.tobytes())


DEPTH_M = 1.25


def _depth_frame(name: str, width: int, height: int) -> CameraFrame:
    depth = np.full((height, width), DEPTH_M, dtype="<f4")
    return CameraFrame(name=name, width=width, height=height, dtype="float32",
                       frame_id=1, sim_time=0.0, data=depth.tobytes())


class _FakeClient:
    """Records render requests and returns synthetic frames."""

    def __init__(self, *, width=320, height=240, depth=False,
                 capture_modes=("real", "depth")):
        self.width, self.height, self.depth = width, height, depth
        # What this stand-in server says it serves, so a test can be a server
        # that does NOT serve depth without a second fake class.
        self.capture_modes = tuple(capture_modes)
        self.meta_calls = 0
        self.calls = []
        self.loaded = []
        self.owner_releases = 0
        self.closed = False
        self.connection = type("Connection", (), {"execute": lambda self, ticket: None})()
        self._capture = None
        self.owner_claims = 0
        self.install_kwargs = []
        self.cancelled = []
        self.released = []
        self.describe_calls = 0
        self.wait_capture_error = None

    def claim_owner(self, ttl_s=30.0, *, wait_timeout_s=30.0):
        self.owner_claims += 1
        return object()

    def renew_owner(self, owner, ttl_s=30.0):
        return {"changed": True}

    def release_owner(self, owner):
        self.owner_releases += 1
        return {"changed": True}

    def wait(self, value, *, wait_timeout_s=30.0):
        return value

    def submit_qpos(self, owner, revision, qpos, *, cameras, frame_id, **kwargs):
        self.calls.append({"cameras": [item["name"] for item in cameras],
                           "camera_specs": cameras, "qpos": list(qpos),
                           "user_pose": None, **kwargs})
        self._capture = object()
        return self._capture

    def submit_cartesian(self, owner, revision, poses, *, cameras, frame_id, **kwargs):
        self.calls.append({"cameras": [item["name"] for item in cameras],
                           "camera_specs": cameras, "poses": list(poses),
                           "user_pose": True, **kwargs})
        self._capture = object()
        return self._capture

    def wait_capture(self, handle, wait_timeout_s=30.0):
        if self.wait_capture_error is not None:
            raise self.wait_capture_error
        mode = self.calls[-1]["camera_specs"][0]["override"]["mode"]
        if mode == "depth":
            pixels = np.full((self.height, self.width), DEPTH_M, dtype="<f4")
        elif mode == "instance":
            pixels = np.full((self.height, self.width, 2), -1, dtype="<i4")
            pixels[:, :self.width // 2, 0] = 0
            pixels[:, :self.width // 2, 1] = 1  # neutral Geometry
        else:
            pixels = np.zeros((self.height, self.width, 4), np.uint8)
            pixels[..., 0], pixels[..., 1], pixels[..., 2], pixels[..., 3] = RED, GREEN, BLUE, 255
        self._bytes = pixels.tobytes()
        return Connection._freeze({"state": "succeeded", "materialization": {"state": "succeeded",
            "cameras": [{"name": self.calls[-1]["cameras"][0], "mode": mode,
                "optics": {"resolution": {"width": self.width, "height": self.height}},
                "byte_offset": 0, "byte_length": len(self._bytes)}]}})

    def describe_scene(self, owner, expected_revision):
        self.describe_calls += 1
        camera = {"name": "cam0", "optics": {
            "resolution": {"width": self.width, "height": self.height},
            "clip_near_m": 0.02, "clip_far_m": 100.0}}
        user = {"name": USER_CAMERA, "optics": dict(camera["optics"])}
        return Connection._freeze({"model_cameras": [camera], "user_camera": user})

    def read_capture_payload(self, result, wait_timeout_s=30.0): return self._bytes
    def release_capture_payload(self, result, wait_timeout_s=30.0): return {"released": True}
    def cancel_capture(self, handle):
        self.cancelled.append(handle); return {"cancelled": True}
    def release_capture(self, handle):
        self.released.append(handle); return {"released": True}
    def install_xml(self, owner, expected_revision, xml, **kwargs):
        self.install_kwargs.append(kwargs)
        self.loaded.append(("xml", xml)); return {"scene_revision": "installed-revision"}
    def install_mjb(self, owner, expected_revision, data, **kwargs):
        self.install_kwargs.append(kwargs)
        self.loaded.append(("mjb", data)); return {"scene_revision": "installed-revision"}

    def server_capture_modes(self, **kwargs):
        self.meta_calls += 1
        return self.capture_modes

    def render_mjdata(self, model, data, *, cameras, user_pose=None,
                      delay=0.0, capture_mode=None, timeout_ms=0, **kwargs):
        self.calls.append({"cameras": list(cameras), "user_pose": user_pose,
                           "delay": delay, "capture_mode": capture_mode,
                           "timeout_ms": timeout_ms})
        name = cameras[0]
        make = _depth_frame if self.depth else _colour_frame
        return {name: make(name, self.width, self.height)}

    def load_xml(self, xml, **kwargs):
        self.loaded.append(("xml", xml))

    def load_mjb(self, mjb, **kwargs):
        self.loaded.append(("mjb", mjb))

    def close(self):
        self.closed = True


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string(MODEL_XML)


@pytest.fixture
def data(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    return d


def _renderer(model, client, **kwargs):
    """A Renderer wired to a fake client, with no model upload."""
    kwargs.setdefault("height", 240)
    kwargs.setdefault("width", 320)
    renderer = Renderer(model, client=client, load_model=False, **kwargs)
    renderer._revision = "test-revision"
    return renderer


# -- signature parity ------------------------------------------------------
def test_signature_matches_mujoco_renderer():
    ours = list(inspect.signature(Renderer.__init__).parameters.values())
    theirs = list(inspect.signature(mujoco.Renderer.__init__).parameters.values())
    assert [p.name for p in ours[:6]] == [p.name for p in theirs[:6]]
    ours_by_name = {p.name: p for p in ours}
    for name, default in (("height", 240), ("width", 320), ("max_geom", 10000)):
        assert ours_by_name[name].default == default
    # every extra parameter of ours is keyword-only and optional
    for param in ours[6:]:
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is not inspect.Parameter.empty


def test_public_methods_match_mujoco_renderer():
    expected = {"update_scene", "render", "close",
                "enable_depth_rendering", "disable_depth_rendering",
                "enable_segmentation_rendering", "disable_segmentation_rendering"}
    assert expected <= set(dir(Renderer))
    for prop in ("model", "scene", "height", "width"):
        assert isinstance(getattr(Renderer, prop), property)


# -- colour rendering ------------------------------------------------------
def test_render_returns_hxwx3_uint8_rgb(model, data):
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera="cam0")
        rgb = r.render()
    assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[0, 0]) == (RED, GREEN, BLUE)


def test_out_array_is_filled_and_returned(model, data):
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera=0)
        out = np.zeros((240, 320, 3), np.uint8)
        assert r.render(out=out) is out
    assert tuple(out[5, 5]) == (RED, GREEN, BLUE)


def test_out_array_shape_is_checked(model, data):
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data)
        with pytest.raises(ValueError, match=r"Expected `out.shape"):
            r.render(out=np.zeros((10, 10, 3), np.uint8))


def test_render_before_update_scene_raises(model):
    client = _FakeClient()
    with _renderer(model, client) as r:
        with pytest.raises(RuntimeError, match="update_scene"):
            r.render()


def test_render_after_close_raises(model, data):
    client = _FakeClient()
    r = _renderer(model, client)
    r.update_scene(data)
    r.close()
    with pytest.raises(RuntimeError, match="after close"):
        r.render()


def test_typed_owner_and_source_lifecycle_is_explicit(model):
    client = _FakeClient()
    renderer = Renderer(model, client=client, model_xml="<mujoco/>")
    assert renderer.model_route == "xml"
    assert renderer._revision == "installed-revision"
    assert client.loaded == [("xml", "<mujoco/>")]
    renderer.close()
    assert client.owner_releases == 1
    assert not client.closed


# -- camera mapping --------------------------------------------------------
def test_named_camera_is_requested_by_name(model, data):
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera="cam0")
        r.render()
    call = client.calls[-1]
    assert call["cameras"] == ["cam0"]
    assert call["user_pose"] is None      # the server has this camera itself
    assert call["camera_specs"] == [{"name": "cam0", "override": {
        "mode": "real", "resolution": {"width": 320, "height": 240}}}]


def test_free_camera_drives_the_user_camera(model, data):
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera=-1)
        expected_eye = np.array(r._user_pose[0], copy=True)
        r.render()
    call = client.calls[-1]
    assert call["cameras"] == [USER_CAMERA]
    assert call["user_pose"] is True
    assert np.allclose(call["poses"][-1][:3], expected_eye)


def test_free_camera_cartesian_frame_appends_resolved_light_after_user_camera():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <camera name="cam0" pos="0 -2 1"/>
          <light name="key" pos="1 2 3" dir="1 0 0"/>
          <geom size="0.1"/>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    client = _FakeClient()
    with _renderer(model, client) as renderer:
        renderer.update_scene(data, camera=-1)
        user_eye = np.array(renderer._user_pose[0], copy=True)
        renderer.render()
    poses = client.calls[-1]["poses"]
    assert len(poses) == model.nbody + model.ncam + 1 + model.nlight
    assert np.allclose(poses[-2][:3], user_eye)
    assert np.allclose(poses[-1][:3], data.light_xpos[0])
    # The resolved quaternion's local +X follows MuJoCo's world light direction.
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(poses[-1][3:]))
    assert np.allclose(matrix.reshape(3, 3)[:, 0], data.light_xdir[0])


def test_mjvcamera_orbit_becomes_an_eye_pose(model, data):
    """lookat / azimuth / elevation / distance -> the (eye, fwd, up) the wire wants."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 1.0]
    cam.distance = 3.0
    cam.azimuth = 90.0
    cam.elevation = -30.0

    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera=cam)
        expected_eye = np.array(r._user_pose[0], copy=True)
        fwd = np.array(r._user_pose[1], copy=True)
        r.render()
    pos = np.asarray(client.calls[-1]["poses"][-1][:3])
    lookat = np.array([0.0, 0.0, 1.0])
    assert np.isclose(np.linalg.norm(pos - lookat), 3.0, atol=1e-6)
    assert np.allclose(fwd, (lookat - pos) / 3.0, atol=1e-6)
    # azimuth 90 deg looks along +y, elevation -30 looks downwards
    assert pos[1] < lookat[1] and pos[2] > lookat[2]


def test_fixed_mjvcamera_maps_to_the_model_camera_name(model, data):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = 0
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera=cam)
        r.render()
    assert client.calls[-1]["cameras"] == ["cam0"]


def test_unnamed_camera_falls_back_to_the_user_camera(model, data):
    # The wire addresses cameras by name, so camera 1 (unnamed) cannot be asked
    # for directly; it is rendered through the user camera at the same pose.
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera=1)
        r.render()
    call = client.calls[-1]
    assert call["cameras"] == [USER_CAMERA]
    assert call["user_pose"] is not None


def test_camera_validation_matches_mujoco(model, data):
    client = _FakeClient()
    with _renderer(model, client) as r:
        with pytest.raises(ValueError, match='The camera "nope" does not exist.'):
            r.update_scene(data, camera="nope")
        with pytest.raises(ValueError, match="out of range"):
            r.update_scene(data, camera=99)
        with pytest.raises(ValueError, match="out of range"):
            r.update_scene(data, camera=-2)


def test_scene_is_updated_locally(model, data):
    """`.scene` stays faithful: MuJoCo tooling that reads it keeps working."""
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera="cam0")
        assert r.scene.ngeom > 0
        assert r.model is model


# -- depth -----------------------------------------------------------------
def test_depth_uses_typed_metres_and_described_clip_range(model, data):
    client = _FakeClient()
    with _renderer(model, client) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera="cam0")
        depth = renderer.render()
        assert depth.dtype == np.float32
        assert depth.shape == (renderer.height, renderer.width)
        assert np.all(depth == np.float32(DEPTH_M))
        assert client.calls[-1]["camera_specs"][0]["override"] == {
            "mode": "depth",
            "resolution": {"width": renderer.width, "height": renderer.height},
            "depth_near_m": 0.02,
            "depth_far_m": 100.0,
        }
        renderer.update_scene(data, camera="cam0")
        renderer.render()
        assert client.describe_calls == 1
        renderer.disable_depth_rendering()


# -- segmentation ----------------------------------------------------------
def test_segmentation_translates_neutral_geometry_kind(model, data):
    client = _FakeClient()
    with _renderer(model, client) as r:
        r.update_scene(data, camera="cam0")
        r.enable_segmentation_rendering()
        segmentation = r.render()
        assert segmentation.shape == (240, 320, 2)
        assert segmentation.dtype == np.int32
        assert tuple(segmentation[0, 0]) == (0, int(mujoco.mjtObj.mjOBJ_GEOM))
        assert tuple(segmentation[0, -1]) == (-1, -1)
        assert client.calls[-1]["camera_specs"][0]["override"]["mode"] == "instance"
        r.disable_segmentation_rendering()


# -- resolution ------------------------------------------------------------
def test_server_resolution_mismatch_is_resampled(model, data, caplog):
    client = _FakeClient(width=640, height=480)     # the model camera's own size
    with _renderer(model, client, height=240, width=320) as r:
        r.update_scene(data, camera="cam0")
        with caplog.at_level("WARNING"):
            rgb = r.render()
    assert rgb.shape == (240, 320, 3)
    assert "resampling" in caplog.text
    assert tuple(rgb[100, 100]) == (RED, GREEN, BLUE)


# -- ownership / lifecycle -------------------------------------------------
def test_close_leaves_an_injected_client_alone(model):
    client = _FakeClient()
    r = _renderer(model, client)
    r.close()
    r.close()                       # idempotent
    assert not client.closed        # we did not open it, we do not close it


def test_no_endpoint_spawns_a_managed_server(model, monkeypatch):
    """Step 12 leans on step 11: no endpoint means launch one."""
    client = _FakeClient()
    launched = {}

    class _FakeServer:
        """Attaches its owner at launch, like RenderServer.launch does."""

        def __init__(self):
            self.closed = False
            self.client = client
            self.owner = client.claim_owner()
            self.installs = []

        def attach_owner(self):
            return self.owner

        def _install(self, method, value, **kwargs):
            self.installs.append((method, kwargs))
            return getattr(client, method)(self.owner, "", value, **kwargs)

        def close(self):
            self.closed = True

    def fake_launch(**kwargs):
        launched.update(kwargs)
        return _FakeServer()

    monkeypatch.setattr(renderer_mod.RenderServer, "launch",
                        staticmethod(fake_launch))
    r = Renderer(model, model_xml=MODEL_XML, launch={"grpc_port": 50077})
    assert launched == {"grpc_port": 50077}
    assert r.client is client
    assert client.owner_claims == 1          # reuses the server's owner
    server = r.server
    assert server.installs and server.installs[0][1]["include_user_camera"] is True
    r.close()
    assert server.closed            # a server we spawned is a server we kill
    assert client.owner_releases == 0        # the server releases its own owner


def test_install_requests_the_user_camera(model):
    client = _FakeClient()
    r = Renderer(model, client=client, model_xml=MODEL_XML)
    try:
        assert client.install_kwargs[0]["include_user_camera"] is True
    finally:
        r.close()
    assert client.owner_releases == 1


def test_capture_timeout_cancels_and_releases_the_job(model, data):
    from urlab_client.errors import URLabTimeoutError
    client = _FakeClient()
    r = Renderer(model, client=client, model_xml=MODEL_XML)
    try:
        r.update_scene(data, camera="cam0")
        client.wait_capture_error = URLabTimeoutError("render capture remained pending", waited_s=1.0)
        with pytest.raises(URLabTimeoutError):
            r.render()
        assert client.cancelled == [client._capture]
        assert client.released == [client._capture]
    finally:
        r.close()


# -- monkey patch ----------------------------------------------------------
def test_patch_mujoco_swaps_and_restores(model):
    original = mujoco.Renderer
    client = _FakeClient()
    undo = patch_mujoco(client=client, load_model=False)
    try:
        assert mujoco.Renderer is not original
        r = mujoco.Renderer(model, height=64, width=48)
        assert isinstance(r, Renderer)
        assert r.height == 64 and r.width == 48
        assert r.client is client
    finally:
        undo()
    assert mujoco.Renderer is original
    unpatch_mujoco()                # idempotent
    assert mujoco.Renderer is original


def test_qpos_path_forwards_mocap_poses():
    mocap_model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <camera name="cam0" pos="0 -2 1"/>
          <body name="target" mocap="true" pos="0 0 1">
            <geom size="0.05"/>
          </body>
          <body name="arm"><joint type="hinge"/><geom size="0.05"/></body>
        </worldbody></mujoco>""")
    # A joint gives the model qpos; joint-free models route through Cartesian
    # body poses, which already carry the mocap bodies' world poses.
    mocap_data = mujoco.MjData(mocap_model)
    mocap_data.mocap_pos[0] = [1.5, -0.5, 2.0]
    mujoco.mj_forward(mocap_model, mocap_data)
    client = _FakeClient()
    with _renderer(mocap_model, client) as r:
        r.update_scene(mocap_data, camera="cam0")
        r.render()
    call = client.calls[-1]
    assert call["mocap"] == pytest.approx([1.5, -0.5, 2.0, 1.0, 0.0, 0.0, 0.0])


def test_deformable_free_camera_routes_through_qpos_with_user_camera():
    flex_model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01"/>
        </worldbody></mujoco>""")
    flex_data = mujoco.MjData(flex_model)
    mujoco.mj_forward(flex_model, flex_data)
    client = _FakeClient()
    with _renderer(flex_model, client) as r:
        r.update_scene(flex_data, camera=-1)
        expected_eye = np.array(r._user_pose[0], copy=True)
        r.render()
    call = client.calls[-1]
    assert call["cameras"] == [USER_CAMERA]
    assert "qpos" in call
    assert np.allclose(call["user_camera"][:3], expected_eye)
