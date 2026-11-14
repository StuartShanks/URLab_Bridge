# Getting started: Unreal rendering for MuJoCo from Python

`urlab_bridge` lets a Python MuJoCo program render its scenes in Unreal Engine.
Physics stays in your process; every frame, the client sends the state to an
Unreal **render server**, and it sends pixels (colour, depth or segmentation)
back.

This page takes you from a fresh checkout to rendered frames. It covers the
three ways to drive the server, from a drop-in `mujoco.Renderer` replacement to
the explicit typed API.

## 1. Install

Requirements: Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/), and a
packaged URLab render server (step 2).

```bash
git clone https://github.com/URLab-Sim/URLab_Bridge.git
cd URLab_Bridge
uv sync --extra grpc --extra zstd
```

| Extra  | Adds                                                                |
| ------ | ------------------------------------------------------------------- |
| `grpc` | the gRPC command transport (`grpc://` endpoints)                    |
| `zstd` | compressed frame transfer over the network (about 2.6x fewer bytes) |
| `dev`  | pytest, ruff and the wire-schema checks                             |

`mujoco` is pinned to 3.11.0, the newest PyPI release; the plugin bundles a
3.11.1 development build. The skew is harmless on the normal path, because
models reach the server as MJCF and the server compiles them with its own
MuJoCo. Only the compiled-model (MJB) fallback needs identical versions: it
raises `ModelVersionMismatch` unless you pass `allow_version_skew=True`.

Check the install without a server:

```bash
uv run python -c "import urlab_client; print(urlab_client.__all__[:5])"
uv run pytest -q --ignore=tests/integration --ignore=tests/packaged
```

## 2. Get a render server

A render server is a packaged Unreal application built from the
[UnrealRoboticsLab](https://github.com/URLab-Sim/UnrealRoboticsLab) plugin.
See its `Scripts/package_render_server_linux.sh`. Either start it yourself:

```bash
/path/to/URLabTest/Binaries/Linux/URLabTest URLabTest \
  -RenderOffScreen -NoSound -URLabWorkflow=render -URLabBridge=on \
  -URLabNet=bind=127.0.0.1,step=5559,grpc=50051
```

and attach to it from Python, or let Python launch and own it:

```python
from urlab_client import RenderServer

server = RenderServer.attach("grpc://127.0.0.1:50051")  # never kills the process
server = RenderServer.launch(binary="/path/to/URLabTest")  # owns it; killed on close
```

`RenderServer.launch` also finds the binary through `$URLAB_RENDER_SERVER`.
It probes free ports, waits until the process it started answers, and stops the
server when your process exits. The server has no authentication. Keep the
default loopback bind unless you deliberately serve other machines.

Two endpoint schemes are available:
- `grpc://` is the gRPC command transport.
- `tcp://` is ZMQ.

Frame data travels over the network or, when client and server share a host,
through shared memory. The default `data="auto"` picks shared memory when it is
available.

## 3. Render: the drop-in `Renderer`

`urlab_client.Renderer` has the same signature and methods as
`mujoco.Renderer`, so existing render loops work unchanged:

```python
import mujoco
from urlab_client import Renderer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

with Renderer(model, height=480, width=640, endpoint="grpc://127.0.0.1:50051") as renderer:
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="front")
    rgb = renderer.render()                  # (480, 640, 3) uint8

    renderer.enable_depth_rendering()
    depth = renderer.render()                # (480, 640) float32 metres
    renderer.disable_depth_rendering()

    renderer.enable_segmentation_rendering()
    seg = renderer.render()                  # (480, 640, 2) int32: object id, object type
    renderer.disable_segmentation_rendering()
```

**Where it renders.**
- With no `endpoint=` or `server=`, the renderer attaches to `$URLAB_ENDPOINT`.
- Failing that, it looks for a server on the well-known local ports.
- Otherwise it launches one.
- Pass `server=` to share one `RenderServer` between several renderers.

**How the model gets there.** The server needs the model itself, not just your
`MjModel`. Pass `model_xml=` (a path, XML text or bytes) with `asset_root=`
when it is a file. The server then compiles it with its own MuJoCo.

Without `model_xml=`, the renderer rebuilds an equivalent MJCF and mesh/texture
bundle from the compiled `MjModel`. It only falls back to the version-locked
compiled-model (MJB) route when that fails. `renderer.model_route` reports
which route was used: `xml`, `xml_recovered` or `mjb`.

To patch every `mujoco.Renderer` in a program:

```python
from urlab_client import use_urlab_renderer

with use_urlab_renderer(endpoint="grpc://127.0.0.1:50051"):
    run_existing_code_that_uses_mujoco_Renderer()
```

**Several cameras at once.** `render_batch` renders several named cameras of the
same state in one round trip:

```python
frames = renderer.render_batch(["front", "side", "wrist"], data=data)
```

## 4. Render: the typed API

Use `RenderServer` and `RenderClient` directly when you need explicit control:
- frame identities and timestamps;
- per-request camera overrides (resolution, mode, depth range);
- geometry pose overrides;
- overlapping requests for throughput.

```python
from urlab_client import RenderServer

with RenderServer.attach("grpc://127.0.0.1:50051") as server:
    server.load_xml("scene.xml")             # installs the scene, claims the owner
    client, owner = server.client, server.attach_owner()
    revision = server.scene_revision

    handle = client.submit_qpos(
        owner, revision, data.qpos,
        cameras=[
            {"name": "front"},
            {"name": "wrist", "override": {"mode": "depth",
                                           "resolution": {"width": 320, "height": 240}}},
        ],
        frame_id=1, source_time=data.time,
    )
    try:
        result = client.wait_capture(handle)
        payload = client.read_capture_payload(result)
        for camera in result["materialization"]["cameras"]:
            start, length = camera["byte_offset"], camera["byte_length"]
            pixels = payload[start:start + length]   # RGBA8 / float32 / int32 pairs
    finally:
        client.release_capture(handle)
```

**What to rely on.**
- **Camera metadata is authoritative:** byte offset, length, encoding, size,
  stride and optics.
- **Pixel formats:** RGB arrives as RGBA8, depth as little-endian float32
  metres, and segmentation as int32 pairs.
- **Payload type:** `read_capture_payload` returns `bytes` or a read-only
  `memoryview` (decoded frames are not copied again). Slices, `len` and
  `numpy.frombuffer(payload, dtype=...)` work on both; call `bytes(...)` when
  you need an owned or hashable copy.
- **Releasing a capture** also frees its payload on the server.
- **Other submit routes:**
  - `submit_cartesian` sends world body poses instead of joint positions, for
    state from another simulator.
  - `mocap=` and `user_camera=` extend `submit_qpos`.

To fan cameras across several servers, see [render_pool.md](render_pool.md). For
launch options, history queries and streams, see
[render_server.md](render_server.md).

## 5. Lighting and materials

The server renders the MJCF it was given, so scene authoring happens in MJCF.

- **Physical lights.** Lights with an explicit `intensity` are physical:
  - candela for spot and point lights;
  - lux for directional lights.

  They render at the same brightness in Unreal and in MuJoCo's Filament
  renderer. A softbox-like key light is, for example, a `spot` with
  `bulbradius` set.
- **Image-based light.** A `<light type="image" texture="sky" intensity="...">`
  that uses the skybox texture lights the scene from the environment and drives
  Unreal's sky light. Use a real HDRI-derived skybox for natural reflections.
- **PBR materials.** Materials map to Unreal PBR: `rgba`, `roughness`,
  `metallic`, and texture layers (`rgb`, `normal`, `orm`, ...).
- **Transparency.** Transparent `rgba` alpha renders as translucent and casts a
  partial shadow.
- **No headlight.** Turn MuJoCo's headlight off
  (`<headlight active="0" .../>`) when you light the scene yourself.

## 6. Performance

- **Keep the server and the `Renderer` alive.** Booting Unreal takes tens of
  seconds; a frame takes milliseconds to tens of milliseconds.
- **Share memory when you can.** Prefer shared memory (`data="auto"`/`"shm"`)
  when client and server are on one host.
- **Compress over the network.** Install the `zstd` extra when frames cross a
  network.
- **Batch and overlap.** Use `render_batch` for several cameras of one state.
  With the typed API, submit frame *n+1* before collecting frame *n*.
- **Resolution matters most.** Ask for the resolution you need: the cost scales
  with pixels.

## 7. Troubleshooting

| Symptom | Fix |
| ------- | --- |
| `RenderServerError: ... did not advertise render` | The process is not a render server: launch it with `-URLabWorkflow=render`. |
| `owner_unavailable` right after a crash | The previous client's owner lease is still live; it expires after its TTL (30 s by default). |
| `ModelVersionMismatch` | The MJB route needs matching MuJoCo versions. Pass `model_xml=` so the server compiles the MJCF itself. |
| Black or empty frames | The scene has no light: add lights, or an image light with a skybox. |
| Nearly black frames with lights present | Light `intensity` is physical (lux / candela); small values such as `5` are far too dim. Daylight is about 100000 lux. |
| Port already in use | `RenderServer.launch(auto_port=True)` (the default) moves to the next free port. |

The runnable version of this page is
[`examples/quickstart.py`](../examples/quickstart.py):

```bash
uv run python examples/quickstart.py --endpoint grpc://127.0.0.1:50051
```
