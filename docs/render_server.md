# Typed render service

A render process is passive until a client connects, attaches an owner, and installs a source. Connection, authority, scene revision, capture job, and payload lifetime remain explicit.

```python
from urlab_client import Connection, DataClient, RenderClient
from urlab_client.connection import PendingResult

connection = Connection("tcp://127.0.0.1:5559", data="network", timeout_ms=30_000)
connection.connect()
client = RenderClient(connection, DataClient(connection))
claim = client.attach_owner()
while isinstance(claim, PendingResult):
    claim = client.collect_attach(claim)
owner = claim.owner
installed = client.install_xml(owner, "", open("scene.xml").read())
revision = installed["scene_revision"]
scene = client.describe_scene(owner, revision)
```

An install may itself return `PendingResult`; retain and execute its immutable ticket until terminal. Do not create a replacement request while work is pending.

Submit state with an explicit frame identity and camera selections:

```python
handle = client.submit_qpos(
    owner, revision, qpos,
    cameras=[{"name": "cam0", "override": {"mode": "real"}}],
    frame_id=1, clock_epoch=0, source_time=0.0,
)
terminal = client.wait_capture(handle)
if terminal["state"] == "succeeded":
    payload = client.read_capture_payload(terminal)
client.release_capture(handle)   # also frees the capture payload on the server
```

`release_capture_async(handle)` retires a finished capture on a background
worker, so the release overlaps your next frame instead of adding a round trip.

`read_capture_payload` returns `bytes` or a read-only `memoryview`; slice it, wrap it with `numpy.frombuffer`, or call `bytes(...)` for an owned, hashable copy.

Camera metadata defines byte offsets, lengths, encoding, dimensions, stride, optics, frame identity, and scene revision. Treat it as authoritative. RGB is RGBA8, depth is little-endian float32 metres, and segmentation is little-endian pairs of int32 identifiers. History queries retain the same source-time and identity rules: `query_capture_history` selects the retained capture with the largest `source_time` at or before `target_time` in the same `clock_epoch` (ties go to the most recent insertion), and the polled result's `frame` reports the selected identity.

Release the capture, owner, and connection explicitly. A packaged render target supports render operations and rejects editor operations. The same typed surface runs over ZMQ/network, ZMQ/shared memory, and gRPC/network where the launched target advertises them.

For continuous camera output from simulation or viewer workflows, configure the stream through the owning typed client, then open a separate passive `OutputReader` on a shared `Connection`. The reader accepts only the exact delivery advertised by `camera_stream_describe`. `read_latest(timeout_ms=...)` returns the newest frame the reader has not returned yet, waiting up to the timeout on either delivery. A freshly opened reader receives the producer's current frame immediately over SHM and within one second over ZMQ, because producers repeat their latest frame while idle. Frames from an older generation are skipped; a newer generation, a different producer, or a retired SHM object raises `StreamReopenRequired`, which requires an explicit close and reopen.

## Launching a server from Python

Current URLab builds default to one extra settling render per exact colour
capture. For more temporal convergence at higher latency, use the existing launch
argument support:

```python
from urlab_client import RenderServer

with RenderServer.launch(
    command="zmq", data="shm",
    extra_args=["-ExecCmds=urlab.Cam.SettlePasses 4"],
) as server:
    # Use the server with Renderer or the typed render client.
    ...
```

Use four extra renders when fine edges, reflections or lighting after camera
changes need more settling. Compare outputs for quality-sensitive datasets; four
does not guarantee convergence in every scene. Use `1` for the faster default or
`0` for no extra renders. Merge this command into any existing comma-separated
`-ExecCmds` list. The default is compiled into the Unreal plugin: older packaged
binaries retain their previous default until rebuilt, or can explicitly select
`1` through the same argument. This changes capture work even when images are
consumed directly by Python without saving files.

`RenderServer.launch()` starts a packaged server (or, with `target="editor"`, the editor's standalone game) and returns once it is ready:

```python
from urlab_client import RenderServer

with RenderServer.launch() as server:          # gRPC command, network data
    server.load_xml("scene.xml")
    client = server.client
```

- **Binary and map.** The binary is `binary=`, else `$URLAB_RENDER_SERVER` / `$URLAB_SERVER`, else `<project>/Saved/StagedBuilds/<platform>/`. The map is `map_name=`, else `$URLAB_MAP`, else `/Game/FastPath/FastPathRender`. The host project must cook that map.
- **Ports.** `step_port=` and `grpc_port=` are probed and, with `auto_port=True` (default), advanced past ports already in use.
- **Readiness.** Each launch passes a fresh `-URLabNet=id=`. The server counts as ready only when the process on its port reports that id in the connect metadata. If another instance answers, launch raises at once instead of driving the wrong process. A server that cannot boot or bind exits, and launch raises with the tail of its log (`log_dir=` / `$URLAB_LOG_DIR`).
- **Exposure.** `bind=` defaults to `host` (loopback). Pass `bind="0.0.0.0"` to serve other machines. The server has no authentication.
- **Lifetime.** `close()`, the `with` block and interpreter exit terminate the process tree. With `exit_with_parent=True` (default), the server also exits when this Python process dies for any reason, including SIGKILL.
- **Environment.** `env=` is merged over this process's environment. Inherited per-instance network variables (`URLAB_STEP_PORT`, `URLAB_STATE_PORT`, `URLAB_BIND_ADDRESS`, ...) are dropped so they cannot pin every server to one port.

`RenderServer.launch_pool(n, ...)` starts `n` servers at once and waits for them concurrently. If any server fails to start, or the optional `model=` fails to install, every server is terminated before the error is raised.
