# urlab_bridge

Typed Python clients for Unreal Robotics Lab. Python 3.11 or 3.12 is required.

**New here? Start with [docs/getting_started.md](docs/getting_started.md)**: install with uv,
connect to a render server, and render MuJoCo scenes in Unreal with a drop-in
`mujoco.Renderer` replacement or the typed API. `examples/quickstart.py` is the runnable version.

```bash
uv sync
uv sync --extra grpc       # gRPC command transport
uv sync --extra zstd       # compressed frame transfer over the network
uv sync --extra dev        # tests and schema checks
```

A caller first creates and explicitly connects one passive `Connection`. It then composes only the service it needs:

- `SimulationClient` controls, steps, observes, resets, and checkpoints an existing simulation after an explicit control claim.
- `RenderClient` installs a render source and requests RGB, depth, or segmentation captures after an explicit owner attach.
- `ViewerClient` installs or binds a viewer source and forwards authorized interactions.
- `EditorClient` contains editor-only authoring operations.
- `PoseStreamPublisher` publishes caller-owned Cartesian state; `OutputReader` passively reads an explicitly described pose or camera stream.
- `RenderPool` fans typed render requests across several independent workers.

No client claims control merely by connecting. Data uses the delivery selected by the session; stream readers use the exact advertised endpoint, topic, or shared-memory object.

The plugin's [intended architecture](https://github.com/URLab-Sim/UnrealRoboticsLab/blob/main/docs/architecture/intended_design.md), [transport design](https://github.com/URLab-Sim/UnrealRoboticsLab/blob/main/docs/architecture/transport_design.md), and [completion status](https://github.com/URLab-Sim/UnrealRoboticsLab/blob/main/docs/architecture/completion_status.md) describe the shared contract and current verification. This API intentionally removes the old universal client, implicit PIE/simulation startup and control claims, runtime articulation wrappers, SHM command endpoints, and recording/replay calls. Editor work uses `EditorClient`; simulation, rendering, viewing, publishing and reading each attach explicitly to the corresponding service. Existing callers must migrate to these clients; no compatibility aliases are provided.

```python
from urlab_client import Connection, DataClient, RenderClient

connection = Connection("tcp://127.0.0.1:5559", data="network")
connection.connect()
render = RenderClient(connection, DataClient(connection))
# Explicitly attach an owner, install a source, then submit and collect captures.
```

Console commands:

```bash
uv run urlab-ping --address tcp://127.0.0.1 --step-port 5559
uv run urlab-farm up --count 2 --project /path/to/URLabTest.uproject
uv run urlab-farm ps
uv run urlab-farm down
```

See [docs/render_server.md](docs/render_server.md) and [docs/render_pool.md](docs/render_pool.md). Current runnable render examples are in `examples/`. The persistent actual-pixel display is `scripts/camera_monitor.py`; `scripts/preview_robot_workbench.py` drives its accepted typed render fixture.

To run MuJoCo's deformable bunny with Python owning physics and one visible Unreal viewer, run `uv run python examples/owner_viewer_bunny.py` from this directory. Press Ctrl-C to stop, or add `--duration 10` for a finite run. The example uses the vendored MuJoCo bunny and current packaged viewer, removes the press box, and lights the bunny and primitive/mesh lineup with one fixed directional light and one orbiting spotlight. For the accepted textured-arm scene, use `uv run python examples/owner_viewer_bunny.py --robot --pause-physics`; `--robot` adds the locally installed Menagerie Trossen WXAI arm with its authored UV texture, and `--pause-physics` holds the bunny still while the light moves. The arm requires `mujoco_menagerie/trossen_wxai` in the workspace. `--xml` and `--launcher` override the source paths.

For the approved heightfield and checker-textured deformable scene, run `uv run python examples/owner_viewer_bunny.py --geometry-demo --robot --pause-physics`. The `--geometry-demo` flag selects the official UV bunny and an asymmetric MuJoCo heightfield; the default scene remains available without the flag.

## Repository layout

- `src/urlab_client/` — typed clients, publishers, and readers.
- `src/urlab_farm/` — process and registry management.
- `wire/` — the vendored protocol schema and lock.
- `tests/integration/` — live typed service acceptance tests.

Apache 2.0 — see [LICENSE](LICENSE).
