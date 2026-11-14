# urlab_bridge

Typed Python clients for Unreal Robotics Lab. Python 3.11 or 3.12 is required.

**New here? Start with [docs/getting_started.md](docs/getting_started.md)**: install with `uv`,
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
- `RenderServer` and `Renderer` provide a managed render-server lifecycle and a drop-in `mujoco.Renderer` replacement.

No client claims control merely by connecting. Data uses the delivery selected by the session; stream readers use the exact advertised endpoint, topic, or shared-memory object. See the plugin's [intended architecture](https://github.com/URLab-Sim/UnrealRoboticsLab/blob/main/docs/architecture/intended_design.md), [transport design](https://github.com/URLab-Sim/UnrealRoboticsLab/blob/main/docs/architecture/transport_design.md), and [completion status](https://github.com/URLab-Sim/UnrealRoboticsLab/blob/main/docs/architecture/completion_status.md) for the shared contract.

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

See [docs/render_server.md](docs/render_server.md) and [docs/render_pool.md](docs/render_pool.md). Runnable examples live in `examples/` (including `examples/quickstart.py`, `examples/render_client_example.py`, and `examples/owner_viewer_bunny.py` for a visible viewer driven by Python-owned MuJoCo physics).

## Repository layout

- `src/urlab_client/` — typed clients, publishers, readers, `RenderServer`, and `Renderer`.
- `src/urlab_farm/` — process and registry management.
- `wire/` — the vendored protocol schema and lock.
- `tests/integration/` — live typed service acceptance tests.

Apache 2.0 — see [LICENSE](LICENSE).
