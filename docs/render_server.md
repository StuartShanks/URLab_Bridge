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
    client.release_capture_payload(terminal)
client.release_capture(handle)
```

Camera metadata defines byte offsets, lengths, encoding, dimensions, stride, optics, frame identity, and scene revision. Treat it as authoritative. RGB is RGBA8, depth is little-endian float32 metres, and segmentation is little-endian pairs of int32 identifiers. History queries retain the same source-time and identity rules.

Release the capture, owner, and connection explicitly. A packaged render target supports render operations and rejects editor operations. The same typed surface runs over ZMQ/network, ZMQ/shared memory, and gRPC/network where the launched target advertises them.

For continuous camera output from simulation or viewer workflows, configure the stream through the owning typed client, then open a separate passive `OutputReader` on a shared `Connection`. The reader accepts only the exact delivery advertised by `camera_stream_describe`; a source generation or revision change requires an explicit close and reopen.
