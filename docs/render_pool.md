# Typed `RenderPool`

`RenderPool` connects to several already-running render workers. It never launches workers or claims authority during construction.

```python
from urlab_client import RenderPool

pool = RenderPool.from_endpoints(
    "tcp://127.0.0.1:5559,tcp://127.0.0.1:5659", data="network")
pool.connect()
pool.attach_owners()
revisions = pool.install_xml(open("scene.xml").read())
scenes = pool.describe_scenes()

capture = pool.submit_qpos(
    qpos,
    cameras=[{"name": "cam0"}, {"name": "cam1"}],
    frame_id=1,
)
frames = pool.collect(capture)
pool.close()
```

Each worker has its own `Connection`, `DataClient`, owner token, scene revision, and capture handle. Source installation is broadcast; camera selections are distributed across workers. `collect` validates terminal materialization, reads exact payload slices, and releases payloads and captures.

If one worker fails, `RenderPoolError.failures` identifies its endpoint. Close the failed pool and build a fresh pool from the surviving/replacement process; authority and jobs are never transferred implicitly. Neutral buffer descriptors are session-scoped and must be prepared separately for each exact endpoint.
