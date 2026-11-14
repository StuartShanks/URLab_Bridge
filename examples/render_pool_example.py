"""Fan typed qpos captures across already-running render workers."""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco

from urlab_client import RenderPool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", required=True); ap.add_argument("--endpoints", required=True)
    ap.add_argument("--data", choices=("network", "shm"), default="network")
    ap.add_argument("--cameras", nargs="+", required=True); ap.add_argument("--frames", type=int, default=10)
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(args.xml); data = mujoco.MjData(model)
    pool = RenderPool.from_endpoints(args.endpoints, data=args.data, recv_timeout_ms=30_000)
    try:
        pool.connect(); pool.attach_owners(); pool.install_xml(Path(args.xml).read_bytes())
        print(pool.describe_scenes())
        selections = [{"name": name} for name in args.cameras]
        for frame_id in range(1, args.frames + 1):
            mujoco.mj_step(model, data)
            result = pool.collect(pool.submit_qpos(data.qpos, cameras=selections, frame_id=frame_id))
            print(frame_id, {name: len(frame.data) for name, frame in result.items()})
    finally: pool.close()

if __name__ == "__main__": main()
