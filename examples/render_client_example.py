"""Submit typed qpos captures to one running URLab render service."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco

from urlab_client import Connection, DataClient, RenderClient
from urlab_client.connection import PendingResult


def terminal(connection, value, timeout=30.0):
    deadline = time.monotonic() + timeout
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline: raise TimeoutError(f"{value.ticket.op} remained pending")
        value = connection.execute(value.ticket)
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", required=True); ap.add_argument("--endpoint", default="tcp://127.0.0.1:5559")
    ap.add_argument("--data", choices=("network", "shm"), default="network")
    ap.add_argument("--camera", required=True); ap.add_argument("--frames", type=int, default=10)
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(args.xml); data = mujoco.MjData(model)
    connection = Connection(args.endpoint, data=args.data, timeout_ms=30_000); connection.connect()
    client = RenderClient(connection, DataClient(connection)); owner = handle = None
    try:
        claim = terminal(connection, client.attach_owner()); owner = claim.owner
        installed = terminal(connection, client.install_xml(owner, "", Path(args.xml).read_bytes()))
        revision = str(installed["scene_revision"])
        print(terminal(connection, client.describe_scene(owner, revision)))
        for frame_id in range(1, args.frames + 1):
            mujoco.mj_step(model, data)
            handle = client.submit_qpos(owner, revision, data.qpos, cameras=[{"name": args.camera}], frame_id=frame_id)
            if isinstance(handle, PendingResult): handle = client.collect_capture_handle(handle, owner)
            result = client.wait_capture(handle)
            pixels = client.read_capture_payload(result)
            print(frame_id, len(pixels), result["materialization"]["cameras"])
            client.release_capture_payload(result); terminal(connection, client.release_capture(handle)); handle = None
    finally:
        if handle is not None:
            try: terminal(connection, client.release_capture(handle))
            except Exception: pass
        if owner is not None:
            try: terminal(connection, client.release_owner(owner))
            except Exception: pass
        connection.close()

if __name__ == "__main__": main()
