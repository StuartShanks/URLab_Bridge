"""Show actual pixels from typed render captures in an OpenCV window."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from urlab_client import Connection, DataClient, RenderClient
from urlab_client.connection import PendingResult


def terminal(connection, value):
    while isinstance(value, PendingResult):
        time.sleep(.01); value = connection.execute(value.ticket)
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml", required=True); ap.add_argument("--camera", required=True)
    ap.add_argument("--endpoint", default="grpc://127.0.0.1:50051")
    args = ap.parse_args(); model = mujoco.MjModel.from_xml_path(args.xml); data = mujoco.MjData(model)
    connection = Connection(args.endpoint, data="network", timeout_ms=30_000); connection.connect()
    client = RenderClient(connection, DataClient(connection)); owner = None
    try:
        owner = terminal(connection, client.attach_owner()).owner
        revision = str(terminal(connection, client.install_xml(owner, "", Path(args.xml).read_bytes()))["scene_revision"])
        frame_id = 0
        while True:
            frame_id += 1; mujoco.mj_step(model, data)
            handle = client.submit_qpos(owner, revision, data.qpos, cameras=[{"name": args.camera}], frame_id=frame_id)
            if isinstance(handle, PendingResult): handle = client.collect_capture_handle(handle, owner)
            result = client.wait_capture(handle); raw = client.read_capture_payload(result)
            meta = result["materialization"]["cameras"][0]; h = meta["optics"]["resolution"]["height"]; w = meta["optics"]["resolution"]["width"]
            rgba = np.frombuffer(raw, np.uint8).reshape(h, w, 4)
            client.release_capture_payload(result); terminal(connection, client.release_capture(handle))
            cv2.imshow("URLab typed render", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
            if cv2.waitKey(1) & 0xff in (27, ord("q")): break
    finally:
        cv2.destroyAllWindows()
        if owner is not None:
            try: terminal(connection, client.release_owner(owner))
            except Exception: pass
        connection.close()

if __name__ == "__main__": main()
