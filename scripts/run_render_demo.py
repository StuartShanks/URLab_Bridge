#!/usr/bin/env python3
"""Publish caller-owned Cartesian poses for an explicitly bound URLab viewer.

Start this producer, then use `ViewerClient.install_*` and `bind_stream` with the
printed command URI and exact source identity. The producer never claims viewer
ownership or configures a remote process.
"""
from __future__ import annotations

import argparse
import struct
import time

import mujoco

from urlab_client import PoseStreamPublisher


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("xml"); ap.add_argument("--source-revision", required=True)
    ap.add_argument("--hz", type=float, default=60.0)
    args = ap.parse_args(); model = mujoco.MjModel.from_xml_path(args.xml); data = mujoco.MjData(model)
    publisher = PoseStreamPublisher(max_payload_bytes=max(4096, model.nbody * 7 * 8 + 256))
    try:
        identity = publisher.commit_source(args.source_revision)
        print("producer command URI:", publisher.service.command_uri)
        print("bind this exact source identity with ViewerClient.bind_stream:", identity)
        period = 1.0 / args.hz; frame_id = 0
        while True:
            started = time.monotonic(); mujoco.mj_step(model, data); frame_id += 1
            values = []
            for pos, quat in zip(data.xpos, data.xquat): values.extend((*pos, *quat))
            publisher.publish(struct.pack(f"<{len(values)}d", *values), frame_id=frame_id,
                              source_time=float(data.time))
            time.sleep(max(0.0, period - (time.monotonic() - started)))
    except KeyboardInterrupt: pass
    finally: publisher.close()

if __name__ == "__main__": main()
