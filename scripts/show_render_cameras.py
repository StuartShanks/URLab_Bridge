#!/usr/bin/env python3
"""Display one explicitly described URLab camera stream with OpenCV."""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from urlab_client import Connection, DataClient, OutputReader


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5559")
    ap.add_argument("--data", choices=("network", "shm"), default="network")
    ap.add_argument("--camera", required=True)
    args = ap.parse_args(); connection = Connection(args.endpoint, data=args.data)
    connection.connect(); reader = OutputReader(connection, DataClient(connection))
    try:
        print("stream:", reader.open_camera(args.camera))
        while True:
            frame = reader.read_latest(timeout_ms=100)
            if frame is not None:
                if frame.encoding != "rgba8": raise RuntimeError("display requires rgba8")
                rgba = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.stride_bytes)[:, :frame.width * 4].reshape(frame.height, frame.width, 4)
                cv2.imshow(args.camera, cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
            if cv2.waitKey(1) & 0xff in (27, ord("q")): break
    finally:
        cv2.destroyAllWindows(); reader.close(); connection.close()

if __name__ == "__main__": main()
