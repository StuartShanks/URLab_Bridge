#!/usr/bin/env python3
"""Persistent OpenCV viewer for frames published through camera_monitor_feed."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from urlab_client.camera_monitor_feed import default_mailbox

WINDOW = "URLab Camera Monitor"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mailbox", type=Path, default=default_mailbox())
    parser.add_argument("--poll-ms", type=int, default=100)
    args = parser.parse_args()
    args.mailbox.mkdir(mode=0o700, parents=True, exist_ok=True)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    last_sequence = None
    image = np.zeros((360, 640, 3), np.uint8)
    metadata = {"source": "waiting for frame", "camera": "-", "mode": "-",
                "transport": "-", "frame": "-", "published_unix_s": time.time()}
    while True:
        try:
            candidate = json.loads((args.mailbox / "latest.json").read_text())
            if candidate.get("sequence") != last_sequence:
                raw = (args.mailbox / candidate["image"]).read_bytes()
                width, height = int(candidate["width"]), int(candidate["height"])
                channels = 4 if candidate["pixel_format"] == "rgba8" else 3
                if len(raw) != width * height * channels:
                    raise ValueError("mailbox frame length mismatch")
                values = np.frombuffer(raw, np.uint8).reshape(height, width, channels)
                image = cv2.cvtColor(values, cv2.COLOR_RGBA2BGR if channels == 4 else cv2.COLOR_RGB2BGR)
                metadata, last_sequence = candidate, candidate["sequence"]
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
            pass
        age = max(0.0, time.time() - float(metadata.get("published_unix_s", time.time())))
        label = (f"source={metadata.get('source')}  camera={metadata.get('camera')}  "
                 f"mode={metadata.get('mode')}  transport={metadata.get('transport')}  "
                 f"frame={metadata.get('frame')}  age={age:.1f}s")
        header = np.zeros((42, image.shape[1], 3), np.uint8)
        cv2.putText(header, label, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, np.vstack((header, image)))
        if cv2.waitKey(max(20, args.poll_ms)) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
