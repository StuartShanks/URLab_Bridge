"""Atomic local mailbox feed for the optional URLab camera monitor."""
from __future__ import annotations

import json
import os
import stat
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_RETAINED_FRAMES = 3


def default_mailbox() -> Path:
    return Path(os.environ.get(
        "URLAB_CAMERA_MONITOR_DIR",
        f"/tmp/urlab-camera-monitor-{os.getuid()}",
    ))


def publish_camera_preview(
    pixels: bytes,
    width: int,
    height: int,
    *,
    source: str,
    camera: str,
    mode: str,
    transport: str,
    frame: str | int,
    pixel_format: str = "rgba8",
    mailbox: Path | None = None,
) -> bool:
    """Publish one immutable preview; return False when monitoring is disabled."""
    if os.environ.get("URLAB_CAMERA_MONITOR", "").lower() not in {"1", "true", "yes"}:
        return False
    if pixel_format not in {"rgb8", "rgba8"}:
        raise ValueError("camera monitor accepts only rgb8 or rgba8")
    channels = 4 if pixel_format == "rgba8" else 3
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("camera monitor dimensions must be positive integers")
    raw = bytes(pixels)
    if len(raw) != width * height * channels:
        raise ValueError("camera monitor pixel length does not match dimensions/format")
    root = mailbox or default_mailbox()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_private_directory(root)
    sequence = time.monotonic_ns()
    image_name = f"frame-{sequence:020d}-{os.getpid()}.bin"
    _replace_bytes(root, image_name, raw)
    metadata: Mapping[str, Any] = {
        "sequence": sequence,
        "published_unix_s": time.time(),
        "image": image_name,
        "width": width,
        "height": height,
        "pixel_format": pixel_format,
        "source": str(source),
        "camera": str(camera),
        "mode": str(mode),
        "transport": str(transport),
        "frame": str(frame),
    }
    _replace_bytes(root, "latest.json", json.dumps(metadata, separators=(",", ":")).encode())
    for old in sorted(root.glob("frame-*.bin"), reverse=True)[_RETAINED_FRAMES:]:
        try: old.unlink()
        except FileNotFoundError: pass
    return True


def _check_private_directory(root: Path) -> None:
    info = os.lstat(root)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise PermissionError(f"camera monitor mailbox {root} must be a private directory owned by this user")


def _replace_bytes(root: Path, name: str, value: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{name}.", dir=root)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
        os.replace(temporary, root / name)
    finally:
        try: os.unlink(temporary)
        except FileNotFoundError: pass
