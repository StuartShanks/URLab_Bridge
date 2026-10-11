import json
from pathlib import Path

import pytest

from urlab_client.camera_monitor_feed import publish_camera_preview


def test_monitor_feed_is_opt_in_and_writes_exact_rgba(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("URLAB_CAMERA_MONITOR", raising=False)
    assert not publish_camera_preview(b"\x01\x02\x03\x04", 1, 1,
        source="s", camera="c", mode="real", transport="local", frame=1,
        mailbox=tmp_path)
    monkeypatch.setenv("URLAB_CAMERA_MONITOR", "1")
    assert publish_camera_preview(b"\x01\x02\x03\x04", 1, 1,
        source="s", camera="c", mode="real", transport="local", frame=1,
        mailbox=tmp_path)
    metadata = json.loads((tmp_path / "latest.json").read_text())
    assert metadata["pixel_format"] == "rgba8"
    assert (tmp_path / metadata["image"]).read_bytes() == b"\x01\x02\x03\x04"


def test_monitor_feed_rejects_mismatched_frame(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("URLAB_CAMERA_MONITOR", "1")
    with pytest.raises(ValueError, match="length"):
        publish_camera_preview(b"\0" * 3, 1, 1, source="s", camera="c",
            mode="real", transport="local", frame=1, mailbox=tmp_path)
