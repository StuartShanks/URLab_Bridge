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


def test_monitor_feed_retains_recent_frames_and_orders_sequences(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("URLAB_CAMERA_MONITOR", "1")
    mailbox = tmp_path / "mailbox"
    sequences, images = [], []
    for frame in range(5):
        publish_camera_preview(bytes([frame] * 4), 1, 1, source="s", camera="c",
            mode="real", transport="local", frame=frame, mailbox=mailbox)
        metadata = json.loads((mailbox / "latest.json").read_text())
        sequences.append(metadata["sequence"]); images.append(metadata["image"])
    assert sequences == sorted(sequences) and len(set(sequences)) == 5
    retained = sorted(path.name for path in mailbox.glob("frame-*.bin"))
    assert retained == sorted(images[-3:])
    assert (mailbox / images[-1]).read_bytes() == bytes([4] * 4)


def test_monitor_feed_rejects_shared_mailbox(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("URLAB_CAMERA_MONITOR", "1")
    mailbox = tmp_path / "shared"
    mailbox.mkdir(); mailbox.chmod(0o777)
    with pytest.raises(PermissionError, match="private"):
        publish_camera_preview(b"\0" * 4, 1, 1, source="s", camera="c",
            mode="real", transport="local", frame=1, mailbox=mailbox)
