from __future__ import annotations

import hashlib
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path
import pytest

from urlab_client import _exact_shm
from urlab_client._exact_shm import ExactShmAccessError, ExactShmRegionAccess


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux exact SHM only")

BOOT = "boot-a"
REGION = "region-a"
GENERATION = 17
CHALLENGE = "chl-" + "1" * 32 + ".bin"
STAGING = "stg-" + "2" * 32 + ".bin"
SEALED = "obj-" + "3" * 32 + ".bin"
CHALLENGE_BYTES = bytes(range(32))
SEALED_BYTES = b"immutable-payload"


def _write_exact(path: Path, data: bytes, mode: int) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        written = 0
        while written < len(data):
            written += os.write(fd, data[written:])
        os.fsync(fd)
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _producer(region_path: str, marker: bytes) -> None:
    region = Path(region_path)
    os.mkdir(region, 0o700)
    _write_exact(region / ".urlab-owner", marker, 0o600)
    _write_exact(region / CHALLENGE, CHALLENGE_BYTES, 0o400)
    _write_exact(region / STAGING, b"\0" * len(SEALED_BYTES), 0o600)
    _write_exact(region / SEALED, SEALED_BYTES, 0o400)


def _region(tmp_path: Path, *, marker: bytes | None = None) -> Path:
    path = tmp_path / "urlab-region"
    expected = f"{BOOT}\n{REGION}\n{GENERATION}\n".encode()
    process = multiprocessing.get_context("spawn").Process(
        target=_producer, args=(str(path), expected if marker is None else marker)
    )
    process.start()
    process.join(5)
    assert process.exitcode == 0
    return path


def _open(path: Path) -> ExactShmRegionAccess:
    return ExactShmRegionAccess.open(
        str(path), BOOT, REGION, GENERATION, max_blob_bytes=1024
    )


def _future() -> float:
    return time.monotonic() + 10.0


def test_real_process_files_support_challenge_staging_and_owned_sealed_copy(
    tmp_path: Path,
) -> None:
    path = _region(tmp_path)
    access = _open(path)
    assert access.read_challenge(CHALLENGE, len(CHALLENGE_BYTES), _future()) == CHALLENGE_BYTES

    access.write_staging(STAGING, len(SEALED_BYTES), 2, b"client", _future())
    assert (path / STAGING).read_bytes()[2:8] == b"client"
    digest = hashlib.sha256(SEALED_BYTES).hexdigest()
    assert access.read_sealed(SEALED, len(SEALED_BYTES), digest, 2, 7, _future()) == b"mutable"

    access.close()
    access.close()
    assert access.closed
    for name in (".urlab-owner", CHALLENGE, STAGING, SEALED):
        assert (path / name).exists(), "the reader must never unlink creator files"
    with pytest.raises(ExactShmAccessError, match="closed"):
        access.read_challenge(CHALLENGE, len(CHALLENGE_BYTES), _future())


@pytest.mark.parametrize(
    "marker",
    [
        f"wrong\n{REGION}\n{GENERATION}\n".encode(),
        f"{BOOT}\n{REGION}\n{GENERATION}\nextra".encode(),
        f"{BOOT}\n{REGION}\n{GENERATION}".encode(),
    ],
)
def test_marker_requires_exact_three_newline_terminated_identity_lines(
    tmp_path: Path, marker: bytes
) -> None:
    path = _region(tmp_path, marker=marker)
    with pytest.raises(ExactShmAccessError):
        _open(path)


def test_relative_names_and_nofollow_reject_escape_and_symlinks(tmp_path: Path) -> None:
    path = _region(tmp_path)
    access = _open(path)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(CHALLENGE_BYTES)
    os.chmod(outside, 0o400)
    link_name = "chl-" + "4" * 32 + ".bin"
    os.symlink(outside, path / link_name)

    with pytest.raises(ValueError, match="relative name"):
        access.read_challenge("../outside.bin", len(CHALLENGE_BYTES), _future())
    with pytest.raises(ExactShmAccessError, match="opened"):
        access.read_challenge(link_name, len(CHALLENGE_BYTES), _future())
    assert outside.read_bytes() == CHALLENGE_BYTES


def test_bounds_hash_mode_generation_and_expiry_are_rejected(tmp_path: Path) -> None:
    path = _region(tmp_path)
    access = _open(path)
    digest = hashlib.sha256(SEALED_BYTES).hexdigest()

    with pytest.raises(ValueError, match="bounds"):
        access.write_staging(STAGING, len(SEALED_BYTES), len(SEALED_BYTES), b"x", _future())
    with pytest.raises(ValueError, match="bounds"):
        access.read_sealed(SEALED, len(SEALED_BYTES), digest, 3, len(SEALED_BYTES), _future())
    with pytest.raises(ExactShmAccessError, match="SHA-256"):
        access.read_sealed(SEALED, len(SEALED_BYTES), "0" * 64, 0, 1, _future())
    with pytest.raises(ExactShmAccessError, match="expired"):
        access.read_challenge(CHALLENGE, len(CHALLENGE_BYTES), time.monotonic() - 1.0)

    os.chmod(path / SEALED, 0o600)
    with pytest.raises(ExactShmAccessError, match="mode"):
        access.read_sealed(SEALED, len(SEALED_BYTES), digest, 0, 1, _future())
    with pytest.raises(ValueError, match="positive signed"):
        ExactShmRegionAccess.open(
            str(path), BOOT, REGION, 1 << 63, max_blob_bytes=1024
        )


def test_close_during_accepted_read_keeps_borrowed_fd_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _region(tmp_path)
    access = _open(path)
    digest = hashlib.sha256(SEALED_BYTES).hexdigest()
    entered = threading.Event()
    release = threading.Event()
    original = _exact_shm._read_exact_at

    def blocked(fd: int, offset: int, byte_length: int) -> bytes:
        if byte_length == len(SEALED_BYTES):
            entered.set()
            assert release.wait(2)
        return original(fd, offset, byte_length)

    monkeypatch.setattr(_exact_shm, "_read_exact_at", blocked)
    results: list[bytes] = []
    errors: list[BaseException] = []

    def read() -> None:
        try:
            results.append(
                access.read_sealed(
                    SEALED, len(SEALED_BYTES), digest, 0, len(SEALED_BYTES), _future()
                )
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=read)
    thread.start()
    assert entered.wait(2)
    access.close()
    with pytest.raises(ExactShmAccessError, match="closed"):
        access.read_sealed(SEALED, len(SEALED_BYTES), digest, 0, 1, _future())
    release.set()
    thread.join(2)
    assert not thread.is_alive()
    assert not errors
    assert results == [SEALED_BYTES]
    assert (path / SEALED).exists()
