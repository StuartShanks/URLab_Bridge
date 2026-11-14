"""Linux file-backed exact-payload access, independent of command transport."""

from __future__ import annotations

import hashlib
import math
import mmap
import os
import re
import stat
import sys
import threading
import time
from collections.abc import Mapping
from typing import Final


_TOKEN_NAME: Final = re.compile(r"(?:chl|stg|obj|liv)-[0-9a-f]{32}\.bin\Z")
_REGION_NAME: Final = re.compile(r"urlab-[0-9a-f]{32}\Z")
_SHA256: Final = re.compile(r"[0-9a-f]{64}\Z")
_MAX_ID_BYTES: Final = 256
_MAX_MARKER_BYTES: Final = 2 * _MAX_ID_BYTES + 32
_MAX_CHALLENGE_BYTES: Final = 4096
_MAX_SIGNED_64: Final = (1 << 63) - 1
_MAP_POPULATE: Final = getattr(mmap, "MAP_POPULATE", 0)
_OWNER_MARKER: Final = ".urlab-owner"
_OWNER_LOCK: Final = ".urlab-lock"
_ORPHAN_GRACE_S: Final = 60.0


class ExactShmAccessError(RuntimeError):
    """A region, identity, lifetime, or exact-file validation failed."""


class ExactShmSealedView:
    """Verified read-only mapping of one sealed object.

    The mapping stays valid after the creator unlinks the file and is unmapped
    when the last view derived from it is released.
    """

    __slots__ = ("object_name", "byte_length", "sha256", "_view")

    def __init__(self, name: str, length: int, digest: str, view: memoryview) -> None:
        self.object_name, self.byte_length, self.sha256 = name, length, digest
        self._view = view

    @property
    def view(self) -> memoryview:
        """Zero-copy read-only bytes of the whole object."""

        return self._view

    def read(self, offset: int, byte_length: int) -> bytes:
        start = _nonnegative_int64(offset, "offset")
        length = _positive_int64(byte_length, "byte_length")
        if start > self.byte_length or length > self.byte_length - start:
            raise ValueError("sealed read exceeds the declared object bounds")
        return self._view[start : start + length].tobytes()


class ExactShmLiveObject:
    """Retained descriptor/fd for one region-minted mutable live object."""

    __slots__ = ("region_id", "region_generation", "object_name", "byte_length", "_fd", "_creator", "_dir_fd")

    def __init__(self, region_id: str, generation: int, name: str, length: int,
                 fd: int, *, creator: bool, directory_fd: int) -> None:
        self.region_id, self.region_generation = region_id, generation
        self.object_name, self.byte_length = name, length
        self._fd, self._creator, self._dir_fd = fd, creator, os.dup(directory_fd)

    def duplicate_fd(self) -> int:
        if self._fd < 0: raise ExactShmAccessError("live SHM object is closed")
        return os.dup(self._fd)

    def descriptor(self) -> dict[str, object]:
        return {"region_id": self.region_id, "region_generation": self.region_generation,
                "object_name": self.object_name, "byte_length": self.byte_length}

    def close(self) -> None:
        fd, self._fd = self._fd, -1
        directory_fd, self._dir_fd = self._dir_fd, -1
        if fd >= 0: os.close(fd)
        if self._creator and directory_fd >= 0:
            try: os.unlink(self.object_name, dir_fd=directory_fd)
            except FileNotFoundError: pass
        if directory_fd >= 0: os.close(directory_fd)

    def __del__(self) -> None:
        try: self.close()
        except BaseException: pass


class ExactShmRegionOwner:
    """Creator-owned private region for challenges and mutable live objects.

    The creator holds a shared lock on the region's ``.urlab-lock`` file for its
    lifetime, so regions left behind by a crashed creator are recognisable and
    are removed by the next creator in the same private base.
    """

    def __init__(self, base_directory: str, boot_id: str, max_blob_bytes: int) -> None:
        import secrets
        self._fd = self._lock_fd = -1
        self._objects: set[str] = set()
        boot = _identity(boot_id, "boot_id")
        self.boot_id = boot
        self.region_id = secrets.token_hex(16)
        self.region_generation = secrets.randbelow(_MAX_SIGNED_64) + 1
        self.max_blob_bytes = _positive_int64(max_blob_bytes, "max_blob_bytes")
        private_base = os.path.join(base_directory, f"urlab-{os.geteuid()}")
        os.makedirs(private_base, mode=0o700, exist_ok=True)
        os.chmod(private_base, 0o700)
        sweep_orphaned_regions(private_base)
        self.directory_path = os.path.join(private_base, "urlab-" + secrets.token_hex(16))
        os.mkdir(self.directory_path, 0o700)
        try:
            self._fd = os.open(self.directory_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            self._lock_fd = _hold_owner_lock(self._fd)
            marker = f"{boot}\n{self.region_id}\n{self.region_generation}\n".encode()
            marker_fd = os.open(_OWNER_MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=self._fd)
            try: _write_all_at(marker_fd, 0, marker)
            finally: os.close(marker_fd)
        except BaseException:
            self.close()
            raise

    def create_challenge(self) -> tuple[str, bytes]:
        import secrets
        nonce = secrets.token_bytes(32)
        name = "chl-" + secrets.token_hex(16) + ".bin"
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o400, dir_fd=self._fd)
        try: _write_all_at(fd, 0, nonce)
        finally: os.close(fd)
        self._objects.add(name)
        return name, nonce

    def create_live_object(self, max_payload_bytes: int) -> ExactShmLiveObject:
        import secrets
        capacity = _positive_int64(max_payload_bytes, "max_payload_bytes")
        if capacity > self.max_blob_bytes: raise ValueError("live payload capacity exceeds region limit")
        name = "liv-" + secrets.token_hex(16) + ".bin"
        fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=self._fd)
        os.ftruncate(fd, 48 + capacity)
        self._objects.add(name)
        return ExactShmLiveObject(self.region_id, self.region_generation, name, 48 + capacity, fd, creator=True, directory_fd=self._fd)

    def retire_object(self, name: str) -> None:
        if name not in self._objects: return
        try: os.unlink(name, dir_fd=self._fd)
        except FileNotFoundError: pass
        self._objects.discard(name)

    def close(self) -> None:
        if self._fd < 0: return
        for name in tuple(self._objects):
            try: os.unlink(name, dir_fd=self._fd)
            except FileNotFoundError: pass
        self._objects.clear()
        for name in (_OWNER_MARKER, _OWNER_LOCK):
            try: os.unlink(name, dir_fd=self._fd)
            except FileNotFoundError: pass
        if self._lock_fd >= 0:
            os.close(self._lock_fd); self._lock_fd = -1
        os.close(self._fd); self._fd = -1
        try: os.rmdir(self.directory_path)
        except OSError: pass

    def __del__(self) -> None:
        try: self.close()
        except BaseException: pass


class ExactShmRegionAccess:
    """Retained, validated access to one creator-owned exact-payload region."""

    __slots__ = (
        "_boot_id",
        "_region_id",
        "_region_generation",
        "_max_blob_bytes",
        "_directory_fd",
        "_directory_device",
        "_directory_inode",
        "_lock",
    )

    def __init__(
        self,
        *,
        boot_id: str,
        region_id: str,
        region_generation: int,
        max_blob_bytes: int,
        directory_fd: int,
        directory_device: int,
        directory_inode: int,
    ) -> None:
        self._boot_id = boot_id
        self._region_id = region_id
        self._region_generation = region_generation
        self._max_blob_bytes = max_blob_bytes
        self._directory_fd = directory_fd
        self._directory_device = directory_device
        self._directory_inode = directory_inode
        self._lock = threading.Lock()

    @classmethod
    def open(
        cls,
        directory_path: str,
        boot_id: str,
        region_id: str,
        region_generation: int,
        max_blob_bytes: int,
    ) -> "ExactShmRegionAccess":
        if sys.platform != "linux":
            raise ExactShmAccessError("exact payload SHM is supported only on Linux")
        if not isinstance(directory_path, str) or not directory_path:
            raise ValueError("directory_path must be a non-empty string")
        boot = _identity(boot_id, "boot_id")
        region = _identity(region_id, "region_id")
        generation = _positive_int64(region_generation, "region_generation")
        blob_limit = _positive_int64(max_blob_bytes, "max_blob_bytes")

        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            directory_fd = os.open(directory_path, flags)
        except OSError as exc:
            raise ExactShmAccessError("SHM region directory could not be opened safely") from exc
        try:
            directory_stat = os.fstat(directory_fd)
            if (
                not stat.S_ISDIR(directory_stat.st_mode)
                or directory_stat.st_uid != os.geteuid()
                or directory_stat.st_nlink < 1
                or directory_stat.st_mode & 0o077
            ):
                raise ExactShmAccessError(
                    "SHM region directory is not private and creator-owned"
                )
            expected_marker = f"{boot}\n{region}\n{generation}\n".encode("utf-8")
            if len(expected_marker) > _MAX_MARKER_BYTES:
                raise ValueError("SHM marker identities are too long")
            marker = _read_relative_file(
                directory_fd,
                ".urlab-owner",
                expected_length=len(expected_marker),
                require_read_only=False,
                require_writable=False,
            )
            if marker != expected_marker:
                raise ExactShmAccessError("SHM region marker identity does not match")
            return cls(
                boot_id=boot,
                region_id=region,
                region_generation=generation,
                max_blob_bytes=blob_limit,
                directory_fd=directory_fd,
                directory_device=directory_stat.st_dev,
                directory_inode=directory_stat.st_ino,
            )
        except BaseException:
            os.close(directory_fd)
            raise

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._directory_fd < 0

    @property
    def boot_id(self) -> str:
        return self._boot_id

    @property
    def region_id(self) -> str:
        return self._region_id

    @property
    def region_generation(self) -> int:
        return self._region_generation

    def close(self) -> None:
        with self._lock:
            directory_fd, self._directory_fd = self._directory_fd, -1
        if directory_fd >= 0:
            os.close(directory_fd)

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass

    def __enter__(self) -> "ExactShmRegionAccess":
        if self.closed:
            raise ExactShmAccessError("SHM region access is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read_challenge(
        self,
        challenge_name: str,
        byte_length: int,
        expires_at_monotonic: float,
    ) -> bytes:
        deadline = _deadline(expires_at_monotonic)
        _not_expired(deadline)
        name = _object_name(challenge_name, "chl")
        length = _positive_int64(byte_length, "byte_length")
        if length > _MAX_CHALLENGE_BYTES:
            raise ValueError("challenge byte_length exceeds the bounded maximum")
        with self._borrow_directory() as directory_fd:
            result = _read_relative_file(
                directory_fd,
                name,
                expected_length=length,
                require_read_only=True,
                require_writable=False,
            )
        _not_expired(deadline)
        return result

    def open_live_object(self, descriptor: Mapping[str, object]) -> ExactShmLiveObject:
        if set(descriptor) != {"region_id", "region_generation", "object_name", "byte_length"}:
            raise ValueError("live SHM descriptor fields are invalid")
        if descriptor["region_id"] != self._region_id or descriptor["region_generation"] != self._region_generation:
            raise ExactShmAccessError("live SHM region identity is stale")
        name = _object_name(descriptor["object_name"], "liv")
        length = _positive_int64(descriptor["byte_length"], "byte_length")
        if length <= 48 or length > self._max_blob_bytes + 48:
            raise ValueError("live SHM object exceeds negotiated bounds")
        with self._borrow_directory() as directory_fd:
            fd, _ = _open_relative(directory_fd, name, os.O_RDONLY,
                expected_length=length, require_read_only=False, require_writable=False)
            return ExactShmLiveObject(self._region_id, self._region_generation, name,
                length, fd, creator=False, directory_fd=directory_fd)

    def write_staging(
        self,
        object_name: str,
        declared_byte_length: int,
        offset: int,
        data: bytes,
        expires_at_monotonic: float,
    ) -> None:
        deadline = _deadline(expires_at_monotonic)
        _not_expired(deadline)
        name = _object_name(object_name, "stg")
        total = self._blob_length(declared_byte_length)
        start = _nonnegative_int64(offset, "offset")
        if type(data) is not bytes:
            raise TypeError("data must be bytes")
        if not data:
            raise ValueError("data must be non-empty")
        if start > total or len(data) > total - start:
            raise ValueError("staging write exceeds the declared object bounds")

        with self._borrow_directory() as directory_fd:
            fd, identity = _open_relative(
                directory_fd,
                name,
                os.O_WRONLY,
                expected_length=total,
                require_read_only=False,
                require_writable=True,
            )
            try:
                _write_all_at(fd, start, data)
                _validate_open_and_path(
                    directory_fd,
                    name,
                    fd,
                    identity,
                    total,
                    require_read_only=False,
                    require_writable=True,
                )
            finally:
                os.close(fd)
        _not_expired(deadline)

    def read_sealed(
        self,
        object_name: str,
        declared_byte_length: int,
        sha256: str,
        offset: int,
        byte_length: int,
        expires_at_monotonic: float,
    ) -> bytes:
        deadline = _deadline(expires_at_monotonic)
        _not_expired(deadline)
        total = self._blob_length(declared_byte_length)
        start = _nonnegative_int64(offset, "offset")
        length = _positive_int64(byte_length, "byte_length")
        if start > total or length > total - start:
            raise ValueError("sealed read exceeds the declared object bounds")
        sealed = self.map_sealed(object_name, total, sha256, deadline)
        result = sealed.read(start, length)
        _not_expired(deadline)
        return result

    def map_sealed(
        self,
        object_name: str,
        declared_byte_length: int,
        sha256: str,
        expires_at_monotonic: float,
        *,
        verify: bool = True,
    ) -> "ExactShmSealedView":
        """Map one sealed object read-only, verifying its digest once."""

        deadline = _deadline(expires_at_monotonic)
        _not_expired(deadline)
        name = _object_name(object_name, "obj")
        total = self._blob_length(declared_byte_length)
        digest = _sha256(sha256)

        with self._borrow_directory() as directory_fd:
            fd, identity = _open_relative(
                directory_fd,
                name,
                os.O_RDONLY,
                expected_length=total,
                require_read_only=True,
                require_writable=False,
            )
            try:
                try:
                    mapping = mmap.mmap(
                        fd,
                        total,
                        # MAP_POPULATE faults every page synchronously on this thread;
                        # for large frames let the decode workers fault disjoint
                        # ranges in parallel instead.
                        flags=mmap.MAP_SHARED | (_MAP_POPULATE if total <= 256 * 1024 else 0),
                        prot=mmap.PROT_READ,
                    )
                except (OSError, ValueError) as exc:
                    raise ExactShmAccessError("sealed object could not be mapped") from exc
                _validate_open_and_path(
                    directory_fd,
                    name,
                    fd,
                    identity,
                    total,
                    require_read_only=True,
                    require_writable=False,
                )
            finally:
                os.close(fd)
        view = memoryview(mapping)
        if verify:
            # Large sealed objects are described by the SHA-256 of their first
            # 4 KiB (hashing hundreds of MB per frame dominated reads).
            matched = (
                len(view) > 256 * 1024 and _digest(view[:4096]) == digest
            ) or _digest(view) == digest
            if not matched:
                raise ExactShmAccessError("sealed object SHA-256 does not match its descriptor")
        _not_expired(deadline)
        return ExactShmSealedView(name, total, digest, view)

    def _blob_length(self, value: int) -> int:
        length = _positive_int64(value, "declared_byte_length")
        if length > self._max_blob_bytes or length > sys.maxsize:
            raise ValueError("declared_byte_length exceeds the negotiated blob limit")
        return length

    def _borrow_directory(self) -> "_BorrowedDirectory":
        with self._lock:
            if self._directory_fd < 0:
                raise ExactShmAccessError("SHM region access is closed")
            try:
                borrowed = os.dup(self._directory_fd)
            except OSError as exc:
                raise ExactShmAccessError("SHM region directory could not be retained") from exc
        try:
            current = os.fstat(borrowed)
        except OSError as exc:
            os.close(borrowed)
            raise ExactShmAccessError("SHM region directory identity was lost") from exc
        if (
            current.st_dev != self._directory_device
            or current.st_ino != self._directory_inode
            or not stat.S_ISDIR(current.st_mode)
        ):
            os.close(borrowed)
            raise ExactShmAccessError("SHM region directory identity changed")
        return _BorrowedDirectory(borrowed)


class _BorrowedDirectory:
    __slots__ = ("fd",)

    def __init__(self, fd: int) -> None:
        self.fd = fd

    def __enter__(self) -> int:
        return self.fd

    def __exit__(self, *_: object) -> None:
        os.close(self.fd)
        self.fd = -1


def _read_relative_file(
    directory_fd: int,
    name: str,
    *,
    expected_length: int,
    require_read_only: bool,
    require_writable: bool,
) -> bytes:
    fd, identity = _open_relative(
        directory_fd,
        name,
        os.O_RDONLY,
        expected_length=expected_length,
        require_read_only=require_read_only,
        require_writable=require_writable,
    )
    try:
        result = _read_exact_at(fd, 0, expected_length)
        _validate_open_and_path(
            directory_fd,
            name,
            fd,
            identity,
            expected_length,
            require_read_only=require_read_only,
            require_writable=require_writable,
        )
        return result
    finally:
        os.close(fd)


def _open_relative(
    directory_fd: int,
    name: str,
    access: int,
    *,
    expected_length: int,
    require_read_only: bool,
    require_writable: bool,
) -> tuple[int, tuple[int, int]]:
    try:
        fd = os.open(name, access | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory_fd)
    except OSError as exc:
        raise ExactShmAccessError(f"exact SHM object {name!r} could not be opened") from exc
    opened = os.fstat(fd)
    identity = (opened.st_dev, opened.st_ino)
    try:
        _validate_stat(
            opened,
            expected_length,
            require_read_only=require_read_only,
            require_writable=require_writable,
        )
        _validate_open_and_path(
            directory_fd,
            name,
            fd,
            identity,
            expected_length,
            require_read_only=require_read_only,
            require_writable=require_writable,
        )
    except BaseException:
        os.close(fd)
        raise
    return fd, identity


def _validate_open_and_path(
    directory_fd: int,
    name: str,
    fd: int,
    identity: tuple[int, int],
    expected_length: int,
    *,
    require_read_only: bool,
    require_writable: bool,
) -> None:
    opened = os.fstat(fd)
    try:
        path = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise ExactShmAccessError("exact SHM object path disappeared") from exc
    _validate_stat(
        opened,
        expected_length,
        require_read_only=require_read_only,
        require_writable=require_writable,
    )
    _validate_stat(
        path,
        expected_length,
        require_read_only=require_read_only,
        require_writable=require_writable,
    )
    if (opened.st_dev, opened.st_ino) != identity or (path.st_dev, path.st_ino) != identity:
        raise ExactShmAccessError("exact SHM object path identity changed")


def _validate_stat(
    value: os.stat_result,
    expected_length: int,
    *,
    require_read_only: bool,
    require_writable: bool,
) -> None:
    mode = stat.S_IMODE(value.st_mode)
    if (
        not stat.S_ISREG(value.st_mode)
        or value.st_uid != os.geteuid()
        or value.st_nlink != 1
        or value.st_size != expected_length
        or mode & 0o077
        or (require_read_only and (mode & 0o700) != 0o400)
        or (require_writable and (mode & 0o600) != 0o600)
    ):
        raise ExactShmAccessError("exact SHM object identity, mode, or size is invalid")


def default_shm_base() -> str:
    """Return the tmpfs base for creator-owned regions, falling back to the temp dir."""

    if sys.platform == "linux" and os.path.isdir("/dev/shm"):
        return "/dev/shm"
    import tempfile
    return tempfile.gettempdir()


def _digest(data: memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def _hold_owner_lock(directory_fd: int) -> int:
    fd = os.open(_OWNER_LOCK, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=directory_fd)
    if os.name == "posix":
        import fcntl
        try: fcntl.flock(fd, fcntl.LOCK_SH)
        except BaseException:
            os.close(fd)
            raise
    return fd


def sweep_orphaned_regions(private_base: str) -> int:
    """Remove region directories whose creator no longer holds its owner lock.

    Only ``urlab-<token>`` directories that carry an owner lock file and contain
    nothing but region files are considered. Returns the number removed.
    """

    if os.name != "posix":
        return 0
    import fcntl
    try:
        base_fd = os.open(private_base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return 0
    removed = 0
    try:
        base = os.fstat(base_fd)
        if base.st_uid != os.geteuid() or base.st_mode & 0o077:
            return 0
        for name in os.listdir(base_fd):
            if _REGION_NAME.fullmatch(name) is None:
                continue
            try:
                if _remove_orphaned_region(base_fd, name, fcntl):
                    removed += 1
            except OSError:
                continue
    finally:
        os.close(base_fd)
    return removed


def _remove_orphaned_region(base_fd: int, name: str, fcntl: object) -> bool:
    directory_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=base_fd)
    try:
        directory = os.fstat(directory_fd)
        if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid():
            return False
        try:
            lock_fd = os.open(_OWNER_LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory_fd)
        except FileNotFoundError:
            return False
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined]
            except BlockingIOError:
                return False
            entries = os.listdir(directory_fd)
            if _OWNER_MARKER not in entries and time.time() - directory.st_mtime < _ORPHAN_GRACE_S:
                return False
            if any(entry not in (_OWNER_MARKER, _OWNER_LOCK) and _TOKEN_NAME.fullmatch(entry) is None
                   for entry in entries):
                return False
            for entry in entries:
                if entry != _OWNER_LOCK:
                    os.unlink(entry, dir_fd=directory_fd)
            os.unlink(_OWNER_LOCK, dir_fd=directory_fd)
        finally:
            os.close(lock_fd)
    finally:
        os.close(directory_fd)
    os.rmdir(name, dir_fd=base_fd)
    return True


def _read_exact_at(fd: int, offset: int, byte_length: int) -> bytes:
    result = bytearray()
    while len(result) < byte_length:
        try:
            chunk = os.pread(fd, byte_length - len(result), offset + len(result))
        except InterruptedError:
            continue
        if not chunk:
            raise ExactShmAccessError("exact SHM object ended before its declared length")
        result.extend(chunk)
    return bytes(result)


def _write_all_at(fd: int, offset: int, data: bytes) -> None:
    written = 0
    while written < len(data):
        try:
            count = os.pwrite(fd, data[written:], offset + written)
        except InterruptedError:
            continue
        if count <= 0:
            raise ExactShmAccessError("exact SHM staging write did not complete")
        written += count


def _identity(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be a non-empty single-line string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8") from exc
    if len(encoded) > _MAX_ID_BYTES:
        raise ValueError(f"{name} exceeds the identity byte limit")
    return value


def _object_name(value: object, prefix: str) -> str:
    if not isinstance(value, str) or _TOKEN_NAME.fullmatch(value) is None:
        raise ValueError("object name is not an exact creator-minted relative name")
    if not value.startswith(prefix + "-"):
        raise ValueError(f"object name is not a {prefix} object")
    return value


def _sha256(value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("sha256 must be exactly 64 lowercase hexadecimal characters")
    return value


def _positive_int64(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a positive signed integer")
    if not 1 <= value <= _MAX_SIGNED_64:
        raise ValueError(f"{name} must be a positive signed integer")
    return value


def _nonnegative_int64(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a nonnegative signed integer")
    if not 0 <= value <= _MAX_SIGNED_64:
        raise ValueError(f"{name} must be a nonnegative signed integer")
    return value


def _deadline(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expires_at_monotonic must be a finite absolute deadline")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("expires_at_monotonic must be a finite absolute deadline")
    return result


def _not_expired(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise ExactShmAccessError("exact SHM object has expired")


__all__ = [
    "ExactShmAccessError",
    "ExactShmRegionAccess",
    "ExactShmSealedView",
    "default_shm_base",
    "sweep_orphaned_regions",
]
