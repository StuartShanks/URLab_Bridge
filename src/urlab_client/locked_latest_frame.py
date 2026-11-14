"""Cross-process latest-frame file with a lock-free seqlock writer.

Layout 2: a 48-byte header followed by the payload. The header's last u64 is a
sequence lock: the writer makes it odd, writes the payload and header fields,
then makes it even again. Readers copy and retry when the lock changed while
they copied, so they never block or delay the writer.
"""
from __future__ import annotations

import os
import struct
import threading
import time

from ._exact_shm import ExactShmLiveObject

MAGIC = b"URLVSTRM"
LATEST_FRAME_LAYOUT_VERSION = 2
HEADER_BYTES = 48
SEQLOCK_OFFSET = 40
_FIELDS = struct.Struct("<8sIIQQII")
_SEQLOCK = struct.Struct("<Q")
_EMPTY_FIELDS = bytes(_FIELDS.size)
_U64_MASK = (1 << 64) - 1
_READ_ATTEMPTS = 4
_MIN_POLL_S = 0.0002
_MAX_POLL_S = 0.002
_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}


def _local_lock(path: str) -> threading.Lock:
    key = os.path.abspath(path)
    with _LOCKS_GUARD: return _LOCKS.setdefault(key, threading.Lock())


def _pwrite_exact(fd: int, value: bytes, offset: int) -> None:
    written = 0
    view = memoryview(value)
    while written < len(value):
        if hasattr(os, "pwrite"):
            count = os.pwrite(fd, view[written:], offset + written)
        else:  # Windows: the same-path mutex serializes this handle's seek.
            os.lseek(fd, offset + written, os.SEEK_SET)
            count = os.write(fd, view[written:])
        if count <= 0: raise OSError(f"short latest-frame write: {written} of {len(value)} bytes")
        written += count


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    chunks: list[bytes] = []
    read = 0
    while read < length:
        if hasattr(os, "pread"):
            chunk = os.pread(fd, length - read, offset + read)
        else:
            os.lseek(fd, offset + read, os.SEEK_SET)
            chunk = os.read(fd, length - read)
        if not chunk: raise OSError(f"short latest-frame read: {read} of {length} bytes")
        chunks.append(chunk); read += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


class _PositionGuard:
    """Serializes seek+read/write pairs on platforms without pread/pwrite."""

    def __init__(self, path: str) -> None:
        self._lock = None if hasattr(os, "pread") else _local_lock(path)

    def __enter__(self) -> None:
        if self._lock is not None: self._lock.acquire()

    def __exit__(self, *_: object) -> None:
        if self._lock is not None: self._lock.release()


class LockedLatestFrameWriter:
    def __init__(self, obj: ExactShmLiveObject, max_payload_bytes: int) -> None:
        region_generation = obj.region_generation
        if not 0 < region_generation <= (1 << 63)-1 or max_payload_bytes <= 0: raise ValueError("invalid region generation or capacity")
        if obj.byte_length != HEADER_BYTES + max_payload_bytes: raise ValueError("live object does not match latest-frame capacity")
        self.path = f"{obj.region_id}:{obj.object_name}"
        self.generation, self.capacity = region_generation, max_payload_bytes
        self._fd = obj.duplicate_fd()
        self._guard = _PositionGuard(self.path)
        with self._guard: (current,) = _SEQLOCK.unpack(_pread_exact(self._fd, _SEQLOCK.size, SEQLOCK_OFFSET))
        self._seqlock = (current + (current & 1)) & _U64_MASK
        self._io = threading.Lock(); self._epoch = 0
        self._condition = threading.Condition(); self._pending: tuple[bytes, int] | None = None; self._stop = False; self._sequence = 0
        self._thread = threading.Thread(target=self._run, name="URLab.LatestFrame", daemon=True); self._thread.start()

    def submit(self, frame: bytes) -> None:
        if type(frame) is not bytes or not frame or len(frame) > self.capacity: raise ValueError("frame exceeds latest-frame capacity")
        with self._condition:
            if self._stop: raise RuntimeError("latest-frame writer is stopped")
            self._pending = (frame, self._epoch); self._condition.notify()

    def clear(self) -> None:
        """Generation barrier: drop queued work and publish no frame, without waiting for readers."""
        with self._io:
            with self._condition:
                if self._stop: raise RuntimeError("latest-frame writer is stopped")
                self._epoch += 1; self._pending = None
            self._write_locked(_EMPTY_FIELDS, None)

    def close(self) -> None:
        with self._condition: self._stop = True; self._condition.notify_all()
        self._thread.join(); os.close(self._fd)

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stop: self._condition.wait()
                if self._stop:
                    self._pending = None
                    return
                (frame, epoch), self._pending = self._pending, None
            with self._io:
                with self._condition:
                    if self._stop: return
                    if epoch != self._epoch: continue
                if self._sequence == (1 << 63) - 1:
                    raise OverflowError("latest-frame sequence exhausted signed64 range")
                self._sequence += 1
                fields = _FIELDS.pack(MAGIC, LATEST_FRAME_LAYOUT_VERSION, HEADER_BYTES, self.generation,
                                      self._sequence, len(frame), self.capacity)
                self._write_locked(fields, frame)

    def _write_locked(self, fields: bytes, frame: bytes | None) -> None:
        with self._guard:
            self._seqlock = (self._seqlock + 1) & _U64_MASK
            _pwrite_exact(self._fd, _SEQLOCK.pack(self._seqlock), SEQLOCK_OFFSET)
            if frame is not None: _pwrite_exact(self._fd, frame, HEADER_BYTES)
            _pwrite_exact(self._fd, fields, 0)
            self._seqlock = (self._seqlock + 1) & _U64_MASK
            _pwrite_exact(self._fd, _SEQLOCK.pack(self._seqlock), SEQLOCK_OFFSET)


class LockedLatestFrameReader:
    def __init__(self, obj: ExactShmLiveObject, max_payload_bytes: int) -> None:
        if obj.byte_length != HEADER_BYTES + max_payload_bytes: raise ValueError("live object does not match latest-frame capacity")
        self.path = f"{obj.region_id}:{obj.object_name}"
        self.generation, self.capacity = obj.region_generation, max_payload_bytes
        self._fd = obj.duplicate_fd(); self.last_sequence = 0
        self._guard = _PositionGuard(self.path)

    def close(self) -> None: os.close(self._fd)

    def read_latest(self, timeout_ms: int = 0) -> bytes | None:
        """Return a frame newer than the last one read, or None.

        With ``timeout_ms > 0`` poll with backoff until a new frame arrives or the
        timeout elapses; the writer is never delayed by readers.
        """
        if type(timeout_ms) is not int or timeout_ms < 0: raise ValueError("timeout_ms must be nonnegative int")
        frame = self._try_read()
        if frame is not None or timeout_ms == 0: return frame
        deadline = time.monotonic() + timeout_ms / 1000.0
        delay = _MIN_POLL_S
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0: return None
            time.sleep(min(delay, remaining)); delay = min(delay * 2, _MAX_POLL_S)
            frame = self._try_read()
            if frame is not None: return frame

    def _try_read(self) -> bytes | None:
        for _ in range(_READ_ATTEMPTS):
            with self._guard: raw = _pread_exact(self._fd, HEADER_BYTES, 0)
            (lock,) = _SEQLOCK.unpack_from(raw, SEQLOCK_OFFSET)
            if lock & 1: continue
            if raw[:_FIELDS.size] == _EMPTY_FIELDS: return None
            magic, version, header_bytes, generation, sequence, length, capacity = _FIELDS.unpack_from(raw)
            error = None
            if magic != MAGIC or version != LATEST_FRAME_LAYOUT_VERSION or header_bytes != HEADER_BYTES: error = "invalid latest-frame header"
            elif generation != self.generation: error = "stale latest-frame region generation"
            elif capacity != self.capacity or not 0 < length <= capacity: error = "invalid latest-frame payload bounds"
            if error is None and sequence <= self.last_sequence: return None
            payload = None if error is not None else self._read_payload(length)
            with self._guard: (after,) = _SEQLOCK.unpack(_pread_exact(self._fd, _SEQLOCK.size, SEQLOCK_OFFSET))
            if after != lock: continue
            if error is not None: raise ValueError(error)
            self.last_sequence = sequence
            return payload
        return None

    def _read_payload(self, length: int) -> bytes:
        with self._guard: return _pread_exact(self._fd, length, HEADER_BYTES)
