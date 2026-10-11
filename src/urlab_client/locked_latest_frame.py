"""Cross-process locked latest-frame file with a nonblocking coalescing writer."""
from __future__ import annotations

import os, struct, threading, time

from ._exact_shm import ExactShmLiveObject

MAGIC = b"URLVSTRM"
LAYOUT_VERSION = 1
HEADER_BYTES = 48
_HEADER = struct.Struct("<8sIIQQIIQ")
_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}


def _local_lock(path: str) -> threading.Lock:
    key = os.path.abspath(path)
    with _LOCKS_GUARD: return _LOCKS.setdefault(key, threading.Lock())


def _try_lock(fd: int, *, exclusive: bool) -> bool:
    if os.name == "nt":
        import ctypes, msvcrt
        from ctypes import wintypes
        class OVERLAPPED(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]
        flags = 0x1 | (0x2 if exclusive else 0)  # FAIL_IMMEDIATELY | EXCLUSIVE
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if kernel32.LockFileEx(msvcrt.get_osfhandle(fd), flags, 0, 0xffffffff, 0xffffffff, ctypes.byref(OVERLAPPED())):
            return True
        error = ctypes.get_last_error()
        if error == 33:  # ERROR_LOCK_VIOLATION
            return False
        raise ctypes.WinError(error)
    import fcntl
    try: fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB); return True
    except BlockingIOError: return False


def _unlock(fd: int) -> None:
    if os.name == "nt":
        import ctypes, msvcrt
        from ctypes import wintypes
        class OVERLAPPED(ctypes.Structure):
            _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.UnlockFileEx(msvcrt.get_osfhandle(fd), 0, 0xffffffff, 0xffffffff, ctypes.byref(OVERLAPPED())):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        import fcntl; fcntl.flock(fd, fcntl.LOCK_UN)


def _pwrite_exact(fd: int, value: bytes, offset: int) -> None:
    written = 0
    while written < len(value):
        if hasattr(os, "pwrite"):
            count = os.pwrite(fd, value[written:], offset + written)
        else:  # Windows: same-process mutex + file lock serialize this handle's seek.
            os.lseek(fd, offset + written, os.SEEK_SET)
            count = os.write(fd, value[written:])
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
    return b"".join(chunks)


class LockedLatestFrameWriter:
    def __init__(self, obj: ExactShmLiveObject, max_payload_bytes: int) -> None:
        region_generation = obj.region_generation
        if not 0 < region_generation <= (1 << 63)-1 or max_payload_bytes <= 0: raise ValueError("invalid region generation or capacity")
        if obj.byte_length != HEADER_BYTES + max_payload_bytes: raise ValueError("live object does not match latest-frame capacity")
        self.path = f"{obj.region_id}:{obj.object_name}"
        self.generation, self.capacity = region_generation, max_payload_bytes
        self._fd = obj.duplicate_fd()
        self._condition = threading.Condition(); self._pending: bytes | None = None; self._stop = False; self._sequence = 0
        self._thread = threading.Thread(target=self._run, name="URLab.LatestFrame", daemon=True); self._thread.start()

    def submit(self, frame: bytes) -> None:
        if type(frame) is not bytes or not frame or len(frame) > self.capacity: raise ValueError("frame exceeds latest-frame capacity")
        with self._condition:
            if self._stop: raise RuntimeError("latest-frame writer is stopped")
            self._pending = frame; self._condition.notify()

    def close(self) -> None:
        with self._condition: self._stop = True; self._condition.notify_all()
        self._thread.join(); os.close(self._fd)

    def _run(self) -> None:
        local = _local_lock(self.path)
        while True:
            with self._condition:
                while self._pending is None and not self._stop: self._condition.wait()
                if self._stop:
                    self._pending = None
                    return
                frame = self._pending; self._pending = None
            if not local.acquire(blocking=False):
                with self._condition:
                    if self._stop: return
                    if self._pending is None: self._pending = frame
                time.sleep(0.001); continue
            try:
                if not _try_lock(self._fd, exclusive=True):
                    with self._condition:
                        if self._stop: return
                        if self._pending is None: self._pending = frame
                    time.sleep(0.001); continue
                try:
                    if self._sequence == (1 << 63) - 1:
                        raise OverflowError("latest-frame sequence exhausted signed64 range")
                    self._sequence += 1
                    _pwrite_exact(self._fd, frame, HEADER_BYTES)
                    header = _HEADER.pack(MAGIC, LAYOUT_VERSION, HEADER_BYTES, self.generation, self._sequence, len(frame), self.capacity, 0)
                    _pwrite_exact(self._fd, header, 0)
                finally: _unlock(self._fd)
            finally: local.release()


class LockedLatestFrameReader:
    def __init__(self, obj: ExactShmLiveObject, max_payload_bytes: int) -> None:
        if obj.byte_length != HEADER_BYTES + max_payload_bytes: raise ValueError("live object does not match latest-frame capacity")
        self.path = f"{obj.region_id}:{obj.object_name}"
        self.generation, self.capacity = obj.region_generation, max_payload_bytes
        self._fd = obj.duplicate_fd(); self.last_sequence = 0

    def close(self) -> None: os.close(self._fd)

    def read_latest(self) -> bytes | None:
        local = _local_lock(self.path)
        if not local.acquire(blocking=False): return None
        try:
            if not _try_lock(self._fd, exclusive=False): return None
            try:
                raw = _pread_exact(self._fd, HEADER_BYTES, 0)
                magic, version, header_bytes, generation, sequence, length, capacity, reserved = _HEADER.unpack(raw)
                if raw == bytes(HEADER_BYTES): return None
                if magic != MAGIC or version != 1 or header_bytes != HEADER_BYTES or reserved != 0: raise ValueError("invalid latest-frame header")
                if generation != self.generation: raise ValueError("stale latest-frame region generation")
                if capacity != self.capacity or not 0 < length <= capacity: raise ValueError("invalid latest-frame payload bounds")
                if sequence <= self.last_sequence: return None
                payload = _pread_exact(self._fd, length, HEADER_BYTES)
                self.last_sequence = sequence
                return payload
            finally: _unlock(self._fd)
        finally: local.release()
