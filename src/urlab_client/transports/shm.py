# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Readers for explicit same-host latest state and camera SHM buffers.

The command/reply ring has been removed. Exact bulk payload SHM is negotiated
through :class:`urlab_client.Connection` and is implemented separately.
"""

from __future__ import annotations

import logging
import mmap
import os
import struct
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from . import FrameCallback, SnapshotCallback, parse_camera_frame

logger = logging.getLogger(__name__)

try:  # pragma: no cover - trivial import guard
    import msgpack  # type: ignore
except ImportError:  # pragma: no cover
    msgpack = None  # noqa: N816

# Latest-buffer layout shared with FMjShmHeader.
URLAB_SHM_MAGIC = 0x42_4C_52_55  # 'URLB' little-endian
URLAB_SHM_PROTOCOL_VERSION = 1
SHM_HEADER_SIZE = 64
SHM_OFF_MAGIC = 0
SHM_OFF_PROTOCOL = 4
SHM_OFF_STRIDE = 8
SHM_OFF_NBUFFERS = 12
SHM_OFF_SEQUENCE = 16
SHM_OFF_LATEST_IDX = 24


class ShmStreamReader:
    """Explicit reader for same-host latest state and camera SHM buffers.

    This object has no command channel and no fallback transport. It opens only
    server-advertised latest-buffer files beneath ``shm_dir``. Command and bulk
    data traffic use their independently negotiated transports.
    """

    def __init__(
        self,
        shm_dir: str,
        *,
        poll_interval_s: float = 0.001,
        open_timeout_s: float = 5.0,
    ) -> None:
        self.shm_dir = shm_dir
        self._poll_interval_s = poll_interval_s
        self._open_timeout_s = open_timeout_s
        self._state_path = os.path.join(shm_dir, "state.shm")
        self._state_thread: Optional[threading.Thread] = None
        self._state_stop: Optional[threading.Event] = None
        self._cam_threads: Dict[Tuple[str, str], threading.Thread] = {}
        self._cam_stops: Dict[Tuple[str, str], threading.Event] = {}

    def start_camera_stream(
        self,
        prefix: str,
        name: str,
        on_frame: Callable[[bytes], None],
        *,
        shm_file_name: Optional[str] = None,
    ) -> None:
        """Read the exact server-named camera buffer beneath ``shm_dir``.

        ``shm_file_name`` is authoritative and is reduced to a basename for
        containment. An absent name means this camera has no latest SHM buffer,
        so no reader is started.
        """
        key = (prefix, name)
        if not shm_file_name:
            logger.debug(
                "ShmStreamReader: camera %s/%s has no advertised SHM file",
                prefix, name,
            )
            return
        # Basename only: the segment always lives directly in the session dir,
        # and an untrusted server must not be able to steer the open elsewhere.
        cam_path = os.path.join(self.shm_dir, os.path.basename(shm_file_name))
        if key in self._cam_threads and self._cam_threads[key].is_alive():
            return
        self._cam_stops[key] = threading.Event()
        t = threading.Thread(
            target=self._camera_loop,
            args=(key, cam_path, on_frame),
            name=f"URLabShmCam-{prefix}-{name}",
            daemon=True,
        )
        self._cam_threads[key] = t
        t.start()

    def stop_camera_streams(self) -> None:
        for ev in self._cam_stops.values():
            ev.set()
        for t in self._cam_threads.values():
            t.join(timeout=1.0)
        self._cam_stops.clear()
        self._cam_threads.clear()

    def _camera_loop(
        self,
        key: Tuple[str, str],
        cam_path: str,
        on_frame: Callable[[bytes], None],
    ) -> None:
        # Wait only for the selected latest buffer; this reader has no alternate
        # command or stream transport.
        deadline = time.monotonic() + self._open_timeout_s
        while time.monotonic() < deadline:
            if self._cam_stops[key].is_set():
                return
            if os.path.isfile(cam_path):
                break
            time.sleep(self._poll_interval_s)
        else:
            logger.debug(
                "ShmStreamReader: camera %s/%s SHM buffer did not appear",
                key[0], key[1],
            )
            return

        fd: Optional[int] = None
        try:
            fd = os.open(cam_path, os.O_RDONLY)
            file_size = os.fstat(fd).st_size
            mm = mmap.mmap(fd, file_size, access=mmap.ACCESS_READ)
        except (OSError, ValueError, OverflowError) as exc:
            if fd is not None:
                os.close(fd)
            logger.debug("ShmStreamReader: camera mmap failed for %s: %s",
                         cam_path, exc)
            return
        try:
            magic, protocol, stride, nbufs = struct.unpack_from(
                "<IIII", mm, SHM_OFF_MAGIC
            )
            if magic != URLAB_SHM_MAGIC or protocol != URLAB_SHM_PROTOCOL_VERSION:
                logger.debug("ShmStreamReader: camera %s header mismatch", cam_path)
                return
            last_seq = 0
            stop_ev = self._cam_stops[key]
            while not stop_ev.is_set():
                seq = struct.unpack_from("<Q", mm, SHM_OFF_SEQUENCE)[0]
                if seq == last_seq:
                    time.sleep(self._poll_interval_s)
                    continue
                idx = struct.unpack_from("<I", mm, SHM_OFF_LATEST_IDX)[0]
                if idx >= nbufs:
                    last_seq = seq
                    continue
                slot_off = SHM_HEADER_SIZE + idx * stride
                size = struct.unpack_from("<I", mm, slot_off)[0]
                if size == 0 or size + 4 > stride:
                    last_seq = seq
                    continue
                # Payload is [meta][pixels]; size covers both.
                payload = bytes(mm[slot_off + 4 : slot_off + 4 + size])
                seq_after = struct.unpack_from("<Q", mm, SHM_OFF_SEQUENCE)[0]
                if seq_after - seq > nbufs:
                    last_seq = seq_after
                    continue
                last_seq = seq
                try:
                    pixels, frame_id, sim_time, capture_time = parse_camera_frame(payload)
                except ValueError as exc:
                    # A malformed versioned frame is local data corruption, not
                    # a transport failure.  Drop it and keep this SHM reader
                    # alive for the next complete frame.
                    logger.warning(
                        "ShmStreamReader: dropping malformed camera frame for "
                        "%s/%s: %s", key[0], key[1], exc,
                    )
                    continue
                try:
                    on_frame(pixels, frame_id, sim_time, capture_time)
                except Exception as exc:  # pragma: no cover - callback-defensive
                    logger.debug(
                        "ShmStreamReader: camera frame callback raised: %s", exc
                    )
        finally:
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass

    # -- state stream (SHM) ---------------------------------------------

    def start_state_stream(self, on_snapshot: SnapshotCallback) -> None:
        if self._state_thread is not None and self._state_thread.is_alive():
            return
        self._state_stop = threading.Event()
        self._state_thread = threading.Thread(
            target=self._state_loop,
            args=(on_snapshot,),
            name="URLabShmStateSub",
            daemon=True,
        )
        self._state_thread.start()

    def stop_state_stream(self) -> None:
        if self._state_stop is not None:
            self._state_stop.set()
        if self._state_thread is not None:
            self._state_thread.join(timeout=1.0)
            self._state_thread = None
        self._state_stop = None

    def _open_state_region(self) -> Optional[Tuple[Any, mmap.mmap, int, int]]:
        """Wait for the SHM file to appear, validate its header, and return
        an mmap'd view + parsed (stride, n_buffers). Returns None on
        timeout or header mismatch."""
        deadline = time.monotonic() + self._open_timeout_s
        while time.monotonic() < deadline:
            if (self._state_stop is not None and self._state_stop.is_set()):
                return None
            if os.path.isfile(self._state_path):
                try:
                    fd = os.open(self._state_path, os.O_RDONLY)
                except OSError:
                    time.sleep(self._poll_interval_s)
                    continue
                try:
                    file_size = os.fstat(fd).st_size
                    if file_size < SHM_HEADER_SIZE:
                        # Producer hasn't finished initialising yet.
                        os.close(fd)
                        time.sleep(self._poll_interval_s)
                        continue
                    mm = mmap.mmap(fd, file_size, access=mmap.ACCESS_READ)
                except (OSError, ValueError, OverflowError) as exc:
                    os.close(fd)
                    logger.debug("ShmStreamReader: mmap failed for %s: %s",
                                 self._state_path, exc)
                    time.sleep(self._poll_interval_s)
                    continue

                # Header validation. magic + protocol must match.
                magic, protocol, stride, nbufs = struct.unpack_from(
                    "<IIII", mm, SHM_OFF_MAGIC
                )
                if magic != URLAB_SHM_MAGIC:
                    logger.debug("ShmStreamReader: magic mismatch (0x%x); retrying", magic)
                    mm.close()
                    os.close(fd)
                    time.sleep(self._poll_interval_s)
                    continue
                if protocol != URLAB_SHM_PROTOCOL_VERSION:
                    logger.error(
                        "ShmStreamReader: protocol mismatch (file=%d, client=%d)",
                        protocol, URLAB_SHM_PROTOCOL_VERSION,
                    )
                    mm.close()
                    os.close(fd)
                    return None
                logger.info(
                    "ShmStreamReader: opened %s (stride=%d, n_buffers=%d)",
                    self._state_path, stride, nbufs,
                )
                return (fd, mm, stride, nbufs)
            time.sleep(self._poll_interval_s)
        logger.warning("ShmStreamReader: state.shm did not appear at %s within %.1fs",
                       self._state_path, self._open_timeout_s)
        return None

    def _state_loop(self, on_snapshot: SnapshotCallback) -> None:
        if msgpack is None:
            return
        opened = self._open_state_region()
        if opened is None:
            return
        fd, mm, stride, nbufs = opened
        last_seq = 0
        try:
            assert self._state_stop is not None
            while not self._state_stop.is_set():
                # Acquire-load via reading the sequence first; the publisher
                # writes the slot, then updates latest_idx (release-store),
                # then bumps the sequence. Reading sequence > latest_idx >
                # buffer in this order gives us a happens-before chain.
                seq = struct.unpack_from("<Q", mm, SHM_OFF_SEQUENCE)[0]
                if seq == last_seq:
                    time.sleep(self._poll_interval_s)
                    continue
                idx = struct.unpack_from("<I", mm, SHM_OFF_LATEST_IDX)[0]
                if idx >= nbufs:
                    last_seq = seq
                    continue
                slot_off = SHM_HEADER_SIZE + idx * stride
                size = struct.unpack_from("<I", mm, slot_off)[0]
                if size == 0 or size + 4 > stride:
                    last_seq = seq
                    continue
                payload = mm[slot_off + 4 : slot_off + 4 + size]
                # Re-read sequence; if it changed during the copy we got a
                # torn read (publisher swapped indices and overwrote our
                # slot). Skip and try again next tick.
                seq_after = struct.unpack_from("<Q", mm, SHM_OFF_SEQUENCE)[0]
                if seq_after - seq > nbufs:
                    # Producer has wrapped around past our slot. Drop.
                    last_seq = seq_after
                    continue
                last_seq = seq
                try:
                    snap = msgpack.unpackb(payload, raw=False, strict_map_key=False)
                except Exception as exc:
                    logger.debug("ShmStreamReader: state decode failed: %s", exc)
                    continue
                try:
                    on_snapshot(snap)
                except Exception as exc:  # pragma: no cover - callback-defensive
                    logger.debug("ShmStreamReader: snapshot callback raised: %s", exc)
        finally:
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass

    def close(self) -> None:
        """Stop every active latest-buffer reader. Idempotent."""
        self.stop_state_stream()
        self.stop_camera_streams()


__all__ = ["ShmStreamReader"]
