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

"""Lossless transfer encodings for network ``payload_read`` replies.

``zstd_delta32`` (see the plugin's ``PayloadReadEncoding.h``): the range is cut
into ``chunk_bytes`` chunks, each independently

  1. viewed as little-endian uint32 words and delta-coded
     (``d[0] = w[0]``, ``d[k] = w[k] - w[k-1] mod 2**32``, restarting per chunk);
     the 0..3 tail bytes past the last whole word follow raw,
  2. zstd-compressed.

For RGBA8 frames one word is one pixel, so this is a previous-pixel predictor
(~2.6x smaller on rendered images). The inverse is a uint32 prefix sum, which
NumPy runs at memory speed; chunks decode in parallel because zstd and NumPy
both release the GIL.
"""

from __future__ import annotations

import concurrent.futures
import threading
from collections.abc import Sequence

import numpy as np

ZSTD_DELTA32 = "zstd_delta32"
# Below this a range is not worth encoding (the server returns it raw anyway).
MIN_ENCODED_BYTES = 256 * 1024

try:  # Optional: without it the client simply never asks for encoding.
    import zstandard as _zstd
except ImportError:  # pragma: no cover - exercised where zstandard is absent
    _zstd = None

_POOL: concurrent.futures.ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def available() -> bool:
    return _zstd is not None


def _pool() -> concurrent.futures.ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=12, thread_name_prefix="urlab_payload_decode"
                )
    return _POOL


def decode_zstd_delta32(
    data: bytes | memoryview,
    chunk_sizes: Sequence[int],
    chunk_bytes: int,
    raw_byte_length: int,
) -> memoryview:
    """Inverts ``zstd_delta32``; returns a read-only view of the raw bytes."""

    if _zstd is None:
        raise RuntimeError("zstandard is required to decode zstd_delta32 replies")
    if chunk_bytes <= 0 or chunk_bytes % 4 or raw_byte_length < 0:
        raise ValueError("invalid zstd_delta32 chunk geometry")
    expected_chunks = -(-raw_byte_length // chunk_bytes) if raw_byte_length else 0
    sizes = [int(size) for size in chunk_sizes]
    if (
        len(sizes) != expected_chunks
        or any(size < 0 for size in sizes)
        or sum(sizes) != len(data)
    ):
        raise ValueError("zstd_delta32 chunk table does not match the payload")
    src = memoryview(data)
    out = np.empty(raw_byte_length, dtype=np.uint8)

    def one(index: int, in_offset: int, size: int) -> None:
        out_offset = index * chunk_bytes
        n = min(chunk_bytes, raw_byte_length - out_offset)
        raw = _zstd.ZstdDecompressor().decompress(
            src[in_offset : in_offset + size], max_output_size=n
        )
        if len(raw) != n:
            raise ValueError("zstd_delta32 chunk decoded to the wrong length")
        words = n // 4
        if words:
            deltas = np.frombuffer(raw, dtype="<u4", count=words)
            np.cumsum(
                deltas,
                dtype=np.uint32,
                out=out[out_offset : out_offset + 4 * words].view("<u4"),
            )
        if n > 4 * words:
            out[out_offset + 4 * words : out_offset + n] = np.frombuffer(
                raw, dtype=np.uint8, offset=4 * words
            )

    tasks = []
    in_offset = 0
    for index, size in enumerate(sizes):
        tasks.append((index, in_offset, size))
        in_offset += size
    if len(tasks) == 1:
        one(*tasks[0])
    else:
        for future in [_pool().submit(one, *task) for task in tasks]:
            future.result()
    return memoryview(out).toreadonly()


def encode_zstd_delta32(
    raw: bytes, chunk_bytes: int = 4 * 1024 * 1024
) -> tuple[bytes, list[int]]:
    """Reference encoder (tests only; the server encodes in C++)."""

    if _zstd is None:
        raise RuntimeError("zstandard is required")
    parts, sizes = [], []
    for start in range(0, len(raw), chunk_bytes):
        chunk = raw[start : start + chunk_bytes]
        words = len(chunk) // 4
        w = np.frombuffer(chunk, dtype="<u4", count=words)
        d = w.copy()
        d[1:] -= w[:-1]
        blob = _zstd.ZstdCompressor(level=1).compress(d.tobytes() + chunk[4 * words :])
        parts.append(blob)
        sizes.append(len(blob))
    return b"".join(parts), sizes
