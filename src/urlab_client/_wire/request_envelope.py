"""Typed protocol-2 request envelopes and canonical request digests.

This module deliberately does not pass command payloads through ``dict``-based
MessagePack helpers.  ``WireMap`` retains the decoded entry sequence until all
duplicate keys have been rejected, while ``bytes`` and integers keep their wire
semantics for operation validation and canonical hashing.
"""

from __future__ import annotations

import hashlib
import math
import struct
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

MAX_SIGNED_64 = (1 << 63) - 1
MIN_SIGNED_64 = -(1 << 63)


@dataclass(frozen=True, slots=True)
class WireLimits:
    max_input_bytes: int = 64 * 1024 * 1024
    max_depth: int = 64
    max_container_items: int = 65_536
    max_output_bytes: int = 64 * 1024 * 1024
    max_identifier_bytes: int = 256


DEFAULT_LIMITS = WireLimits()


class RequestEnvelopeError(ValueError):
    """A deterministic wire-validation failure."""

    def __init__(self, code: str, detail: str, byte_offset: int | None = None):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.byte_offset = byte_offset


@dataclass(frozen=True, slots=True)
class WireMap:
    entries: tuple[tuple[str, WireValue], ...]

    def __len__(self) -> int:
        return len(self.entries)

    def items(self) -> tuple[tuple[str, WireValue], ...]:
        return self.entries

    def get(self, key: str, default: WireValue | object = None) -> WireValue | object:
        for candidate, value in self.entries:
            if candidate == key:
                return value
        return default

    def __getitem__(self, key: str) -> WireValue:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value  # type: ignore[return-value]

    def to_builtin(self) -> dict[str, object]:
        return {key: _to_builtin(value) for key, value in self.entries}


WireValue: TypeAlias = (
    None | bool | int | float | str | bytes | tuple["WireValue", ...] | WireMap
)


@dataclass(frozen=True, slots=True)
class RequestEnvelope:
    protocol_version: int
    boot_id: str
    session_id: str
    request_id: int
    op: str
    body: WireMap


class ReplyKind(str, Enum):
    RESULT = "result"
    PENDING = "pending"
    ERROR = "error"


class Execution(str, Enum):
    REJECTED = "rejected"
    TERMINAL = "terminal"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ReplyError:
    code: str
    message: str
    execution: Execution


@dataclass(frozen=True, slots=True)
class ReplyEnvelope:
    protocol_version: int
    boot_id: str
    session_id: str
    request_id: int
    op: str
    kind: ReplyKind
    result: WireMap | None = None
    error: ReplyError | None = None


@dataclass(frozen=True, slots=True)
class ConnectReply:
    protocol_version: int
    instance_id: str
    boot_id: str
    session_id: str
    urlab_version: str
    command_endpoints: tuple[str, ...]
    services: tuple[str, ...]
    permissions: tuple[str, ...]
    data_offers: tuple[str, ...]
    data_negotiation: DataNegotiation
    limits: WireMap


@dataclass(frozen=True, slots=True)
class ConnectRequest:
    protocol_version: int = 2
    data_policy: str = "network"


@dataclass(frozen=True, slots=True)
class NetworkDataNegotiation:
    transfer: str = "network"


@dataclass(frozen=True, slots=True)
class ShmDataNegotiation:
    transfer: str
    region_id: str
    region_generation: int
    directory_path: str
    challenge_name: str
    challenge_byte_length: int
    expires_in_s: float


DataNegotiation: TypeAlias = NetworkDataNegotiation | ShmDataNegotiation


@dataclass(frozen=True, slots=True)
class DisconnectRequest:
    protocol_version: int
    boot_id: str
    session_id: str


@dataclass(frozen=True, slots=True)
class DisconnectReply:
    protocol_version: int
    boot_id: str
    session_id: str
    disconnected: bool


@dataclass(frozen=True, slots=True)
class ProtocolError:
    code: str
    message: str


_MISSING = object()


def _fail(code: str, detail: str, offset: int | None = None) -> RequestEnvelopeError:
    return RequestEnvelopeError(code, detail, offset)


def _validate_limits(limits: WireLimits) -> None:
    if any(
        value <= 0
        for value in (
            limits.max_input_bytes,
            limits.max_depth,
            limits.max_container_items,
            limits.max_output_bytes,
            limits.max_identifier_bytes,
        )
    ):
        raise _fail("invalid_value", "wire limits must all be positive")


class _Parser:
    def __init__(self, data: bytes, limits: WireLimits):
        self.data = memoryview(data)
        self.limits = limits
        self.offset = 0
        self.container_items = 0

    def _need(self, count: int) -> memoryview:
        end = self.offset + count
        if count < 0 or end > len(self.data):
            raise _fail("truncated", "MessagePack value is truncated", self.offset)
        value = self.data[self.offset:end]
        self.offset = end
        return value

    def _byte(self) -> int:
        return self._need(1)[0]

    def _uint(self, size: int) -> int:
        return int.from_bytes(self._need(size), "big", signed=False)

    def _int(self, size: int) -> int:
        return int.from_bytes(self._need(size), "big", signed=True)

    def _charge_container(self, count: int, depth: int) -> None:
        if depth > self.limits.max_depth:
            raise _fail("depth_limit", "MessagePack nesting depth exceeds the limit", self.offset)
        if count > self.limits.max_container_items:
            raise _fail("container_limit", "declared container exceeds the item limit", self.offset)
        remaining = self.limits.max_container_items - self.container_items
        if count > remaining:
            raise _fail("container_limit", "total container items exceed the limit", self.offset)
        self.container_items += count

    def _string(self, size: int) -> str:
        start = self.offset
        raw = bytes(self._need(size))
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise _fail("invalid_utf8", "string is not valid UTF-8", start + exc.start) from exc

    def _array(self, count: int, parent_depth: int) -> tuple[WireValue, ...]:
        depth = parent_depth + 1
        self._charge_container(count, depth)
        return tuple(self.parse(depth) for _ in range(count))

    def _map(self, count: int, parent_depth: int) -> WireMap:
        depth = parent_depth + 1
        self._charge_container(count, depth)
        entries: list[tuple[str, WireValue]] = []
        seen: set[str] = set()
        for _ in range(count):
            key_offset = self.offset
            key = self.parse(depth)
            if not isinstance(key, str):
                raise _fail(
                    "non_string_map_key", "MessagePack map keys must be strings", key_offset
                )
            if key in seen:
                raise _fail("duplicate_key", f"duplicate map key {key!r}", key_offset)
            seen.add(key)
            entries.append((key, self.parse(depth)))
        return WireMap(tuple(entries))

    def parse(self, parent_depth: int = 0) -> WireValue:
        tag_offset = self.offset
        tag = self._byte()

        if tag <= 0x7F:
            return tag
        if tag >= 0xE0:
            return tag - 0x100
        if 0xA0 <= tag <= 0xBF:
            return self._string(tag & 0x1F)
        if 0x90 <= tag <= 0x9F:
            return self._array(tag & 0x0F, parent_depth)
        if 0x80 <= tag <= 0x8F:
            return self._map(tag & 0x0F, parent_depth)
        if tag == 0xC0:
            return None
        if tag == 0xC2:
            return False
        if tag == 0xC3:
            return True
        if tag == 0xCA:
            value = struct.unpack(">f", self._need(4))[0]
            if not math.isfinite(value):
                raise _fail("non_finite_float", "floating-point values must be finite", tag_offset)
            return float(value)
        if tag == 0xCB:
            value = struct.unpack(">d", self._need(8))[0]
            if not math.isfinite(value):
                raise _fail("non_finite_float", "floating-point values must be finite", tag_offset)
            return value
        if tag == 0xCC:
            return self._uint(1)
        if tag == 0xCD:
            return self._uint(2)
        if tag == 0xCE:
            return self._uint(4)
        if tag == 0xCF:
            value = self._uint(8)
            if value > MAX_SIGNED_64:
                raise _fail(
                    "integer_out_of_range",
                    "integer is outside signed 64-bit range",
                    tag_offset,
                )
            return value
        if tag == 0xD0:
            return self._int(1)
        if tag == 0xD1:
            return self._int(2)
        if tag == 0xD2:
            return self._int(4)
        if tag == 0xD3:
            return self._int(8)
        if tag == 0xC4:
            return bytes(self._need(self._uint(1)))
        if tag == 0xC5:
            return bytes(self._need(self._uint(2)))
        if tag == 0xC6:
            return bytes(self._need(self._uint(4)))
        if tag == 0xD9:
            return self._string(self._uint(1))
        if tag == 0xDA:
            return self._string(self._uint(2))
        if tag == 0xDB:
            return self._string(self._uint(4))
        if tag == 0xDC:
            return self._array(self._uint(2), parent_depth)
        if tag == 0xDD:
            return self._array(self._uint(4), parent_depth)
        if tag == 0xDE:
            return self._map(self._uint(2), parent_depth)
        if tag == 0xDF:
            return self._map(self._uint(4), parent_depth)
        if tag == 0xC1:
            raise _fail("invalid_msgpack", "reserved MessagePack tag 0xc1", tag_offset)
        raise _fail("unsupported_type", f"unsupported MessagePack tag 0x{tag:02x}", tag_offset)


def _identifier(value: WireValue, field: str, limits: WireLimits) -> str:
    if not isinstance(value, str):
        raise _fail("envelope_field_type", f"{field} must be a string")
    if len(value) > limits.max_identifier_bytes:
        raise _fail(
            "envelope_field_value",
            f"{field} must contain 1..{limits.max_identifier_bytes} UTF-8 bytes",
        )
    try:
        raw = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise _fail("invalid_utf8", f"{field} is not valid Unicode") from exc
    if not raw or len(raw) > limits.max_identifier_bytes:
        raise _fail(
            "envelope_field_value",
            f"{field} must contain 1..{limits.max_identifier_bytes} UTF-8 bytes",
        )
    # Fast path: printable ASCII cannot contain Cc characters.
    if value.isascii() and value.isprintable():
        return value
    if any(unicodedata.category(character) == "Cc" for character in value):
        raise _fail("envelope_field_value", f"{field} must not contain control characters")
    return value


def decode_value(
    data: bytes | bytearray | memoryview,
    limits: WireLimits = DEFAULT_LIMITS,
) -> WireValue:
    """Decode one complete bounded MessagePack value into the owned wire tree."""

    _validate_limits(limits)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise _fail("invalid_msgpack", "input must be bytes-like")
    input_size = data.nbytes if isinstance(data, memoryview) else len(data)
    if input_size > limits.max_input_bytes:
        raise _fail("input_too_large", "input exceeds the byte limit", 0)
    try:
        packed = bytes(data)
    except (TypeError, ValueError) as exc:
        raise _fail("invalid_msgpack", "input must be contiguous bytes-like data") from exc
    if not packed:
        raise _fail("truncated", "input is empty", 0)
    parser = _Parser(packed, limits)
    root = parser.parse()
    if parser.offset != len(packed):
        raise _fail("trailing_data", "input contains a trailing MessagePack object", parser.offset)
    return root


def decode_request(
    data: bytes | bytearray | memoryview,
    limits: WireLimits = DEFAULT_LIMITS,
) -> RequestEnvelope:
    root = decode_value(data, limits)
    if not isinstance(root, WireMap):
        raise _fail("envelope_field_type", "request envelope must be a map")

    expected = {"protocol_version", "boot_id", "session_id", "request_id", "op", "body"}
    actual = {key for key, _ in root.entries}
    if actual != expected or len(root.entries) != len(expected):
        raise _fail("envelope_keys", "request envelope keys must exactly match protocol version 2")

    protocol_version = root["protocol_version"]
    if type(protocol_version) is not int:
        raise _fail("envelope_field_type", "protocol_version must be an integer")
    if protocol_version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")

    request_id = root["request_id"]
    if type(request_id) is not int:
        raise _fail("envelope_field_type", "request_id must be an integer")
    if request_id < 1 or request_id > MAX_SIGNED_64:
        raise _fail("envelope_field_value", "request_id must be in 1..INT64_MAX")

    body = root["body"]
    if not isinstance(body, WireMap):
        raise _fail("envelope_field_type", "body must be a map")

    return RequestEnvelope(
        protocol_version=protocol_version,
        boot_id=_identifier(root["boot_id"], "boot_id", limits),
        session_id=_identifier(root["session_id"], "session_id", limits),
        request_id=request_id,
        op=_identifier(root["op"], "op", limits),
        body=body,
    )


class _Normalizer:
    def __init__(self, limits: WireLimits):
        self.limits = limits
        self.container_items = 0

    def _container(self, count: int, depth: int) -> None:
        if depth > self.limits.max_depth:
            raise _fail("depth_limit", "value nesting depth exceeds the limit")
        if count > self.limits.max_container_items:
            raise _fail("container_limit", "container exceeds the item limit")
        if count > self.limits.max_container_items - self.container_items:
            raise _fail("container_limit", "container items exceed the total limit")
        self.container_items += count

    def normalize(self, value: object, parent_depth: int = 0) -> WireValue:
        if value is None or type(value) is bool:
            return value
        if type(value) is int:
            if value < MIN_SIGNED_64 or value > MAX_SIGNED_64:
                raise _fail("integer_out_of_range", "integer is outside signed 64-bit range")
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise _fail("non_finite_float", "floating-point values must be finite")
            return value
        if isinstance(value, str):
            if len(value) > self.limits.max_output_bytes:
                raise _fail("output_too_large", "string exceeds the canonical output limit")
            try:
                encoded = value.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise _fail("invalid_utf8", "string is not valid Unicode") from exc
            if len(encoded) > self.limits.max_output_bytes:
                raise _fail("output_too_large", "string exceeds the canonical output limit")
            return value
        if isinstance(value, (bytes, bytearray, memoryview)):
            byte_count = value.nbytes if isinstance(value, memoryview) else len(value)
            if byte_count > self.limits.max_output_bytes:
                raise _fail("output_too_large", "binary value exceeds the canonical output limit")
            return bytes(value)
        if isinstance(value, WireMap):
            depth = parent_depth + 1
            self._container(len(value.entries), depth)
            return WireMap(
                tuple((key, self.normalize(item, depth)) for key, item in value.entries)
            )
        if isinstance(value, Mapping):
            depth = parent_depth + 1
            self._container(len(value), depth)
            entries: list[tuple[str, WireValue]] = []
            for key, item in value.items():
                if not isinstance(key, str):
                    raise _fail("non_string_map_key", "map keys must be strings")
                entries.append((key, self.normalize(item, depth)))
            return WireMap(tuple(entries))
        if isinstance(value, Sequence):
            depth = parent_depth + 1
            self._container(len(value), depth)
            return tuple(self.normalize(item, depth) for item in value)
        raise _fail("unsupported_type", f"unsupported canonical value type {type(value).__name__}")


def normalize_value(value: object, limits: WireLimits = DEFAULT_LIMITS) -> WireValue:
    """Copy common Python values into a bounded immutable wire tree."""

    _validate_limits(limits)
    return _Normalizer(limits).normalize(value)


class _MsgpackEncoder:
    """Bounded ordinary MessagePack encoder for the owned wire type domain."""

    def __init__(self, limits: WireLimits):
        self.limits = limits
        self.container_items = 0
        self.output = bytearray()

    def _append(self, value: bytes) -> None:
        if len(value) > self.limits.max_output_bytes - len(self.output):
            raise _fail("output_too_large", "MessagePack value exceeds the output byte limit")
        self.output.extend(value)

    def _container(self, count: int, depth: int) -> None:
        if depth > self.limits.max_depth:
            raise _fail("depth_limit", "value nesting depth exceeds the limit")
        if count > self.limits.max_container_items - self.container_items:
            raise _fail("container_limit", "container items exceed the total limit")
        self.container_items += count

    def _string_bytes(self, value: str) -> bytes:
        if len(value) > self.limits.max_output_bytes:
            raise _fail("output_too_large", "string exceeds the output byte limit")
        try:
            raw = value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise _fail("invalid_utf8", "string is not valid Unicode") from exc
        if len(raw) > self.limits.max_output_bytes:
            raise _fail("output_too_large", "string exceeds the output byte limit")
        return raw

    def _length_header(self, size: int, fix_base: int, fix_max: int, tags: tuple[int, ...]) -> bytes:
        if size <= fix_max:
            return bytes((fix_base | size,))
        if size <= 0xFF and len(tags) == 3:
            return bytes((tags[0], size))
        if size <= 0xFFFF:
            return bytes((tags[-2],)) + size.to_bytes(2, "big")
        if size <= 0xFFFFFFFF:
            return bytes((tags[-1],)) + size.to_bytes(4, "big")
        raise _fail("output_too_large", "value length exceeds MessagePack limits")

    def encode(self, value: WireValue, parent_depth: int = 0) -> None:
        if value is None:
            self._append(b"\xc0")
        elif type(value) is bool:
            self._append(b"\xc3" if value else b"\xc2")
        elif type(value) is int:
            if value < MIN_SIGNED_64 or value > MAX_SIGNED_64:
                raise _fail("integer_out_of_range", "integer is outside signed 64-bit range")
            if 0 <= value <= 0x7F:
                self._append(bytes((value,)))
            elif -32 <= value < 0:
                self._append(bytes((value & 0xFF,)))
            elif value >= 0:
                if value <= 0xFF:
                    self._append(b"\xcc" + value.to_bytes(1, "big"))
                elif value <= 0xFFFF:
                    self._append(b"\xcd" + value.to_bytes(2, "big"))
                elif value <= 0xFFFFFFFF:
                    self._append(b"\xce" + value.to_bytes(4, "big"))
                else:
                    self._append(b"\xcf" + value.to_bytes(8, "big"))
            elif value >= -0x80:
                self._append(b"\xd0" + value.to_bytes(1, "big", signed=True))
            elif value >= -0x8000:
                self._append(b"\xd1" + value.to_bytes(2, "big", signed=True))
            elif value >= -0x80000000:
                self._append(b"\xd2" + value.to_bytes(4, "big", signed=True))
            else:
                self._append(b"\xd3" + value.to_bytes(8, "big", signed=True))
        elif type(value) is float:
            if not math.isfinite(value):
                raise _fail("non_finite_float", "floating-point values must be finite")
            self._append(b"\xcb" + struct.pack(">d", value))
        elif isinstance(value, str):
            raw = self._string_bytes(value)
            self._append(self._length_header(len(raw), 0xA0, 31, (0xD9, 0xDA, 0xDB)) + raw)
        elif isinstance(value, bytes):
            size = len(value)
            if size <= 0xFF:
                header = b"\xc4" + size.to_bytes(1, "big")
            elif size <= 0xFFFF:
                header = b"\xc5" + size.to_bytes(2, "big")
            elif size <= 0xFFFFFFFF:
                header = b"\xc6" + size.to_bytes(4, "big")
            else:
                raise _fail("output_too_large", "binary length exceeds MessagePack limits")
            self._append(header + value)
        elif isinstance(value, tuple):
            depth = parent_depth + 1
            self._container(len(value), depth)
            self._append(self._length_header(len(value), 0x90, 15, (0xDC, 0xDD)))
            for item in value:
                self.encode(item, depth)
        elif isinstance(value, WireMap):
            depth = parent_depth + 1
            self._container(len(value.entries), depth)
            self._append(self._length_header(len(value.entries), 0x80, 15, (0xDE, 0xDF)))
            seen: set[bytes] = set()
            for key, item in value.entries:
                if not isinstance(key, str):
                    raise _fail("non_string_map_key", "map keys must be strings")
                raw = self._string_bytes(key)
                if raw in seen:
                    raise _fail("duplicate_key", f"duplicate map key {key!r}")
                seen.add(raw)
                self._append(self._length_header(len(raw), 0xA0, 31, (0xD9, 0xDA, 0xDB)) + raw)
                self.encode(item, depth)
        else:
            raise _fail("unsupported_type", f"unsupported wire value type {type(value).__name__}")


def encode_value(value: object, limits: WireLimits = DEFAULT_LIMITS) -> bytes:
    """Normalize and encode one complete bounded MessagePack value."""

    _validate_limits(limits)
    normalized = normalize_value(value, limits)
    encoder = _MsgpackEncoder(limits)
    encoder.encode(normalized)
    return bytes(encoder.output)


def encode_request(envelope: RequestEnvelope, limits: WireLimits = DEFAULT_LIMITS) -> bytes:
    if type(envelope.protocol_version) is not int or envelope.protocol_version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    if type(envelope.request_id) is not int or not 1 <= envelope.request_id <= MAX_SIGNED_64:
        raise _fail("envelope_field_value", "request_id must be in 1..INT64_MAX")
    boot_id = _identifier(envelope.boot_id, "boot_id", limits)
    session_id = _identifier(envelope.session_id, "session_id", limits)
    op = _identifier(envelope.op, "op", limits)
    body = normalize_value(envelope.body, limits)
    if not isinstance(body, WireMap):
        raise _fail("envelope_field_type", "body must be a map")
    return encode_value(
        WireMap(
            (
                ("protocol_version", 2),
                ("boot_id", boot_id),
                ("session_id", session_id),
                ("request_id", envelope.request_id),
                ("op", op),
                ("body", body),
            )
        ),
        limits,
    )


def _exact_map(value: WireValue, expected: set[str], label: str) -> WireMap:
    if not isinstance(value, WireMap):
        raise _fail("envelope_field_type", f"{label} must be a map")
    actual = {key for key, _ in value.entries}
    if len(value.entries) != len(expected) or actual != expected:
        raise _fail("envelope_keys", f"{label} has unexpected keys")
    return value


def _integer(value: WireValue, field: str, *, positive: bool = False) -> int:
    if type(value) is not int:
        raise _fail("envelope_field_type", f"{field} must be an integer")
    if positive and value < 1:
        raise _fail("envelope_field_value", f"{field} must be positive")
    return value


def _string_array(value: WireValue, field: str) -> tuple[str, ...]:
    if not isinstance(value, tuple) or any(not isinstance(item, str) for item in value):
        raise _fail("envelope_field_type", f"{field} must be an array of strings")
    return value


def encode_connect_request(
    request: ConnectRequest = ConnectRequest(), limits: WireLimits = DEFAULT_LIMITS
) -> bytes:
    if type(request.protocol_version) is not int or request.protocol_version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    if request.data_policy not in {"network", "auto", "shm"}:
        raise _fail("envelope_field_value", "data_policy has an unknown value")
    return encode_value(
        WireMap(
            (
                ("op", "connect"),
                ("protocol_version", 2),
                ("data_policy", request.data_policy),
            )
        ),
        limits,
    )


def decode_connect_request(
    data: bytes | bytearray | memoryview, limits: WireLimits = DEFAULT_LIMITS
) -> ConnectRequest:
    root = _exact_map(
        decode_value(data, limits),
        {"op", "protocol_version", "data_policy"},
        "connect request",
    )
    if root["op"] != "connect":
        raise _fail("envelope_field_value", "connect request op must equal 'connect'")
    version = _integer(root["protocol_version"], "protocol_version")
    if version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    data_policy = root["data_policy"]
    if not isinstance(data_policy, str) or data_policy not in {"network", "auto", "shm"}:
        raise _fail("envelope_field_value", "data_policy has an unknown value")
    return ConnectRequest(version, data_policy)


def _encode_data_negotiation(value: DataNegotiation, limits: WireLimits) -> WireMap:
    if isinstance(value, NetworkDataNegotiation):
        if value.transfer != "network":
            raise _fail("envelope_field_value", "network negotiation transfer must be 'network'")
        return WireMap((("transfer", "network"),))
    if not isinstance(value, ShmDataNegotiation) or value.transfer != "shm":
        raise _fail("envelope_field_value", "data_negotiation has an unknown transfer")
    if (
        type(value.region_generation) is not int
        or not 1 <= value.region_generation <= MAX_SIGNED_64
    ):
        raise _fail("envelope_field_value", "region_generation must be positive")
    if (
        type(value.challenge_byte_length) is not int
        or not 1 <= value.challenge_byte_length <= MAX_SIGNED_64
    ):
        raise _fail("envelope_field_value", "challenge_byte_length must be positive")
    if (
        type(value.expires_in_s) is not float
        or not math.isfinite(value.expires_in_s)
        or value.expires_in_s <= 0
    ):
        raise _fail("envelope_field_type", "expires_in_s must be a finite float")
    return WireMap(
        (
            ("transfer", "shm"),
            ("region_id", _identifier(value.region_id, "region_id", limits)),
            ("region_generation", value.region_generation),
            ("directory_path", value.directory_path),
            ("challenge_name", _identifier(value.challenge_name, "challenge_name", limits)),
            ("challenge_byte_length", value.challenge_byte_length),
            ("expires_in_s", value.expires_in_s),
        )
    )


def _decode_data_negotiation(value: WireValue, limits: WireLimits) -> DataNegotiation:
    if not isinstance(value, WireMap):
        raise _fail("envelope_field_type", "data_negotiation must be a map")
    transfer = value.get("transfer")
    if transfer == "network":
        _exact_map(value, {"transfer"}, "network data_negotiation")
        return NetworkDataNegotiation()
    if transfer != "shm":
        raise _fail("envelope_field_value", "data_negotiation has an unknown transfer")
    fields = _exact_map(
        value,
        {
            "transfer", "region_id", "region_generation", "directory_path",
            "challenge_name", "challenge_byte_length", "expires_in_s",
        },
        "shm data_negotiation",
    )
    directory_path = fields["directory_path"]
    expires = fields["expires_in_s"]
    if not isinstance(directory_path, str) or not directory_path:
        raise _fail("envelope_field_type", "directory_path must be a non-empty string")
    if type(expires) is not float or not math.isfinite(expires) or expires <= 0:
        raise _fail("envelope_field_type", "expires_in_s must be a positive finite float")
    generation = _integer(fields["region_generation"], "region_generation", positive=True)
    challenge_length = _integer(
        fields["challenge_byte_length"], "challenge_byte_length", positive=True
    )
    if generation > MAX_SIGNED_64 or challenge_length > MAX_SIGNED_64:
        raise _fail("envelope_field_value", "shm negotiation integer exceeds signed 64-bit")
    return ShmDataNegotiation(
        transfer="shm",
        region_id=_identifier(fields["region_id"], "region_id", limits),
        region_generation=generation,
        directory_path=directory_path,
        challenge_name=_identifier(fields["challenge_name"], "challenge_name", limits),
        challenge_byte_length=challenge_length,
        expires_in_s=expires,
    )


def encode_connect_reply(reply: ConnectReply, limits: WireLimits = DEFAULT_LIMITS) -> bytes:
    if type(reply.protocol_version) is not int or reply.protocol_version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    fields: list[tuple[str, WireValue]] = [
        ("op", "connect_ok"),
        ("protocol_version", 2),
        ("instance_id", _identifier(reply.instance_id, "instance_id", limits)),
        ("boot_id", _identifier(reply.boot_id, "boot_id", limits)),
        ("session_id", _identifier(reply.session_id, "session_id", limits)),
        ("urlab_version", _identifier(reply.urlab_version, "urlab_version", limits)),
        ("command_endpoints", tuple(reply.command_endpoints)),
        ("services", tuple(reply.services)),
        ("permissions", tuple(reply.permissions)),
        ("data_offers", tuple(reply.data_offers)),
        ("data_negotiation", _encode_data_negotiation(reply.data_negotiation, limits)),
        ("limits", reply.limits),
    ]
    return encode_value(WireMap(tuple(fields)), limits)


def decode_connect_reply(
    data: bytes | bytearray | memoryview, limits: WireLimits = DEFAULT_LIMITS
) -> ConnectReply:
    keys = {
        "op", "protocol_version", "instance_id", "boot_id", "session_id",
        "urlab_version", "command_endpoints", "services", "permissions",
        "data_offers", "data_negotiation", "limits",
    }
    root = _exact_map(decode_value(data, limits), keys, "connect reply")
    if root["op"] != "connect_ok":
        raise _fail("envelope_field_value", "connect reply op must equal 'connect_ok'")
    version = _integer(root["protocol_version"], "protocol_version")
    if version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    limits_value = root["limits"]
    if not isinstance(limits_value, WireMap):
        raise _fail("envelope_field_type", "limits must be a map")
    return ConnectReply(
        protocol_version=version,
        instance_id=_identifier(root["instance_id"], "instance_id", limits),
        boot_id=_identifier(root["boot_id"], "boot_id", limits),
        session_id=_identifier(root["session_id"], "session_id", limits),
        urlab_version=_identifier(root["urlab_version"], "urlab_version", limits),
        command_endpoints=_string_array(root["command_endpoints"], "command_endpoints"),
        services=_string_array(root["services"], "services"),
        permissions=_string_array(root["permissions"], "permissions"),
        data_offers=_string_array(root["data_offers"], "data_offers"),
        data_negotiation=_decode_data_negotiation(root["data_negotiation"], limits),
        limits=limits_value,
    )


def encode_disconnect_request(
    request: DisconnectRequest, limits: WireLimits = DEFAULT_LIMITS
) -> bytes:
    if type(request.protocol_version) is not int or request.protocol_version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    return encode_value(
        WireMap(
            (
                ("op", "disconnect"),
                ("protocol_version", 2),
                ("boot_id", _identifier(request.boot_id, "boot_id", limits)),
                ("session_id", _identifier(request.session_id, "session_id", limits)),
            )
        ),
        limits,
    )


def decode_disconnect_request(
    data: bytes | bytearray | memoryview, limits: WireLimits = DEFAULT_LIMITS
) -> DisconnectRequest:
    root = _exact_map(
        decode_value(data, limits),
        {"op", "protocol_version", "boot_id", "session_id"},
        "disconnect request",
    )
    if root["op"] != "disconnect":
        raise _fail("envelope_field_value", "disconnect request op must equal 'disconnect'")
    version = _integer(root["protocol_version"], "protocol_version")
    if version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    return DisconnectRequest(
        version,
        _identifier(root["boot_id"], "boot_id", limits),
        _identifier(root["session_id"], "session_id", limits),
    )


def encode_disconnect_reply(
    reply: DisconnectReply, limits: WireLimits = DEFAULT_LIMITS
) -> bytes:
    if type(reply.protocol_version) is not int or reply.protocol_version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    if reply.disconnected is not True:
        raise _fail("envelope_field_value", "disconnected must equal true")
    return encode_value(
        WireMap(
            (
                ("op", "disconnect_ok"),
                ("protocol_version", 2),
                ("boot_id", _identifier(reply.boot_id, "boot_id", limits)),
                ("session_id", _identifier(reply.session_id, "session_id", limits)),
                ("disconnected", True),
            )
        ),
        limits,
    )


def decode_disconnect_reply(
    data: bytes | bytearray | memoryview, limits: WireLimits = DEFAULT_LIMITS
) -> DisconnectReply:
    root = _exact_map(
        decode_value(data, limits),
        {"op", "protocol_version", "boot_id", "session_id", "disconnected"},
        "disconnect reply",
    )
    if root["op"] != "disconnect_ok":
        raise _fail("envelope_field_value", "disconnect reply op must equal 'disconnect_ok'")
    version = _integer(root["protocol_version"], "protocol_version")
    if version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    if root["disconnected"] is not True:
        raise _fail("envelope_field_value", "disconnected must equal true")
    return DisconnectReply(
        version,
        _identifier(root["boot_id"], "boot_id", limits),
        _identifier(root["session_id"], "session_id", limits),
        True,
    )


def encode_protocol_error(error: ProtocolError, limits: WireLimits = DEFAULT_LIMITS) -> bytes:
    code = _identifier(error.code, "code", limits)
    if not isinstance(error.message, str) or not error.message:
        raise _fail("envelope_field_value", "message must be a non-empty string")
    return encode_value(WireMap((("op", "error"), ("code", code), ("message", error.message))), limits)


def decode_protocol_error(
    data: bytes | bytearray | memoryview, limits: WireLimits = DEFAULT_LIMITS
) -> ProtocolError:
    root = _exact_map(decode_value(data, limits), {"op", "code", "message"}, "protocol error")
    if root["op"] != "error":
        raise _fail("envelope_field_value", "protocol error op must equal 'error'")
    message = root["message"]
    if not isinstance(message, str) or not message:
        raise _fail("envelope_field_value", "message must be a non-empty string")
    return ProtocolError(_identifier(root["code"], "code", limits), message)


def _routing_fields(envelope: ReplyEnvelope, limits: WireLimits) -> tuple[tuple[str, WireValue], ...]:
    if type(envelope.protocol_version) is not int or envelope.protocol_version != 2:
        raise _fail("envelope_field_value", "protocol_version must equal 2")
    if type(envelope.request_id) is not int or not 1 <= envelope.request_id <= MAX_SIGNED_64:
        raise _fail("envelope_field_value", "request_id must be in 1..INT64_MAX")
    return (
        ("protocol_version", 2),
        ("boot_id", _identifier(envelope.boot_id, "boot_id", limits)),
        ("session_id", _identifier(envelope.session_id, "session_id", limits)),
        ("request_id", envelope.request_id),
        ("op", _identifier(envelope.op, "op", limits)),
    )


def encode_reply(envelope: ReplyEnvelope, limits: WireLimits = DEFAULT_LIMITS) -> bytes:
    fields = list(_routing_fields(envelope, limits))
    if envelope.kind is ReplyKind.RESULT:
        result = normalize_value(envelope.result, limits)
        if not isinstance(result, WireMap) or envelope.error is not None:
            raise _fail("envelope_field_type", "result outcome must contain exactly one result map")
        fields.append(("result", result))
    elif envelope.kind is ReplyKind.PENDING:
        if envelope.result is not None or envelope.error is not None:
            raise _fail("envelope_field_value", "pending outcome cannot carry result or error")
        fields.append(("pending", WireMap(())))
    elif envelope.kind is ReplyKind.ERROR:
        if envelope.result is not None or envelope.error is None:
            raise _fail("envelope_field_value", "error outcome must contain exactly one error")
        error = envelope.error
        if not isinstance(error.message, str) or not error.message:
            raise _fail("envelope_field_value", "error message must be a non-empty string")
        fields.append(
            (
                "error",
                WireMap(
                    (
                        ("code", _identifier(error.code, "code", limits)),
                        ("message", error.message),
                        ("execution", error.execution.value),
                    )
                ),
            )
        )
    else:
        raise _fail("envelope_field_value", "unknown reply outcome")
    return encode_value(WireMap(tuple(fields)), limits)


def decode_reply(
    data: bytes | bytearray | memoryview, limits: WireLimits = DEFAULT_LIMITS
) -> ReplyEnvelope:
    root = decode_value(data, limits)
    if not isinstance(root, WireMap):
        raise _fail("envelope_field_type", "reply envelope must be a map")
    routing = {"protocol_version", "boot_id", "session_id", "request_id", "op"}
    actual = {key for key, _ in root.entries}
    outcomes = actual.intersection({"result", "pending", "error"})
    if len(root.entries) != 6 or len(outcomes) != 1 or actual != routing | outcomes:
        raise _fail("envelope_keys", "reply must contain routing fields and exactly one outcome")
    version = _integer(root["protocol_version"], "protocol_version")
    request_id = _integer(root["request_id"], "request_id", positive=True)
    if version != 2 or request_id > MAX_SIGNED_64:
        raise _fail("envelope_field_value", "reply routing integer is outside protocol 2")
    common = {
        "protocol_version": version,
        "boot_id": _identifier(root["boot_id"], "boot_id", limits),
        "session_id": _identifier(root["session_id"], "session_id", limits),
        "request_id": request_id,
        "op": _identifier(root["op"], "op", limits),
    }
    outcome = next(iter(outcomes))
    if outcome == "result":
        result = root["result"]
        if not isinstance(result, WireMap):
            raise _fail("envelope_field_type", "result must be a map")
        return ReplyEnvelope(**common, kind=ReplyKind.RESULT, result=result)
    if outcome == "pending":
        pending = root["pending"]
        if not isinstance(pending, WireMap) or pending.entries:
            raise _fail("envelope_field_value", "pending must be an empty map")
        return ReplyEnvelope(**common, kind=ReplyKind.PENDING)
    error = _exact_map(root["error"], {"code", "message", "execution"}, "reply error")
    message = error["message"]
    execution = error["execution"]
    if not isinstance(message, str) or not message:
        raise _fail("envelope_field_value", "error message must be a non-empty string")
    if not isinstance(execution, str):
        raise _fail("envelope_field_type", "error execution must be a string")
    try:
        execution_value = Execution(execution)
    except ValueError as exc:
        raise _fail("envelope_field_value", "error execution has an unknown value") from exc
    return ReplyEnvelope(
        **common,
        kind=ReplyKind.ERROR,
        error=ReplyError(_identifier(error["code"], "code", limits), message, execution_value),
    )


class _CanonicalEncoder:
    def __init__(self, limits: WireLimits):
        self.limits = limits
        self.container_items = 0
        self.output = bytearray()

    def _append(self, data: bytes) -> None:
        if len(data) > self.limits.max_output_bytes - len(self.output):
            raise _fail("output_too_large", "canonical request exceeds the output byte limit")
        self.output.extend(data)

    def _container(self, count: int, depth: int) -> None:
        if depth > self.limits.max_depth:
            raise _fail("depth_limit", "canonical value nesting depth exceeds the limit")
        if count > self.limits.max_container_items:
            raise _fail("container_limit", "canonical container exceeds the item limit")
        if count > self.limits.max_container_items - self.container_items:
            raise _fail("container_limit", "canonical container items exceed the total limit")
        self.container_items += count

    def encode(self, value: WireValue, parent_depth: int = 0) -> None:
        if value is None:
            self._append(b"\x00")
        elif type(value) is bool:
            self._append(b"\x02" if value else b"\x01")
        elif type(value) is int:
            if value < MIN_SIGNED_64 or value > MAX_SIGNED_64:
                raise _fail("integer_out_of_range", "integer is outside signed 64-bit range")
            self._append(b"\x03" + value.to_bytes(8, "big", signed=True))
        elif type(value) is float:
            if not math.isfinite(value):
                raise _fail("non_finite_float", "floating-point values must be finite")
            normalized = 0.0 if value == 0.0 else value
            self._append(b"\x04" + struct.pack(">d", normalized))
        elif isinstance(value, str):
            if len(value) > self.limits.max_output_bytes:
                raise _fail("output_too_large", "string exceeds the canonical output limit")
            try:
                raw = value.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise _fail("invalid_utf8", "string is not valid Unicode") from exc
            self._append(b"\x05" + len(raw).to_bytes(8, "big") + raw)
        elif isinstance(value, bytes):
            self._append(b"\x06" + len(value).to_bytes(8, "big") + value)
        elif isinstance(value, tuple):
            depth = parent_depth + 1
            self._container(len(value), depth)
            self._append(b"\x07" + len(value).to_bytes(8, "big"))
            for item in value:
                self.encode(item, depth)
        elif isinstance(value, WireMap):
            depth = parent_depth + 1
            self._container(len(value.entries), depth)
            encoded_entries: list[tuple[bytes, WireValue]] = []
            seen: set[bytes] = set()
            for key, item in value.entries:
                if not isinstance(key, str):
                    raise _fail("non_string_map_key", "map keys must be strings")
                if len(key) > self.limits.max_output_bytes:
                    raise _fail("output_too_large", "map key exceeds the canonical output limit")
                try:
                    encoded_key = key.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise _fail("invalid_utf8", "map key is not valid Unicode") from exc
                if encoded_key in seen:
                    raise _fail("duplicate_key", f"duplicate map key {key!r}")
                seen.add(encoded_key)
                encoded_entries.append((encoded_key, item))
            encoded_entries.sort(key=lambda entry: entry[0])
            self._append(b"\x08" + len(encoded_entries).to_bytes(8, "big"))
            for encoded_key, item in encoded_entries:
                self._append(b"\x05" + len(encoded_key).to_bytes(8, "big") + encoded_key)
                self.encode(item, depth)
        else:
            raise _fail(
                "unsupported_type",
                f"unsupported canonical value type {type(value).__name__}",
            )


def canonical_request_bytes(
    op: str,
    body: WireMap | Mapping[str, object],
    limits: WireLimits = DEFAULT_LIMITS,
) -> bytes:
    op_value = _identifier(op, "op", limits)
    normalized_body = normalize_value(body, limits)
    if not isinstance(normalized_body, WireMap):
        raise _fail("envelope_field_type", "body must be a map")
    root = WireMap((("body", normalized_body), ("op", op_value)))
    encoder = _CanonicalEncoder(limits)
    encoder.encode(root)
    return bytes(encoder.output)


def canonical_request_digest(
    op: str,
    body: WireMap | Mapping[str, object],
    limits: WireLimits = DEFAULT_LIMITS,
) -> bytes:
    return hashlib.sha256(canonical_request_bytes(op, body, limits)).digest()


def canonical_request_hexdigest(
    op: str,
    body: WireMap | Mapping[str, object],
    limits: WireLimits = DEFAULT_LIMITS,
) -> str:
    return canonical_request_digest(op, body, limits).hex()


def _to_builtin(value: WireValue) -> object:
    if isinstance(value, WireMap):
        return value.to_builtin()
    if isinstance(value, tuple):
        return [_to_builtin(item) for item in value]
    return value
