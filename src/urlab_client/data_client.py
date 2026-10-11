"""Explicit session-scoped immutable payload transfer over protocol 2."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, TypeAlias

from ._exact_shm import ExactShmRegionAccess
from ._wire.request_envelope import decode_request
from .connection import Connection, PendingResult, RequestTicket


_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_PAYLOAD_OPS = frozenset(
    {
        "payload_begin",
        "payload_write",
        "payload_commit",
        "payload_read",
        "payload_ack",
        "payload_release",
    }
)


@dataclass(frozen=True, slots=True)
class PayloadLimits:
    """The live payload-store deployment limits advertised at connect time."""

    max_blob_bytes: int
    max_chunk_bytes: int
    max_chunks_per_blob: int
    max_session_bytes: int
    max_global_bytes: int
    max_blob_count: int
    max_session_blob_count: int
    max_session_physical_object_count: int
    max_active_sessions: int
    staging_ttl_s: float
    sealed_ttl_s: float
    expired_tombstone_ttl_s: float


@dataclass(frozen=True, slots=True)
class NetworkPayloadUpload:
    """One live staging allocation, bound to its originating Connection."""

    blob_id: str
    byte_length: int
    sha256: str
    max_chunk_bytes: int
    expires_in_s: float
    _connection: Connection = field(repr=False, compare=False)
    _boot_id: str = field(repr=False, compare=False)
    _session_id: str = field(repr=False, compare=False)
    _expires_at_monotonic: float = field(repr=False, compare=False)

    @property
    def transfer(self) -> str:
        return "network"


@dataclass(frozen=True, slots=True)
class NetworkPayloadDescriptor:
    """An immutable sealed blob reference, including exact boot/session identity."""

    blob_id: str
    boot_id: str
    session_id: str
    byte_length: int
    sha256: str
    expires_in_s: float
    _connection: Connection = field(repr=False, compare=False)
    _expires_at_monotonic: float = field(repr=False, compare=False)

    @property
    def transfer(self) -> str:
        return "network"

    def to_wire(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "transfer": "network",
                "blob_id": self.blob_id,
                "boot_id": self.boot_id,
                "session_id": self.session_id,
                "byte_length": self.byte_length,
                "sha256": self.sha256,
                "expires_in_s": self.expires_in_s,
            }
        )


@dataclass(frozen=True, slots=True)
class ShmPayloadUpload:
    """One exact writable staging object in the Connection-owned SHM region."""

    blob_id: str
    region_id: str
    region_generation: int
    object_name: str
    byte_length: int
    sha256: str
    expires_in_s: float
    _connection: Connection = field(repr=False, compare=False)
    _boot_id: str = field(repr=False, compare=False)
    _session_id: str = field(repr=False, compare=False)
    _expires_at_monotonic: float = field(repr=False, compare=False)

    @property
    def transfer(self) -> str:
        return "shm"


@dataclass(frozen=True, slots=True)
class ShmPayloadDescriptor:
    """An immutable sealed object in the Connection-owned SHM region."""

    blob_id: str
    boot_id: str
    session_id: str
    byte_length: int
    sha256: str
    expires_in_s: float
    region_id: str
    region_generation: int
    object_name: str
    _connection: Connection = field(repr=False, compare=False)
    _expires_at_monotonic: float = field(repr=False, compare=False)

    @property
    def transfer(self) -> str:
        return "shm"

    def to_wire(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "transfer": "shm",
                "blob_id": self.blob_id,
                "boot_id": self.boot_id,
                "session_id": self.session_id,
                "byte_length": self.byte_length,
                "sha256": self.sha256,
                "expires_in_s": self.expires_in_s,
                "region_id": self.region_id,
                "region_generation": self.region_generation,
                "object_name": self.object_name,
            }
        )


PayloadUpload: TypeAlias = NetworkPayloadUpload | ShmPayloadUpload
PayloadDescriptor: TypeAlias = NetworkPayloadDescriptor | ShmPayloadDescriptor
PayloadHandle: TypeAlias = PayloadUpload | PayloadDescriptor
PayloadReply: TypeAlias = Mapping[str, Any] | bytes | PayloadUpload | PayloadDescriptor | PendingResult


class DataClient:
    """Passive composition over an established Connection's data service."""

    def __init__(self, connection: Connection) -> None:
        if connection.closed:
            raise RuntimeError("connection is closed")
        metadata = connection.metadata
        if "data" not in metadata.services:
            raise RuntimeError("Connection does not advertise the data service")
        selected_data = connection.selected_data
        if selected_data not in {"network", "shm"}:
            raise RuntimeError("Connection selected an unsupported payload transfer")

        self._connection = connection
        self._boot_id = metadata.boot_id
        self._session_id = metadata.session_id
        self._transfer = selected_data
        self._limits = _payload_limits(metadata.limits)
        self._shm_access = (
            connection._selected_shm_access() if selected_data == "shm" else None
        )
        self._uploads: dict[str, PayloadUpload] = {}

    @property
    def connection(self) -> Connection:
        return self._connection

    @property
    def transfer(self) -> str:
        """The backend selected once at construction."""

        return self._transfer

    @property
    def limits(self) -> PayloadLimits:
        return self._limits

    def begin(self, byte_length: int, sha256: str) -> PayloadUpload | PendingResult:
        length = _positive_int64(byte_length, "byte_length")
        if length > self._limits.max_blob_bytes:
            raise ValueError("byte_length exceeds the advertised payload blob limit")
        digest = _hash(sha256)
        ticket, reply = self._prepare_execute(
            "payload_begin",
            {"transfer": self._transfer, "byte_length": length, "sha256": digest},
        )
        return (
            reply
            if isinstance(reply, PendingResult)
            else self._begin_result(reply, length, digest, ticket)
        )

    def begin_bytes(self, data: bytes) -> PayloadUpload | PendingResult:
        """Declare immutable bytes without starting, waiting, or retrying later phases."""

        owned = _bytes(data, "data")
        if not owned:
            raise ValueError("data must be non-empty")
        return self.begin(len(owned), hashlib.sha256(owned).hexdigest())

    def write(
        self, upload: PayloadUpload, offset: int, data: bytes
    ) -> Mapping[str, Any] | PendingResult:
        blob_id = self._blob_id(upload)
        chunk = _bytes(data, "data")
        if not chunk:
            raise ValueError("data must be non-empty")
        upload_chunk_limit = (
            upload.max_chunk_bytes
            if isinstance(upload, NetworkPayloadUpload)
            else self._limits.max_chunk_bytes
        )
        if len(chunk) > min(upload_chunk_limit, self._limits.max_chunk_bytes):
            raise ValueError("data exceeds the advertised payload chunk limit")
        start = _nonnegative_int64(offset, "offset")
        if start > upload.byte_length or len(chunk) > upload.byte_length - start:
            raise ValueError("chunk range exceeds the upload declaration")
        if isinstance(upload, ShmPayloadUpload):
            assert self._shm_access is not None
            self._shm_access.write_staging(
                upload.object_name,
                upload.byte_length,
                start,
                chunk,
                upload._expires_at_monotonic,
            )
            return MappingProxyType(
                {"blob_id": blob_id, "offset": start, "byte_length": len(chunk)}
            )
        reply = self._rpc(
            "payload_write", {"blob_id": blob_id, "offset": start, "data": chunk}
        )
        if isinstance(reply, PendingResult):
            return reply
        self._validate_write_result(reply, blob_id, start, len(chunk))
        return reply

    def commit(
        self, upload: PayloadUpload
    ) -> PayloadDescriptor | PendingResult:
        blob_id = self._blob_id(upload)
        ticket, reply = self._prepare_execute("payload_commit", {"blob_id": blob_id})
        if isinstance(reply, PendingResult):
            return reply
        return self._commit_result(reply, upload, ticket)

    def read(
        self, payload: PayloadDescriptor, offset: int, byte_length: int
    ) -> bytes | PendingResult:
        blob_id = self._blob_id(payload)
        start = _nonnegative_int64(offset, "offset")
        length = _positive_int64(byte_length, "byte_length")
        if length > self._limits.max_chunk_bytes:
            raise ValueError("byte_length exceeds the advertised payload chunk limit")
        if start > payload.byte_length or length > payload.byte_length - start:
            raise ValueError("requested range exceeds the payload descriptor")
        if isinstance(payload, ShmPayloadDescriptor):
            assert self._shm_access is not None
            return self._shm_access.read_sealed(
                payload.object_name,
                payload.byte_length,
                payload.sha256,
                start,
                length,
                payload._expires_at_monotonic,
            )
        reply = self._rpc(
            "payload_read",
            {"blob_id": blob_id, "offset": start, "byte_length": length},
        )
        if isinstance(reply, PendingResult):
            return reply
        return self._read_result(reply, blob_id, start, length)

    def ack(
        self, payload: PayloadDescriptor
    ) -> Mapping[str, Any] | PendingResult:
        blob_id = self._blob_id(payload)
        reply = self._rpc(
            "payload_ack", {"blob_id": blob_id, "sha256": payload.sha256}
        )
        if not isinstance(reply, PendingResult) and reply.get("acknowledged") is not True:
            raise ValueError("payload_ack did not acknowledge the payload")
        return reply

    def release(self, payload: PayloadHandle) -> Mapping[str, Any] | PendingResult:
        blob_id = self._blob_id(payload)
        reply = self._rpc("payload_release", {"blob_id": blob_id})
        if not isinstance(reply, PendingResult) and reply.get("released") is not True:
            raise ValueError("payload_release did not release the payload")
        if not isinstance(reply, PendingResult):
            self._uploads.pop(blob_id, None)
        return reply

    def collect(self, pending: PendingResult) -> PayloadReply:
        """Execute exactly one additional attempt of the same payload ticket."""

        if not isinstance(pending, PendingResult):
            raise TypeError("pending must be a PendingResult")
        ticket = pending.ticket
        if ticket.op not in _PAYLOAD_OPS:
            raise ValueError("pending ticket is not a payload operation")
        self._validate_live_identity()
        if ticket.boot_id != self._boot_id or ticket.session_id != self._session_id:
            raise ValueError("pending ticket identity does not match this data session")
        decoded = decode_request(ticket.payload)
        reply = self._connection.execute(ticket)
        if isinstance(reply, PendingResult):
            return reply
        body = decoded.body.to_builtin()
        if ticket.op == "payload_begin":
            return self._begin_result(
                reply,
                _positive_int64(body.get("byte_length"), "byte_length"),
                _hash(body.get("sha256")),
                ticket,
            )
        blob_id = _id(body.get("blob_id"), "blob_id")
        if ticket.op == "payload_write":
            offset = _nonnegative_int64(body.get("offset"), "offset")
            data = _bytes(body.get("data"), "data")
            self._validate_write_result(reply, blob_id, offset, len(data))
        elif ticket.op == "payload_commit":
            upload = self._uploads.get(blob_id)
            if upload is None:
                raise ValueError("pending commit has no matching upload declaration")
            return self._commit_result(reply, upload, ticket)
        elif ticket.op == "payload_read":
            offset = _nonnegative_int64(body.get("offset"), "offset")
            length = _positive_int64(body.get("byte_length"), "byte_length")
            return self._read_result(reply, blob_id, offset, length)
        elif ticket.op == "payload_ack" and reply.get("acknowledged") is not True:
            raise ValueError("payload_ack did not acknowledge the payload")
        elif ticket.op == "payload_release" and reply.get("released") is not True:
            raise ValueError("payload_release did not release the payload")
        if ticket.op == "payload_release":
            self._uploads.pop(blob_id, None)
        return reply

    def _rpc(self, op: str, body: Mapping[str, Any]) -> Mapping[str, Any] | PendingResult:
        self._validate_live_identity()
        return self._connection.rpc(op, body)

    def _prepare_execute(
        self, op: str, body: Mapping[str, Any]
    ) -> tuple[RequestTicket, Mapping[str, Any] | PendingResult]:
        self._validate_live_identity()
        ticket = self._connection.prepare(op, body)
        return ticket, self._connection.execute(ticket)

    def _blob_id(self, payload: PayloadHandle) -> str:
        if isinstance(payload, (NetworkPayloadUpload, ShmPayloadUpload)):
            if payload._connection is not self._connection:
                raise ValueError("payload upload belongs to a different Connection")
            boot_id, session_id = payload._boot_id, payload._session_id
        elif isinstance(payload, (NetworkPayloadDescriptor, ShmPayloadDescriptor)):
            if payload._connection is not self._connection:
                raise ValueError("payload descriptor belongs to a different Connection")
            boot_id, session_id = payload.boot_id, payload.session_id
        else:
            raise TypeError("payload must be an upload or descriptor")
        self._validate_live_identity()
        if boot_id != self._boot_id or session_id != self._session_id:
            raise ValueError("payload identity does not match this data session")
        return _id(payload.blob_id, "blob_id")

    def _validate_live_identity(self) -> None:
        if self._connection.closed:
            raise RuntimeError("connection is closed")
        metadata = self._connection.metadata
        if metadata.boot_id != self._boot_id or metadata.session_id != self._session_id:
            raise RuntimeError("Connection boot/session changed; create a new DataClient")
        if self._connection.selected_data != self._transfer:
            raise RuntimeError("Connection payload transfer changed; create a new DataClient")
        if "data" not in metadata.services:
            raise RuntimeError("Connection no longer advertises the data service")

    def _begin_result(
        self,
        reply: Mapping[str, Any],
        byte_length: int,
        sha256: str,
        ticket: RequestTicket,
    ) -> PayloadUpload:
        if reply.get("transfer") != self._transfer:
            raise ValueError("payload_begin returned a different transfer backend")
        expires_in_s = _positive_finite(reply.get("expires_in_s"), "expires_in_s")
        expires_at = ticket.expires_at_monotonic(expires_in_s)
        if self._transfer == "shm":
            assert self._shm_access is not None
            region_id = _id(reply.get("region_id"), "region_id")
            region_generation = _positive_int64(
                reply.get("region_generation"), "region_generation"
            )
            returned_length = _positive_int64(reply.get("byte_length"), "byte_length")
            returned_hash = _canonical_result_hash(reply.get("sha256"), "sha256")
            if returned_length != byte_length or returned_hash != sha256:
                raise ValueError("payload_begin does not match the shm declaration")
            if (
                region_id != self._shm_access.region_id
                or region_generation != self._shm_access.region_generation
            ):
                raise ValueError("payload_begin returned a different shm region identity")
            upload: PayloadUpload = ShmPayloadUpload(
                blob_id=_id(reply.get("blob_id"), "blob_id"),
                region_id=region_id,
                region_generation=region_generation,
                object_name=_id(reply.get("object_name"), "object_name"),
                byte_length=byte_length,
                sha256=sha256,
                expires_in_s=expires_in_s,
                _connection=self._connection,
                _boot_id=self._boot_id,
                _session_id=self._session_id,
                _expires_at_monotonic=expires_at,
            )
            existing = self._uploads.get(upload.blob_id)
            if existing is not None and existing != upload:
                raise ValueError("payload_begin reused a blob_id for a different declaration")
            self._uploads[upload.blob_id] = upload
            return upload
        max_chunk = _positive_int64(reply.get("max_chunk_bytes"), "max_chunk_bytes")
        if max_chunk > self._limits.max_chunk_bytes:
            raise ValueError("payload_begin returned a chunk limit above bootstrap")
        upload = NetworkPayloadUpload(
            blob_id=_id(reply.get("blob_id"), "blob_id"),
            byte_length=byte_length,
            sha256=sha256,
            max_chunk_bytes=max_chunk,
            expires_in_s=_positive_finite(reply.get("expires_in_s"), "expires_in_s"),
            _connection=self._connection,
            _boot_id=self._boot_id,
            _session_id=self._session_id,
            _expires_at_monotonic=expires_at,
        )
        existing = self._uploads.get(upload.blob_id)
        if existing is not None and existing != upload:
            raise ValueError("payload_begin reused a blob_id for a different declaration")
        self._uploads[upload.blob_id] = upload
        return upload

    def _commit_result(
        self, reply: Mapping[str, Any], upload: PayloadUpload, ticket: RequestTicket
    ) -> PayloadDescriptor:
        payload = reply.get("payload")
        if not isinstance(payload, Mapping) or payload.get("transfer") != upload.transfer:
            raise ValueError("payload_commit returned a different transfer descriptor")
        blob_id = _id(payload.get("blob_id"), "payload.blob_id")
        if blob_id != upload.blob_id:
            raise ValueError("payload_commit returned a different blob_id")
        boot_id = _id(payload.get("boot_id"), "payload.boot_id")
        session_id = _id(payload.get("session_id"), "payload.session_id")
        if boot_id != self._boot_id or session_id != self._session_id:
            raise ValueError("payload_commit returned a different boot/session identity")
        digest = _canonical_result_hash(payload.get("sha256"), "payload.sha256")
        byte_length = _positive_int64(payload.get("byte_length"), "payload.byte_length")
        if byte_length != upload.byte_length or digest != upload.sha256:
            raise ValueError("payload descriptor does not match the upload declaration")
        expires_in_s = _positive_finite(
            payload.get("expires_in_s"), "payload.expires_in_s"
        )
        expires_at = ticket.expires_at_monotonic(expires_in_s)
        if isinstance(upload, ShmPayloadUpload):
            assert self._shm_access is not None
            region_id = _id(payload.get("region_id"), "payload.region_id")
            region_generation = _positive_int64(
                payload.get("region_generation"), "payload.region_generation"
            )
            if (
                region_id != upload.region_id
                or region_generation != upload.region_generation
                or region_id != self._shm_access.region_id
                or region_generation != self._shm_access.region_generation
            ):
                raise ValueError("payload_commit returned a different shm region identity")
            return ShmPayloadDescriptor(
                blob_id=blob_id,
                boot_id=boot_id,
                session_id=session_id,
                byte_length=byte_length,
                sha256=digest,
                expires_in_s=expires_in_s,
                region_id=region_id,
                region_generation=region_generation,
                object_name=_id(payload.get("object_name"), "payload.object_name"),
                _connection=self._connection,
                _expires_at_monotonic=expires_at,
            )
        return NetworkPayloadDescriptor(
            blob_id=blob_id,
            boot_id=boot_id,
            session_id=session_id,
            byte_length=byte_length,
            sha256=digest,
            expires_in_s=expires_in_s,
            _connection=self._connection,
            _expires_at_monotonic=expires_at,
        )

    @staticmethod
    def _validate_write_result(
        reply: Mapping[str, Any], blob_id: str, offset: int, byte_length: int
    ) -> None:
        if (
            reply.get("blob_id") != blob_id
            or reply.get("offset") != offset
            or reply.get("byte_length") != byte_length
        ):
            raise ValueError("payload_write result does not match the submitted chunk")

    @staticmethod
    def _read_result(
        reply: Mapping[str, Any], blob_id: str, offset: int, byte_length: int
    ) -> bytes:
        data = _bytes(reply.get("data"), "data")
        if reply.get("blob_id") != blob_id or reply.get("offset") != offset:
            raise ValueError("payload_read result does not match the requested range")
        if len(data) != byte_length:
            raise ValueError("payload_read returned a different byte length")
        return data


def _payload_limits(values: Mapping[str, Any]) -> PayloadLimits:
    def integer(suffix: str) -> int:
        return _positive_int64(values.get(f"payload_{suffix}"), f"limits.payload_{suffix}")

    def seconds(suffix: str) -> float:
        return _positive_finite(values.get(f"payload_{suffix}"), f"limits.payload_{suffix}")

    return PayloadLimits(
        max_blob_bytes=integer("max_blob_bytes"),
        max_chunk_bytes=integer("max_chunk_bytes"),
        max_chunks_per_blob=integer("max_chunks_per_blob"),
        max_session_bytes=integer("max_session_bytes"),
        max_global_bytes=integer("max_global_bytes"),
        max_blob_count=integer("max_blob_count"),
        max_session_blob_count=integer("max_session_blob_count"),
        max_session_physical_object_count=integer("max_session_physical_object_count"),
        max_active_sessions=integer("max_active_sessions"),
        staging_ttl_s=seconds("staging_ttl_s"),
        sealed_ttl_s=seconds("sealed_ttl_s"),
        expired_tombstone_ttl_s=seconds("expired_tombstone_ttl_s"),
    )


def _id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _hash(value: Any) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("sha256 must contain exactly 64 hexadecimal characters")
    return value.lower()


def _canonical_result_hash(value: Any, name: str) -> str:
    result = _hash(value)
    if result != value:
        raise ValueError(f"{name} must be canonical lowercase hexadecimal")
    return result


def _bytes(value: Any, name: str) -> bytes:
    if type(value) is not bytes:
        raise TypeError(f"{name} must be bytes")
    return value


def _positive_int64(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a positive signed integer")
    if not 1 <= value <= (1 << 63) - 1:
        raise ValueError(f"{name} must be a positive signed integer")
    return value


def _nonnegative_int64(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a nonnegative signed integer")
    if not 0 <= value <= (1 << 63) - 1:
        raise ValueError(f"{name} must be a nonnegative signed integer")
    return value


def _positive_finite(value: Any, name: str) -> float:
    if type(value) is not float or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite float")
    return value


__all__ = [
    "DataClient",
    "NetworkPayloadDescriptor",
    "NetworkPayloadUpload",
    "PayloadDescriptor",
    "PayloadHandle",
    "PayloadLimits",
    "PayloadReply",
    "PayloadUpload",
    "ShmPayloadDescriptor",
    "ShmPayloadUpload",
]
