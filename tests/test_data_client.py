from __future__ import annotations

import dataclasses
import hashlib
import os
import time
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from urlab_client import DataClient
from urlab_client._exact_shm import ExactShmRegionAccess
from urlab_client._wire.operation_schema import validate_request_body
from urlab_client._wire.request_envelope import (
    RequestEnvelope,
    encode_request,
    normalize_value,
)
from urlab_client.connection import Connection, PendingResult, RequestTicket
from urlab_client.data_client import (
    NetworkPayloadDescriptor,
    NetworkPayloadUpload,
    ShmPayloadDescriptor,
    ShmPayloadUpload,
)


def payload_limits() -> dict[str, Any]:
    return {
        "max_sessions": 16,
        "session_idle_timeout_s": 300.0,
        "request_window": 1024,
        "max_session_pending": 32,
        "max_global_pending": 256,
        "max_inline_reply_bytes": 262144,
        "payload_max_blob_bytes": 4096,
        "payload_max_chunk_bytes": 128,
        "payload_max_chunks_per_blob": 32,
        "payload_max_session_bytes": 8192,
        "payload_max_global_bytes": 32768,
        "payload_max_blob_count": 16,
        "payload_max_session_blob_count": 4,
        "payload_max_session_physical_object_count": 6,
        "payload_max_active_sessions": 8,
        "payload_staging_ttl_s": 20.0,
        "payload_sealed_ttl_s": 40.0,
        "payload_expired_tombstone_ttl_s": 10.0,
    }


class FakeConnection:
    def __init__(
        self,
        *,
        boot_id: str = "boot-a",
        session_id: str = "session-a",
        selected_data: str = "network",
        data_offers: tuple[str, ...] = ("network",),
        shm_access: Any = None,
    ) -> None:
        self.metadata = SimpleNamespace(
            boot_id=boot_id,
            session_id=session_id,
            services=("data",),
            data_offers=data_offers,
            limits=MappingProxyType(payload_limits()),
        )
        self.selected_data = selected_data
        self.closed = False
        self.shm_access = shm_access
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.results: dict[str, Any] = {}
        self.pending_ops: set[str] = set()
        self.explicit_collections: list[RequestTicket] = []
        self._ticket_owner = object()
        self._next_request_id = 1
        self._attempts: dict[int, int] = {}
        self.prepared: list[RequestTicket] = []

    def prepare(self, op: str, body: Any) -> RequestTicket:
        copied = dict(body)
        self.calls.append((op, copied))
        normalized = normalize_value(copied)
        ticket = RequestTicket(
            protocol_version=2,
            boot_id=self.metadata.boot_id,
            session_id=self.metadata.session_id,
            request_id=self._next_request_id,
            op=op,
            payload=encode_request(
                RequestEnvelope(
                    protocol_version=2,
                    boot_id=self.metadata.boot_id,
                    session_id=self.metadata.session_id,
                    request_id=self._next_request_id,
                    op=op,
                    body=normalized,
                )
            ),
            _owner=self._ticket_owner,
            _state=SimpleNamespace(started_at_monotonic=time.monotonic()),
        )
        self._next_request_id += 1
        self.prepared.append(ticket)
        return ticket

    def execute(self, ticket: RequestTicket) -> Any:
        attempts = self._attempts.get(ticket.request_id, 0)
        self._attempts[ticket.request_id] = attempts + 1
        if attempts > 0:
            self.explicit_collections.append(ticket)
        if ticket.op in self.pending_ops and attempts == 0:
            return PendingResult(ticket)
        return self.results[ticket.op]

    def rpc(self, op: str, body: Any) -> Any:
        return self.execute(self.prepare(op, body))

    def _selected_shm_access(self) -> Any:
        if self.shm_access is None:
            raise RuntimeError("no selected shm access")
        return self.shm_access


def begin_reply(blob_id: str = "blob-1") -> dict[str, Any]:
    return {
        "transfer": "network",
        "blob_id": blob_id,
        "max_chunk_bytes": 128,
        "expires_in_s": 20.0,
    }


def descriptor_reply(blob_id: str = "blob-1") -> dict[str, Any]:
    return {
        "payload": {
            "transfer": "network",
            "blob_id": blob_id,
            "boot_id": "boot-a",
            "session_id": "session-a",
            "byte_length": 4,
            "sha256": "a" * 64,
            "expires_in_s": 40.0,
        }
    }


def staged(connection: FakeConnection) -> tuple[DataClient, NetworkPayloadUpload]:
    connection.results["payload_begin"] = begin_reply()
    client = DataClient(connection)  # type: ignore[arg-type]
    upload = client.begin(4, "A" * 64)
    assert isinstance(upload, NetworkPayloadUpload)
    return client, upload


def sealed(
    connection: FakeConnection,
) -> tuple[DataClient, NetworkPayloadUpload, NetworkPayloadDescriptor]:
    client, upload = staged(connection)
    connection.results["payload_commit"] = descriptor_reply()
    descriptor = client.commit(upload)
    assert isinstance(descriptor, NetworkPayloadDescriptor)
    return client, upload, descriptor


def test_constructor_is_passive_and_consumes_connection_selection() -> None:
    connection = FakeConnection(data_offers=("shm",))
    client = DataClient(connection)  # type: ignore[arg-type]
    assert client.connection is connection
    assert client.transfer == "network"
    assert client.limits.max_chunk_bytes == 128
    assert connection.calls == []

    with pytest.raises(TypeError, match="transfer"):
        DataClient(connection, transfer="network")  # type: ignore[call-arg, arg-type]

    shm_access = SimpleNamespace()
    shm_selected = FakeConnection(
        selected_data="shm", data_offers=("network", "shm"), shm_access=shm_access
    )
    shm_client = DataClient(shm_selected)  # type: ignore[arg-type]
    assert shm_client.transfer == "shm"
    assert shm_client._shm_access is shm_access
    assert shm_selected.calls == []

    connection.metadata.data_offers = ()
    assert client.transfer == "network"


def test_begin_canonicalizes_hash_and_preserves_exact_body() -> None:
    connection = FakeConnection()
    client, upload = staged(connection)
    assert upload.blob_id == "blob-1"
    assert upload.byte_length == 4
    assert upload.sha256 == "a" * 64
    assert upload.transfer == "network"
    assert connection.calls == [
        (
            "payload_begin",
            {"transfer": "network", "byte_length": 4, "sha256": "a" * 64},
        )
    ]
    with pytest.raises(ValueError, match="64 hexadecimal"):
        client.begin(4, "bad")
    with pytest.raises(ValueError, match="blob limit"):
        client.begin(4097, "a" * 64)


def test_network_write_commit_read_ack_release_are_explicit() -> None:
    connection = FakeConnection()
    client, upload, descriptor = sealed(connection)
    assert descriptor.sha256 == "a" * 64
    assert descriptor.to_wire()["transfer"] == "network"

    connection.results["payload_write"] = {
        "blob_id": "blob-1", "offset": 0, "byte_length": 4
    }
    assert client.write(upload, 0, b"data")["byte_length"] == 4
    connection.results["payload_read"] = {
        "blob_id": "blob-1", "offset": 0, "data": b"data"
    }
    assert client.read(descriptor, 0, 4) == b"data"
    connection.results["payload_ack"] = {
        "acknowledged": True, "newly_acknowledged": True
    }
    assert client.ack(descriptor)["newly_acknowledged"] is True
    connection.results["payload_release"] = {"released": True}
    assert client.release(descriptor)["released"] is True

    assert connection.calls[-4:] == [
        ("payload_write", {"blob_id": "blob-1", "offset": 0, "data": b"data"}),
        ("payload_read", {"blob_id": "blob-1", "offset": 0, "byte_length": 4}),
        ("payload_ack", {"blob_id": "blob-1", "sha256": "a" * 64}),
        ("payload_release", {"blob_id": "blob-1"}),
    ]


def test_shm_write_and_verified_read_use_owned_region_without_chunk_rpcs(
    tmp_path: Any,
) -> None:
    region = tmp_path / "region"
    region.mkdir(mode=0o700)
    marker = region / ".urlab-owner"
    marker.write_bytes(b"boot-a\nregion-a\n5\n")
    os.chmod(marker, 0o600)
    staging_name = "stg-0123456789abcdef0123456789abcdef.bin"
    sealed_name = "obj-0123456789abcdef0123456789abcdef.bin"
    staging = region / staging_name
    staging.write_bytes(b"\0" * 4)
    os.chmod(staging, 0o600)
    access = ExactShmRegionAccess.open(str(region), "boot-a", "region-a", 5, 4096)
    connection = FakeConnection(
        selected_data="shm", data_offers=("network", "shm"), shm_access=access
    )
    digest = hashlib.sha256(b"data").hexdigest()
    connection.results["payload_begin"] = {
        "transfer": "shm",
        "blob_id": "blob-shm",
        "region_id": "region-a",
        "region_generation": 5,
        "object_name": staging_name,
        "byte_length": 4,
        "sha256": digest,
        "expires_in_s": 20.0,
    }
    client = DataClient(connection)  # type: ignore[arg-type]
    upload = client.begin(4, digest)
    assert isinstance(upload, ShmPayloadUpload)
    assert client.write(upload, 0, b"data")["byte_length"] == 4
    assert staging.read_bytes() == b"data"

    (region / sealed_name).write_bytes(b"data")
    os.chmod(region / sealed_name, 0o400)
    connection.results["payload_commit"] = {
        "payload": {
            "transfer": "shm",
            "blob_id": "blob-shm",
            "boot_id": "boot-a",
            "session_id": "session-a",
            "byte_length": 4,
            "sha256": digest,
            "expires_in_s": 40.0,
            "region_id": "region-a",
            "region_generation": 5,
            "object_name": sealed_name,
        }
    }
    connection.pending_ops.add("payload_commit")
    commit_pending = client.commit(upload)
    assert isinstance(commit_pending, PendingResult)
    descriptor = client.collect(commit_pending)
    assert isinstance(descriptor, ShmPayloadDescriptor)
    assert client.read(descriptor, 1, 2) == b"at"
    assert [op for op, _ in connection.calls] == ["payload_begin", "payload_commit"]
    commit_ticket = commit_pending.ticket
    assert descriptor._expires_at_monotonic == pytest.approx(
        commit_ticket.started_at_monotonic + 40.0
    )
    assert connection.explicit_collections == [commit_ticket]
    access.close()


def _sealed_shm_descriptor(
    tmp_path: Any, data: bytes, *, verify: bool = True
) -> tuple[DataClient, ShmPayloadDescriptor, FakeConnection, Any]:
    region = tmp_path / "region"
    region.mkdir(mode=0o700)
    marker = region / ".urlab-owner"
    marker.write_bytes(b"boot-a\nregion-a\n5\n")
    os.chmod(marker, 0o600)
    sealed_name = "obj-" + "9" * 32 + ".bin"
    (region / sealed_name).write_bytes(data)
    os.chmod(region / sealed_name, 0o400)
    access = ExactShmRegionAccess.open(str(region), "boot-a", "region-a", 5, 1 << 20)
    connection = FakeConnection(
        selected_data="shm", data_offers=("network", "shm"), shm_access=access
    )
    client = DataClient(connection, verify_shm_digest=verify)  # type: ignore[arg-type]
    descriptor = ShmPayloadDescriptor(
        blob_id="blob-shm", boot_id="boot-a", session_id="session-a",
        byte_length=len(data), sha256=hashlib.sha256(data).hexdigest(), expires_in_s=40.0,
        region_id="region-a", region_generation=5, object_name=sealed_name,
        _connection=connection,  # type: ignore[arg-type]
        _expires_at_monotonic=time.monotonic() + 40.0,
    )
    return client, descriptor, connection, access


def test_shm_ranged_reads_verify_once_per_descriptor_without_chunk_cap(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from urlab_client import _exact_shm

    data = bytes(range(256)) * 4
    client, descriptor, connection, access = _sealed_shm_descriptor(tmp_path, data)
    hashed: list[int] = []
    original = _exact_shm._digest
    monkeypatch.setattr(_exact_shm, "_digest", lambda view: hashed.append(len(view)) or original(view))

    assert client.limits.max_chunk_bytes < len(data)
    chunks = [client.read(descriptor, offset, 100) for offset in range(0, 1000, 100)]
    assert b"".join(chunks) == data[:1000]
    assert client.read(descriptor, 0, len(data)) == data
    view = client.view(descriptor)
    assert isinstance(view, memoryview) and view.readonly and bytes(view) == data
    assert hashed == [len(data)]
    assert connection.calls == []

    connection.results["payload_release"] = {"released": True}
    client.release(descriptor)
    assert bytes(view) == data
    client.view(descriptor)
    assert hashed == [len(data), len(data)]
    with pytest.raises(TypeError, match="SHM payload descriptor"):
        client.view(object())  # type: ignore[arg-type]
    access.close()


def test_shm_reads_reject_corruption_and_expiry_unless_trusted(tmp_path: Any) -> None:
    from urlab_client._exact_shm import ExactShmAccessError

    data = b"payload-bytes"
    client, descriptor, connection, access = _sealed_shm_descriptor(tmp_path, data)
    corrupted = dataclasses.replace(descriptor, sha256="0" * 64)
    with pytest.raises(ExactShmAccessError, match="SHA-256"):
        client.read(corrupted, 0, 1)
    trusting = DataClient(connection, verify_shm_digest=False)  # type: ignore[arg-type]
    assert trusting.read(corrupted, 0, 7) == b"payload"
    expired = dataclasses.replace(descriptor, _expires_at_monotonic=time.monotonic() - 1.0)
    with pytest.raises(ExactShmAccessError, match="expired"):
        client.read(expired, 0, 1)
    access.close()


def test_bounds_and_foreign_connection_are_rejected_before_rpc() -> None:
    first = FakeConnection()
    client, upload, descriptor = sealed(first)
    second = FakeConnection(session_id="session-b")
    other = DataClient(second)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="different Connection"):
        other.write(upload, 0, b"x")
    with pytest.raises(ValueError, match="different Connection"):
        other.read(descriptor, 0, 1)
    with pytest.raises(ValueError, match="chunk limit"):
        client.write(upload, 0, b"x" * 129)
    with pytest.raises(ValueError, match="upload declaration"):
        client.write(upload, 3, b"xx")
    with pytest.raises(ValueError, match="requested range"):
        client.read(descriptor, 3, 2)
    first.closed = True
    with pytest.raises(RuntimeError, match="closed"):
        client.release(upload)


def test_pending_collection_reuses_same_ticket_once_and_converts_result() -> None:
    connection = FakeConnection()
    connection.results["payload_begin"] = begin_reply()
    connection.pending_ops.add("payload_begin")
    client = DataClient(connection)  # type: ignore[arg-type]
    pending = client.begin(4, "a" * 64)
    assert isinstance(pending, PendingResult)
    upload = client.collect(pending)
    assert isinstance(upload, NetworkPayloadUpload)
    assert connection.explicit_collections == [pending.ticket]
    assert connection.calls == [
        (
            "payload_begin",
            {"transfer": "network", "byte_length": 4, "sha256": "a" * 64},
        )
    ]

    connection.pending_ops.clear()
    connection.results["payload_commit"] = descriptor_reply()
    connection.pending_ops.add("payload_commit")
    commit_pending = client.commit(upload)
    assert isinstance(commit_pending, PendingResult)
    descriptor = client.collect(commit_pending)
    assert isinstance(descriptor, NetworkPayloadDescriptor)
    assert descriptor.byte_length == upload.byte_length
    assert descriptor.sha256 == upload.sha256
    assert connection.explicit_collections[-1] is commit_pending.ticket

    wrong = PendingResult(
        RequestTicket(
            protocol_version=pending.ticket.protocol_version,
            boot_id=pending.ticket.boot_id,
            session_id=pending.ticket.session_id,
            request_id=pending.ticket.request_id,
            op="simulation_observe",
            payload=pending.ticket.payload,
            _owner=object(),
            _state=object(),
        )
    )
    with pytest.raises(ValueError, match="not a payload operation"):
        client.collect(wrong)


def test_commit_rejects_descriptor_that_changes_the_declaration() -> None:
    connection = FakeConnection()
    client, upload = staged(connection)
    changed = descriptor_reply()
    changed["payload"]["byte_length"] = 5
    connection.results["payload_commit"] = changed
    with pytest.raises(ValueError, match="does not match the upload declaration"):
        client.commit(upload)


def test_generated_payload_requests_are_exact_and_network_tagged() -> None:
    validate_request_body(
        "payload_begin",
        {"transfer": "network", "byte_length": 4, "sha256": "a" * 64},
    )
    validate_request_body(
        "payload_begin",
        {"transfer": "shm", "byte_length": 4, "sha256": "a" * 64},
    )
    with pytest.raises(ValueError, match="unknown fields"):
        validate_request_body(
            "payload_read",
            {"blob_id": "b", "offset": 0, "byte_length": 1, "retry": True},
        )


def test_generated_results_enforce_network_tags_and_true_ack_literals() -> None:
    Connection._validate_typed_result(
        "payload_commit", normalize_value(descriptor_reply())
    )
    Connection._validate_typed_result(
        "payload_ack",
        normalize_value({"acknowledged": True, "newly_acknowledged": False}),
    )
    with pytest.raises(TypeError, match="generated type bool"):
        Connection._validate_typed_result(
            "payload_ack",
            normalize_value({"acknowledged": False, "newly_acknowledged": False}),
        )
    invalid = descriptor_reply()
    invalid["payload"]["transfer"] = "shm"
    with pytest.raises(ValueError, match="exactly match schema"):
        Connection._validate_typed_result("payload_commit", normalize_value(invalid))
