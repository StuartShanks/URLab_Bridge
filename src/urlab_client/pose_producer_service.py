"""Typed Cartesian pose producer command service and local publisher facade."""
from __future__ import annotations

import queue
import secrets
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

from ._exact_shm import ExactShmRegionOwner
from ._wire import generated
from ._wire.operation_schema import validate_request_body
from ._wire.request_envelope import (
    ConnectReply, DisconnectReply, Execution, NetworkDataNegotiation, ReplyEnvelope,
    ReplyError, ReplyKind, ShmDataNegotiation, WireMap, canonical_request_digest,
    decode_connect_request, decode_disconnect_request, decode_request, decode_value,
    encode_connect_reply, encode_disconnect_reply, encode_reply,
)
from .locked_latest_frame import LockedLatestFrameWriter
from .pose_stream_codec import PAYLOAD_FORMAT, STREAM_KIND, encode_pose_frame, pack_dynamic_visualization
from .interaction import (InteractionAppliedFrame, InteractionAuthority, InteractionGrant,
                          InteractionOwnerHandler, InteractionSourceIdentity, InteractionWrench)


def _limits(max_blob: int) -> WireMap:
    values: dict[str, object] = dict(generated.CONNECT_LIMITS)
    values.update(payload_max_blob_bytes=max_blob, payload_max_chunk_bytes=min(max_blob, 1 << 20),
        payload_max_chunks_per_blob=max(1, (max_blob + min(max_blob, 1 << 20) - 1) // min(max_blob, 1 << 20)),
        payload_max_session_bytes=max_blob * 4, payload_max_global_bytes=max_blob * 16,
        payload_max_blob_count=64, payload_max_session_blob_count=32,
        payload_max_session_physical_object_count=32, payload_max_active_sessions=16,
        payload_staging_ttl_s=30.0, payload_sealed_ttl_s=300.0,
        payload_expired_tombstone_ttl_s=30.0)
    return WireMap(tuple(values.items()))


@dataclass
class _Session:
    expires: float
    challenge_name: str | None = None
    challenge_nonce: bytes | None = None
    selected: str | None = None


@dataclass
class _LedgerEntry:
    digest: bytes
    encoded: bytes
    request: Any


@dataclass(frozen=True)
class _QueuedInteraction:
    key: tuple[str, int]
    application_id: str
    grant_token: str
    wrench: InteractionWrench


@dataclass(frozen=True)
class _GrantState:
    grant: InteractionGrant
    deadline: float
    control_identity: object


class _InteractionReject(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message); self.code = code


class PoseProducerService:
    """ZMQ command/PUB server with independent protocol-v2 SHM proof."""

    def __init__(self, publisher: "PoseStreamPublisher", *, bind: str = "127.0.0.1") -> None:
        self.publisher, self.bind = publisher, bind
        self._stop = threading.Event(); self._ready: queue.Queue[object] = queue.Queue(1)
        self._frames: queue.Queue[bytes] = queue.Queue(maxsize=1)
        self._sessions: dict[str, _Session] = {}; self._ledger: dict[tuple[str, int], _LedgerEntry] = {}
        self._completions: queue.Queue[tuple[tuple[str, int], InteractionAppliedFrame | None, str | None]] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="URLab.PoseProducer", daemon=True)
        self._thread.start(); ready = self._ready.get(timeout=5)
        if isinstance(ready, BaseException): raise ready
        self.command_uri, self.publisher_uri = ready

    def submit_frame(self, frame: bytes) -> None:
        try: self._frames.put_nowait(frame)
        except queue.Full:
            try: self._frames.get_nowait()
            except queue.Empty: pass
            self._frames.put_nowait(frame)

    def close(self) -> None:
        self._stop.set(); self._thread.join(5)
        if self._thread.is_alive(): raise RuntimeError("pose producer service did not stop")

    def _run(self) -> None:
        import zmq
        context = zmq.Context(); rep = context.socket(zmq.REP); pub = context.socket(zmq.PUB)
        rep.setsockopt(zmq.LINGER, 0); pub.setsockopt(zmq.LINGER, 0); pub.setsockopt(zmq.SNDHWM, 1)
        try:
            command_port = rep.bind_to_random_port(f"tcp://{self.bind}")
            publish_port = pub.bind_to_random_port(f"tcp://{self.bind}")
            self._ready.put((f"tcp://{self.bind}:{command_port}", f"tcp://{self.bind}:{publish_port}"))
            poller = zmq.Poller(); poller.register(rep, zmq.POLLIN)
            while not self._stop.is_set():
                self._drain_completions()
                if dict(poller.poll(5)).get(rep, 0) & zmq.POLLIN:
                    rep.send(self._handle(bytes(rep.recv())))
                try: frame = self._frames.get_nowait()
                except queue.Empty: continue
                pub.send_multipart([self.publisher.topic, frame])
        except BaseException as exc:
            if self._ready.empty(): self._ready.put(exc)
            elif not self._stop.is_set(): raise
        finally:
            rep.close(0); pub.close(0); context.term()

    def _handle(self, raw: bytes) -> bytes:
        root = decode_value(raw)
        op = root.get("op") if isinstance(root, WireMap) else None
        if op == "connect":
            request = decode_connect_request(raw); return self._connect(request.data_policy)
        if op == "disconnect":
            request = decode_disconnect_request(raw); self._retire(request.session_id)
            return encode_disconnect_reply(DisconnectReply(2, self.publisher.boot_id, request.session_id, True))
        request = decode_request(raw)
        if request.boot_id != self.publisher.boot_id or request.session_id not in self._sessions:
            return self._error(request, "session_invalid", "producer session is not live")
        session = self._sessions[request.session_id]
        if time.monotonic() >= session.expires:
            self._retire(request.session_id); return self._error(request, "session_invalid", "producer session expired")
        session.expires = time.monotonic() + generated.CONNECT_LIMITS["session_idle_timeout_s"]
        digest = canonical_request_digest(request.op, request.body)
        key = (request.session_id, request.request_id)
        cached = self._ledger.get(key)
        if cached:
            return cached.encoded if cached.digest == digest else self._error(request, "request_conflict", "request id was reused")
        if len(self._ledger) >= generated.CONNECT_LIMITS["request_window"]:
            return self._error(request, "capacity_exceeded", "producer request ledger is full")
        try:
            body = validate_request_body(request.op, request.body).to_builtin()
            if request.op == "data_select": result = self._select(session, body)
            elif request.op == "pose_stream_describe": result = self.publisher.describe()
            elif request.op == "interaction_submit":
                self.publisher._queue_interaction(body, key)
                encoded = encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
                    request.request_id, request.op, ReplyKind.PENDING))
                self._ledger[key] = _LedgerEntry(digest, encoded, request); return encoded
            else: return self._error(request, "unknown_op", "operation is not served by streams")
            encoded = encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
                request.request_id, request.op, ReplyKind.RESULT,
                result=WireMap(tuple(result.items()))))
            self._ledger[key] = _LedgerEntry(digest, encoded, request); return encoded
        except _InteractionReject as exc:
            return self._error(request, exc.code, str(exc))
        except (TypeError, ValueError, RuntimeError) as exc:
            return self._error(request, "invalid_request", str(exc))

    def _connect(self, policy: str) -> bytes:
        session_id = uuid.uuid4().hex; session = _Session(time.monotonic() + 300.0)
        offers = ("network", "shm")
        if policy == "network": negotiation = NetworkDataNegotiation(); session.selected = "network"
        else:
            name, nonce = self.publisher.region.create_challenge()
            session.challenge_name, session.challenge_nonce = name, nonce
            negotiation = ShmDataNegotiation("shm", self.publisher.region.region_id,
                self.publisher.region.region_generation, self.publisher.region.directory_path,
                name, len(nonce), 30.0)
        self._sessions[session_id] = session
        permissions = (("accept_input",) if self.publisher.interaction_enabled else ())
        return encode_connect_reply(ConnectReply(2, self.publisher.stream_id,
            self.publisher.boot_id, session_id, "2", (self.command_uri,), ("streams",), permissions,
            offers, negotiation, _limits(self.publisher.max_payload_bytes)))

    def _select(self, session: _Session, body: Mapping[str, Any]) -> dict[str, object]:
        transfer = body["transfer"]
        if transfer == "network": session.selected = "network"; return {"transfer": "network"}
        if session.challenge_name is None or body != {"transfer":"shm",
            "region_id":self.publisher.region.region_id,
            "region_generation":self.publisher.region.region_generation,
            "challenge_name":session.challenge_name,
            "challenge_nonce":session.challenge_nonce}:
            raise ValueError("SHM challenge proof does not match")
        self.publisher.region.retire_object(session.challenge_name)
        session.challenge_name = None; session.challenge_nonce = None; session.selected = "shm"
        return {"transfer":"shm", "region_id":self.publisher.region.region_id,
            "region_generation":self.publisher.region.region_generation}

    def _retire(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session and session.challenge_name: self.publisher.region.retire_object(session.challenge_name)
        for key in [key for key in self._ledger if key[0] == session_id]: self._ledger.pop(key)
        self.publisher._retire_interaction_session(session_id)

    def complete_interaction(self, key: tuple[str, int], applied: InteractionAppliedFrame | None,
                             error_code: str | None = None) -> None:
        self._completions.put((key, applied, error_code))

    def _drain_completions(self) -> None:
        while True:
            try: key, applied, error = self._completions.get_nowait()
            except queue.Empty: return
            entry = self._ledger.get(key)
            if entry is None: continue
            request = entry.request
            if applied is None:
                encoded = encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
                    request.request_id, request.op, ReplyKind.ERROR,
                    error=ReplyError(error or "service_unavailable", "interaction was not applied", Execution.TERMINAL)))
            else:
                result = {"status":"applied", "frame_id":applied.frame_id,
                          "clock_epoch":applied.clock_epoch, "has_source_time":True,
                          "source_time":applied.source_time}
                encoded = encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
                    request.request_id, request.op, ReplyKind.RESULT,
                    result=WireMap(tuple(result.items()))))
            self._ledger[key] = _LedgerEntry(entry.digest, encoded, request)

    @staticmethod
    def _error(request: Any, code: str, message: str) -> bytes:
        return encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
            request.request_id, request.op, ReplyKind.ERROR,
            error=ReplyError(code, message, Execution.REJECTED)))


class PoseStreamPublisher:
    """Local source commit and nonblocking immutable Cartesian publication."""

    def __init__(self, *, max_payload_bytes: int = 4 << 20,
                 shm_base: str | None = None, bind: str = "127.0.0.1") -> None:
        self.boot_id, self.stream_id = uuid.uuid4().hex, uuid.uuid4().hex
        self.topic = secrets.token_bytes(16); self.max_payload_bytes = max_payload_bytes
        self.region = ExactShmRegionOwner(shm_base or tempfile.gettempdir(), self.boot_id, max_payload_bytes)
        self.live_object = self.region.create_live_object(max_payload_bytes)
        self.shm_writer = LockedLatestFrameWriter(self.live_object, max_payload_bytes)
        self.generation = 0; self.source_revision: str | None = None; self.sequence = 0
        self._clock_epoch: int | None = None
        self._interaction_handler: InteractionOwnerHandler | None = None
        self._interaction_authority: InteractionAuthority | None = None
        self._interaction_source: InteractionSourceIdentity | None = None
        self._interaction_grants: dict[str, _GrantState] = {}
        self._interaction_queue: list[_QueuedInteraction] = []
        self._active_interactions: tuple[_QueuedInteraction, ...] = ()
        self._interaction_cleanup: object | None = None
        self._interaction_active_handler: InteractionOwnerHandler | None = None
        self._state_lock = threading.RLock()
        self.service = PoseProducerService(self, bind=bind)

    def commit_source(self, source_revision: str) -> dict[str, object]:
        if not isinstance(source_revision, str) or not source_revision: raise ValueError("source_revision must be non-empty")
        with self._state_lock:
            if source_revision != self.source_revision:
                self._fail_queued("grant_invalid")
                self.generation += 1; self.sequence = 0; self.source_revision = source_revision
                self._interaction_source = None; self._interaction_grants.clear()
            return self.identity()

    def identity(self) -> dict[str, object]:
        with self._state_lock:
            if self.source_revision is None: raise RuntimeError("pose source is not committed")
            return {"kind":STREAM_KIND, "schema_version":2, "producer_boot_id":self.boot_id,
                "stream_id":self.stream_id, "stream_generation":self.generation,
                "source_revision":self.source_revision, "payload_format":PAYLOAD_FORMAT}

    def describe(self) -> dict[str, object]:
        shm = self.live_object.descriptor()
        shm.pop("byte_length")
        return {"stream":self.identity(), "deliveries":[
            {"kind":"zmq", "endpoint":self.service.publisher_uri, "topic":self.topic},
            {"kind":"shm_latest", **shm, "layout_version":1,
             "max_payload_bytes":self.max_payload_bytes}]}

    def publish(self, payload: bytes, *, frame_id: int, clock_epoch: int = 0,
                source_time: float | None = None,
                visualization: Mapping[str, object] | None = None,
                deformables: list[Mapping[str, object]] | None = None,
                debug_meshes: list[Mapping[str, object]] | None = None) -> None:
        if visualization is not None and (deformables is not None or debug_meshes is not None):
            raise ValueError("provide packed visualization or dynamic arrays")
        if deformables is not None or debug_meshes is not None:
            visualization = pack_dynamic_visualization(
                deformables=deformables or (), debug_meshes=debug_meshes or (),
                max_bytes=self.max_payload_bytes - len(payload))
        with self._state_lock:
            self.identity()
            header = {"producer_boot_id":self.boot_id, "stream_id":self.stream_id,
                "stream_generation":self.generation, "source_revision":self.source_revision,
                "sequence":self.sequence + 1, "frame_id":frame_id,
                "has_source_time":source_time is not None, "clock_epoch":clock_epoch}
            if source_time is not None: header["source_time"] = source_time
            encoded = encode_pose_frame(header, payload, visualization)
            if len(encoded) > self.max_payload_bytes:
                raise ValueError("pose frame exceeds publisher payload capacity")
            self.sequence += 1; self._clock_epoch = clock_epoch
        self.shm_writer.submit(encoded); self.service.submit_frame(encoded)

    def set_interaction_handler(self, handler: InteractionOwnerHandler | None,
                                authority: InteractionAuthority | None) -> None:
        if (handler is None) != (authority is None): raise ValueError("handler and authority must be enabled together")
        with self._state_lock:
            self._interaction_handler, self._interaction_authority = handler, authority
            if handler is None:
                self._interaction_grants.clear(); self._fail_queued("unsupported")

    @property
    def interaction_enabled(self) -> bool:
        with self._state_lock:
            return self._interaction_handler is not None and self._interaction_authority is not None and self._interaction_source is not None

    def bind_interaction_source(self, descriptor: Mapping[str, Any] | None = None) -> InteractionSourceIdentity:
        with self._state_lock:
            identity = self.identity(); value = descriptor or identity
            source = InteractionSourceIdentity(str(value["producer_boot_id"]), str(value["stream_id"]),
                int(value["stream_generation"]), str(value["source_revision"]))
            expected = InteractionSourceIdentity(self.boot_id, self.stream_id, self.generation, self.source_revision or "")
            if source != expected: raise ValueError("interaction source does not match committed pose stream")
            self._interaction_source = source; self._interaction_grants.clear(); return source

    def revoke_interaction_source(self) -> None:
        with self._state_lock:
            self._interaction_source = None; self._interaction_grants.clear(); self._fail_queued("grant_invalid")

    def issue_interaction_grant(self, viewer_boot_id: str, ttl_s: float = 30.0) -> InteractionGrant:
        with self._state_lock:
            if not isinstance(viewer_boot_id,str) or not viewer_boot_id: raise ValueError("viewer_boot_id must be non-empty")
            if (isinstance(ttl_s,bool) or not isinstance(ttl_s,(int,float)) or
                    not __import__("math").isfinite(float(ttl_s)) or ttl_s <= 0 or ttl_s > 30):
                raise ValueError("ttl_s must be finite and in (0, 30]")
            if self._interaction_handler is None or self._interaction_authority is None or self._interaction_source is None:
                raise RuntimeError("interaction service is unsupported")
            control = self._interaction_authority.current_control_identity()
            if control is None: raise RuntimeError("control authority is unavailable")
            if self._clock_epoch is None: raise RuntimeError("pose clock epoch is unavailable")
            if len(self._interaction_grants) >= 32: raise RuntimeError("interaction grant capacity exceeded")
            token=secrets.token_hex(32); grant=InteractionGrant(token,self._interaction_source,viewer_boot_id,self._clock_epoch,float(ttl_s))
            self._interaction_grants[token]=_GrantState(grant,time.monotonic()+float(ttl_s),control); return grant

    def revoke_interaction_grant(self, grant_token: str) -> bool:
        with self._state_lock: return self._interaction_grants.pop(grant_token,None) is not None

    def _queue_interaction(self, body: Mapping[str, Any], key: tuple[str,int]) -> None:
        with self._state_lock:
            if self._interaction_handler is None or self._interaction_authority is None or self._interaction_source is None:
                raise _InteractionReject("unsupported", "interaction service is unsupported")
            raw=body["grant"]; src=raw["source"]
            grant=InteractionGrant(raw["grant_token"],InteractionSourceIdentity(src["producer_boot_id"],src["stream_id"],src["stream_generation"],src["source_revision"]),raw["viewer_boot_id"],raw["clock_epoch"],raw["expires_in_s"])
            state=self._interaction_grants.get(grant.grant_token)
            if state is None or state.grant != grant: raise _InteractionReject("grant_invalid", "interaction grant is invalid")
            if time.monotonic() >= state.deadline: self._interaction_grants.pop(grant.grant_token,None); raise _InteractionReject("grant_invalid", "interaction grant expired")
            if grant.source != self._interaction_source or grant.clock_epoch != self._clock_epoch: raise _InteractionReject("grant_invalid", "interaction source or epoch is stale")
            if self._interaction_authority.current_control_identity() != state.control_identity: raise _InteractionReject("grant_invalid", "interaction control is stale")
            raw_w=body["wrench"]; wrench=InteractionWrench(raw_w["body_index"],tuple(raw_w["force_n"]),tuple(raw_w["torque_nm"]))
            if not self._interaction_handler.validate_target(wrench.body_index): raise _InteractionReject("target_invalid", "interaction target is invalid")
            if len(self._interaction_queue) >= 32: raise _InteractionReject("service_unavailable", "interaction queue capacity exceeded")
            self._interaction_queue.append(_QueuedInteraction(key,secrets.token_hex(16),grant.grant_token,wrench))

    def before_authoritative_step(self) -> int:
        with self._state_lock:
            if self._active_interactions: raise RuntimeError("interaction step is already active")
            queued=tuple(self._interaction_queue); self._interaction_queue.clear()
            batch_values=[]
            control = self._interaction_authority.current_control_identity() if self._interaction_authority else None
            for item in queued:
                state=self._interaction_grants.get(item.grant_token)
                if (state is None or time.monotonic() >= state.deadline or
                        state.grant.source != self._interaction_source or
                        state.grant.clock_epoch != self._clock_epoch or
                        state.control_identity != control):
                    self.service.complete_interaction(item.key,None,"grant_invalid")
                else: batch_values.append(item)
            batch=tuple(batch_values)
            if not batch: return 0
            handler=self._interaction_handler
            if handler is None:
                for item in batch: self.service.complete_interaction(item.key,None,"unsupported")
                return 0
            try: cleanup=handler.begin_next_step(tuple((item.application_id,item.wrench) for item in batch))
            except Exception:
                for item in batch: self.service.complete_interaction(item.key,None,"apply_failed")
                return 0
            self._active_interactions=batch; self._interaction_cleanup=cleanup
            self._interaction_active_handler=handler; return len(batch)

    def after_authoritative_step(self, applied_frame: InteractionAppliedFrame | None) -> None:
        with self._state_lock:
            batch=self._active_interactions; cleanup=self._interaction_cleanup
            active_handler=self._interaction_active_handler
            self._active_interactions=(); self._interaction_cleanup=None; self._interaction_active_handler=None
            if not batch: return
            try:
                if active_handler is not None: active_handler.finish_next_step(cleanup)
            finally:
                for item in batch: self.service.complete_interaction(item.key,applied_frame,
                    None if applied_frame is not None else "apply_failed")

    def _retire_interaction_session(self, session_id: str) -> None:
        with self._state_lock:
            self._interaction_queue=[item for item in self._interaction_queue if item.key[0] != session_id]

    def _fail_queued(self, code: str) -> None:
        for item in self._interaction_queue: self.service.complete_interaction(item.key,None,code)
        self._interaction_queue.clear()

    def close(self) -> None:
        self.service.close(); self.shm_writer.close(); self.live_object.close(); self.region.close()
