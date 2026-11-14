"""Typed Cartesian pose producer command service and local publisher facade."""
from __future__ import annotations

import math
import queue
import secrets
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._exact_shm import ExactShmRegionOwner, default_shm_base
from ._wire import generated
from ._wire.operation_schema import validate_request_body
from ._wire.request_envelope import (
    ConnectReply,
    DisconnectReply,
    Execution,
    NetworkDataNegotiation,
    ReplyEnvelope,
    ReplyError,
    ReplyKind,
    ShmDataNegotiation,
    WireMap,
    canonical_request_digest,
    decode_connect_request,
    decode_disconnect_request,
    decode_request,
    decode_value,
    encode_connect_reply,
    encode_disconnect_reply,
    encode_reply,
)
from .interaction import (
    InteractionAppliedFrame,
    InteractionAuthority,
    InteractionGrant,
    InteractionOwnerHandler,
    InteractionSourceIdentity,
    InteractionWrench,
)
from .locked_latest_frame import LATEST_FRAME_LAYOUT_VERSION, LockedLatestFrameWriter
from .pose_stream_codec import (
    PAYLOAD_FORMAT,
    STREAM_KIND,
    encode_pose_frame,
    pack_dynamic_visualization,
)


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


_MAX_SESSION_ENTRIES = 256
_MAX_INTERACTION_QUEUE = 32
_MAX_INTERACTION_HOLDS = 32
_MAX_INTERACTION_GRANTS = 32
_MAX_RETAINED_INTERACTIONS = 256
_HOLD_TIME_TOLERANCE = 1e-9


@dataclass
class _LedgerEntry:
    digest: bytes
    encoded: bytes
    request: Any
    pending: bool = False


@dataclass
class _SessionLedger:
    """Per-session request ledger retired by watermark like the C++ request ledger."""
    entries: OrderedDict[int, _LedgerEntry] = field(default_factory=OrderedDict)
    retired: int = 0
    high: int = 0


@dataclass(frozen=True)
class _QueuedInteraction:
    identity: str
    application_id: str
    grant_token: str
    wrench: InteractionWrench


@dataclass(frozen=True)
class _Hold:
    grant_token: str
    application_id: str
    wrench: InteractionWrench
    end_time: float


@dataclass
class _InteractionRecord:
    grant_token: str
    wrench: InteractionWrench
    waiters: list[tuple[str, int]]
    result: tuple[InteractionAppliedFrame | None, str | None] | None = None


@dataclass(frozen=True)
class _GrantState:
    grant: InteractionGrant
    deadline: float
    control_identity: object


class _InteractionReject(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message); self.code = code


class _LedgerReject(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message); self.code = code


_ZMQ_REPEAT_INTERVAL_S = 1.0


class PoseProducerService:
    """ZMQ command/PUB server with independent protocol-v2 SHM proof."""

    def __init__(self, publisher: PoseStreamPublisher, *, bind: str = "127.0.0.1") -> None:
        self.publisher, self.bind = publisher, bind
        self._stop = threading.Event(); self._ready: queue.Queue[object] = queue.Queue(1)
        self._frames: queue.Queue[bytes] = queue.Queue(maxsize=1)
        self._frames_lock = threading.Lock(); self._latest_frame: bytes | None = None
        self._sessions: dict[str, _Session] = {}; self._ledgers: dict[str, _SessionLedger] = {}
        self._completions: queue.Queue[tuple[tuple[str, int], InteractionAppliedFrame | None, str | None]] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="URLab.PoseProducer", daemon=True)
        self._thread.start(); ready = self._ready.get(timeout=5)
        if isinstance(ready, BaseException): raise ready
        self.command_uri, self.publisher_uri = ready

    def submit_frame(self, frame: bytes) -> None:
        with self._frames_lock:
            try: self._frames.put_nowait(frame)
            except queue.Full:
                try: self._frames.get_nowait()
                except queue.Empty: pass
                self._frames.put_nowait(frame)

    def clear_frames(self) -> None:
        with self._frames_lock:
            try: self._frames.get_nowait()
            except queue.Empty: pass
            self._latest_frame = None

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
            next_repeat = 0.0
            while not self._stop.is_set():
                self._drain_completions()
                if dict(poller.poll(5)).get(rep, 0) & zmq.POLLIN:
                    rep.send(self._handle(bytes(rep.recv())))
                with self._frames_lock:
                    try: frame = self._frames.get_nowait()
                    except queue.Empty:
                        frame = self._latest_frame if time.monotonic() >= next_repeat else None
                    if frame is None: continue
                    pub.send_multipart([self.publisher.topic, frame])
                    self._latest_frame = frame; next_repeat = time.monotonic() + _ZMQ_REPEAT_INTERVAL_S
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
        ledger = self._ledgers.setdefault(request.session_id, _SessionLedger())
        cached = ledger.entries.get(request.request_id)
        if cached:
            return cached.encoded if cached.digest == digest else self._error(request, "request_id_conflict", "request id was reused")
        try:
            body = validate_request_body(request.op, request.body).to_builtin()
            if request.op == "pose_stream_describe":
                return self._result(request, self.publisher.describe())
            self._admit(ledger, request.request_id)
            if request.op == "data_select": encoded = self._result(request, self._select(session, body))
            elif request.op == "interaction_submit":
                replay = self.publisher._queue_interaction(body, key)
                if replay is None:
                    encoded = encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
                        request.request_id, request.op, ReplyKind.PENDING))
                    ledger.entries[request.request_id] = _LedgerEntry(digest, encoded, request, True)
                    return encoded
                encoded = self._completion(request, *replay)
            else: return self._error(request, "unknown_op", "operation is not served by streams")
            ledger.entries[request.request_id] = _LedgerEntry(digest, encoded, request); return encoded
        except _LedgerReject as exc:
            return self._error(request, exc.code, str(exc))
        except _InteractionReject as exc:
            return self._error(request, exc.code, str(exc))
        except (TypeError, ValueError, RuntimeError) as exc:
            code = "bad_request" if request.op == "interaction_submit" else "invalid_request"
            return self._error(request, code, str(exc))

    @staticmethod
    def _admit(ledger: _SessionLedger, request_id: int) -> None:
        """Reserve one ledger slot, retiring the oldest settled entries first."""
        if request_id <= ledger.retired:
            raise _LedgerReject("request_retired", "request id is below the retired watermark")
        if sum(1 for entry in ledger.entries.values() if entry.pending) >= generated.CONNECT_LIMITS["max_session_pending"]:
            raise _LedgerReject("request_capacity", "producer session has too many pending requests")
        high = max(ledger.high, request_id)
        retired = max(ledger.retired, high - generated.CONNECT_LIMITS["request_window"])
        retire = [rid for rid in ledger.entries if rid <= retired]
        ordered = sorted(rid for rid in ledger.entries if rid > retired)
        while len(ordered) >= _MAX_SESSION_ENTRIES:
            lowest = ordered.pop(0)
            if lowest >= request_id:
                raise _LedgerReject("request_capacity", "producer session ledger is full")
            retire.append(lowest); retired = max(retired, lowest)
        if any(ledger.entries[rid].pending for rid in retire):
            raise _LedgerReject("request_capacity", "a pending request blocks ledger retirement")
        for rid in retire: ledger.entries.pop(rid)
        ledger.retired, ledger.high = retired, high

    @staticmethod
    def _result(request: Any, result: Mapping[str, object]) -> bytes:
        return encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
            request.request_id, request.op, ReplyKind.RESULT, result=WireMap(tuple(result.items()))))

    @staticmethod
    def _completion(request: Any, applied: InteractionAppliedFrame | None, error: str | None) -> bytes:
        if applied is None:
            return encode_reply(ReplyEnvelope(2, request.boot_id, request.session_id,
                request.request_id, request.op, ReplyKind.ERROR,
                error=ReplyError(error or "apply_failed", "interaction was not applied", Execution.TERMINAL)))
        return PoseProducerService._result(request, {"status":"applied", "frame_id":applied.frame_id,
            "clock_epoch":applied.clock_epoch, "has_source_time":True, "source_time":applied.source_time})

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
        self._ledgers.pop(session_id, None)
        self.publisher._retire_interaction_session(session_id)

    def complete_interaction(self, key: tuple[str, int], applied: InteractionAppliedFrame | None,
                             error_code: str | None = None) -> None:
        self._completions.put((key, applied, error_code))

    def _drain_completions(self) -> None:
        while True:
            try: key, applied, error = self._completions.get_nowait()
            except queue.Empty: return
            ledger = self._ledgers.get(key[0])
            entry = ledger.entries.get(key[1]) if ledger else None
            if entry is None: continue
            ledger.entries[key[1]] = _LedgerEntry(entry.digest, self._completion(entry.request, applied, error), entry.request)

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
        self.region = ExactShmRegionOwner(shm_base or default_shm_base(), self.boot_id, max_payload_bytes)
        self.live_object = self.region.create_live_object(max_payload_bytes)
        self.shm_writer = LockedLatestFrameWriter(self.live_object, max_payload_bytes)
        self.generation = 0; self.source_revision: str | None = None; self.sequence = 0
        self._clock_epoch: int | None = None
        self._interaction_handler: InteractionOwnerHandler | None = None
        self._interaction_authority: InteractionAuthority | None = None
        self._interaction_source: InteractionSourceIdentity | None = None
        self._interaction_grants: dict[str, _GrantState] = {}
        self._interaction_queue: list[_QueuedInteraction] = []
        self._interaction_holds: list[_Hold] = []
        self._interaction_records: OrderedDict[str, _InteractionRecord] = OrderedDict()
        self._active_interactions: tuple[_QueuedInteraction, ...] = ()
        self._interaction_step_active = False
        self._interaction_cleanup: object | None = None
        self._interaction_active_handler: InteractionOwnerHandler | None = None
        self._state_lock = threading.RLock()
        self.service = PoseProducerService(self, bind=bind)

    def commit_source(self, source_revision: str) -> dict[str, object]:
        if not isinstance(source_revision, str) or not source_revision: raise ValueError("source_revision must be non-empty")
        with self._state_lock:
            if source_revision != self.source_revision:
                self._fail_queued("source_revision_conflict")
                self.generation += 1; self.sequence = 0; self.source_revision = source_revision
                if hasattr(self.shm_writer, "clear"): self.shm_writer.clear()
                self.service.clear_frames()
                self._interaction_source = None; self._clear_grants()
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
            {"kind":"shm_latest", **shm, "layout_version":LATEST_FRAME_LAYOUT_VERSION,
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
                self._clear_grants(); self._fail_queued("unsupported")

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
            self._interaction_source = source; self._clear_grants(); return source

    def revoke_interaction_source(self) -> None:
        with self._state_lock:
            self._interaction_source = None; self._clear_grants(); self._fail_queued("grant_invalid")

    def issue_interaction_grant(self, viewer_boot_id: str, ttl_s: float = 30.0) -> InteractionGrant:
        with self._state_lock:
            if not isinstance(viewer_boot_id,str) or not viewer_boot_id: raise ValueError("viewer_boot_id must be non-empty")
            if (isinstance(ttl_s,bool) or not isinstance(ttl_s,(int,float)) or
                    not math.isfinite(float(ttl_s)) or ttl_s <= 0 or ttl_s > 30):
                raise ValueError("ttl_s must be finite and in (0, 30]")
            if self._interaction_handler is None or self._interaction_authority is None or self._interaction_source is None:
                raise RuntimeError("interaction service is unsupported")
            control = self._interaction_authority.current_control_identity()
            if control is None: raise RuntimeError("control authority is unavailable")
            if self._clock_epoch is None: raise RuntimeError("pose clock epoch is unavailable")
            self._prune_expired_grants()
            if len(self._interaction_grants) >= _MAX_INTERACTION_GRANTS: raise RuntimeError("interaction grant capacity exceeded")
            token=secrets.token_hex(32); grant=InteractionGrant(token,self._interaction_source,viewer_boot_id,self._clock_epoch,float(ttl_s))
            self._interaction_grants[token]=_GrantState(grant,time.monotonic()+float(ttl_s),control); return grant

    def revoke_interaction_grant(self, grant_token: str) -> bool:
        """Revoke one grant; its held wrenches stop before the next step."""
        with self._state_lock:
            if self._interaction_grants.pop(grant_token,None) is None: return False
            self._interaction_holds=[hold for hold in self._interaction_holds if hold.grant_token != grant_token]
            return True

    @property
    def interaction_hold_count(self) -> int:
        with self._state_lock: return len(self._interaction_holds)

    @property
    def interaction_grant_count(self) -> int:
        with self._state_lock: return len(self._interaction_grants)

    def _queue_interaction(self, body: Mapping[str, Any], key: tuple[str,int]
                           ) -> tuple[InteractionAppliedFrame | None, str | None] | None:
        """Admit one submission. Returns a settled replay, or None while it is pending."""
        with self._state_lock:
            if self._interaction_handler is None or self._interaction_authority is None or self._interaction_source is None:
                raise _InteractionReject("unsupported", "interaction service is unsupported")
            raw=body["grant"]; src=raw["source"]
            grant=InteractionGrant(raw["grant_token"],InteractionSourceIdentity(src["producer_boot_id"],src["stream_id"],src["stream_generation"],src["source_revision"]),raw["viewer_boot_id"],raw["clock_epoch"],raw["expires_in_s"])
            wrench=InteractionWrench.from_wire(body["wrench"])
            identity=(f"i:{grant.grant_token}:{wrench.interaction_id}" if wrench.interaction_id
                      else f"t:{key[0]}:{key[1]}")
            record=self._interaction_records.get(identity)
            if record is not None:
                if record.grant_token != grant.grant_token or record.wrench != wrench:
                    raise _InteractionReject("interaction_conflict", "interaction_id was reused with a different wrench")
                if record.result is not None: return record.result
                if key not in record.waiters: record.waiters.append(key)
                return None
            state=self._interaction_grants.get(grant.grant_token)
            if (state is None or state.grant.source != grant.source or
                    state.grant.viewer_boot_id != grant.viewer_boot_id or state.grant.clock_epoch != grant.clock_epoch):
                if state is not None and (grant.source != self._interaction_source or grant.clock_epoch != self._clock_epoch):
                    raise _InteractionReject("source_revision_conflict", "interaction source or epoch is stale")
                raise _InteractionReject("grant_invalid", "interaction grant is invalid or revoked")
            code=self._grant_error(grant.grant_token, self._interaction_authority.current_control_identity())
            if code == "grant_expired":
                self._interaction_grants.pop(grant.grant_token,None); raise _InteractionReject(code, "interaction grant expired")
            if code == "source_revision_conflict": raise _InteractionReject(code, "interaction source or epoch is stale")
            if code is not None: raise _InteractionReject(code, "interaction control is stale")
            if len(self._interaction_queue) >= _MAX_INTERACTION_QUEUE:
                raise _InteractionReject("service_unavailable", "interaction queue capacity exceeded")
            if wrench.duration_s > 0 and wrench.channel is None:
                holding=len(self._interaction_holds)+sum(1 for item in self._interaction_queue if item.wrench.duration_s > 0)
                if holding >= _MAX_INTERACTION_HOLDS:
                    raise _InteractionReject("service_unavailable", "interaction hold capacity exceeded")
            self._interaction_records[identity]=_InteractionRecord(grant.grant_token,wrench,[key])
            self._interaction_queue.append(_QueuedInteraction(identity,secrets.token_hex(16),grant.grant_token,wrench))
            return None

    def before_authoritative_step(self, source_time: float | None = None) -> int:
        """Stage this step's contributions with the handler; returns how many were staged.

        ``source_time`` is the simulation time at the start of the step (``data.time``)
        and is what held wrenches measure ``duration_s`` against; without it a
        monotonic wall clock is used. Follow with ``after_authoritative_step`` once
        the step has run, or ``abort_authoritative_step`` if it did not.
        """
        now=time.monotonic() if source_time is None else float(source_time)
        with self._state_lock:
            if self._interaction_step_active: raise RuntimeError("interaction step is already active")
            queued=tuple(self._interaction_queue); self._interaction_queue.clear()
            handler=self._interaction_handler
            control = self._interaction_authority.current_control_identity() if self._interaction_authority else None
            batch_values=[]
            for item in queued:
                code=self._grant_error(item.grant_token, control)
                if code is None and handler is None: code="unsupported"
                if code is None and not handler.validate_target(item.wrench.body_index): code="target_invalid"
                if code is not None: self._finish_interaction(item.identity,None,code)
                else: batch_values.append(item)
            batch=tuple(batch_values)
            replaced={(item.grant_token,item.wrench.channel) for item in batch if item.wrench.channel is not None}
            self._interaction_holds=[hold for hold in self._interaction_holds
                if now + _HOLD_TIME_TOLERANCE < hold.end_time
                and self._grant_error(hold.grant_token, control) is None
                and (hold.grant_token, hold.wrench.channel) not in replaced]
            applications=tuple((hold.application_id,hold.wrench) for hold in self._interaction_holds)
            applications+=tuple((item.application_id,item.wrench) for item in batch)
            if not applications or handler is None: return 0
            try: cleanup=handler.begin_next_step(applications)
            except Exception:
                for item in batch: self._finish_interaction(item.identity,None,"apply_failed")
                return 0
            for item in batch:
                if item.wrench.duration_s > 0 and len(self._interaction_holds) < _MAX_INTERACTION_HOLDS:
                    self._interaction_holds.append(_Hold(item.grant_token,item.application_id,item.wrench,now+item.wrench.duration_s))
            self._active_interactions=batch; self._interaction_cleanup=cleanup
            self._interaction_active_handler=handler; self._interaction_step_active=True
            return len(applications)

    def after_authoritative_step(self, applied_frame: InteractionAppliedFrame | None) -> None:
        with self._state_lock:
            batch=self._active_interactions; cleanup=self._interaction_cleanup
            active_handler=self._interaction_active_handler; active=self._interaction_step_active
            self._active_interactions=(); self._interaction_cleanup=None; self._interaction_active_handler=None
            self._interaction_step_active=False
            if not active: return
            try:
                if active_handler is not None: active_handler.finish_next_step(cleanup)
            finally:
                for item in batch: self._finish_interaction(item.identity,applied_frame,
                    None if applied_frame is not None else "apply_failed")

    def abort_authoritative_step(self) -> None:
        """Undo a staged step that did not run; its new submissions fail with apply_failed."""
        self.after_authoritative_step(None)

    def _grant_error(self, grant_token: str, control: object) -> str | None:
        state=self._interaction_grants.get(grant_token)
        if state is None: return "grant_invalid"
        if time.monotonic() >= state.deadline: return "grant_expired"
        if state.grant.source != self._interaction_source or state.grant.clock_epoch != self._clock_epoch:
            return "source_revision_conflict"
        if control is None or state.control_identity != control: return "grant_invalid"
        return None

    def _prune_expired_grants(self) -> None:
        now=time.monotonic()
        expired=[token for token,state in self._interaction_grants.items() if now >= state.deadline]
        for token in expired: self._interaction_grants.pop(token)
        if expired:
            self._interaction_holds=[hold for hold in self._interaction_holds if hold.grant_token not in expired]

    def _clear_grants(self) -> None:
        self._interaction_grants.clear(); self._interaction_holds.clear()
        for identity in [identity for identity,record in self._interaction_records.items() if record.result is not None]:
            self._interaction_records.pop(identity)

    def _finish_interaction(self, identity: str, applied: InteractionAppliedFrame | None, code: str | None) -> None:
        record=self._interaction_records.get(identity)
        if record is None or record.result is not None: return
        record.result=(applied,code); waiters=record.waiters; record.waiters=[]
        self._interaction_records.move_to_end(identity)
        for key in waiters: self.service.complete_interaction(key,applied,code)
        settled=[identity for identity,record in self._interaction_records.items() if record.result is not None]
        for stale in settled[:max(0,len(settled)-_MAX_RETAINED_INTERACTIONS)]: self._interaction_records.pop(stale)

    def _retire_interaction_session(self, session_id: str) -> None:
        with self._state_lock:
            for record in self._interaction_records.values():
                record.waiters=[key for key in record.waiters if key[0] != session_id]
            orphaned={identity for identity,record in self._interaction_records.items()
                      if record.result is None and not record.waiters}
            self._interaction_queue=[item for item in self._interaction_queue if item.identity not in orphaned]
            for identity in orphaned:
                if not any(item.identity == identity for item in self._active_interactions):
                    self._interaction_records.pop(identity)

    def _fail_queued(self, code: str) -> None:
        queued=self._interaction_queue; self._interaction_queue=[]
        for item in queued: self._finish_interaction(item.identity,None,code)

    def close(self) -> None:
        self.service.close(); self.shm_writer.close(); self.live_object.close(); self.region.close()
