"""Explicit client for an already-advertised URLab simulation service.

The wrapper is deliberately passive: constructing it does not connect, claim
control, select a clock, start PIE, retry, or wait for pending work. A caller
supplies an established :class:`Connection` and retains its lifecycle.
"""

from __future__ import annotations

import math
from numbers import Real
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from ._wire.request_envelope import decode_request
from .connection import Connection, PendingResult
from .interaction import InteractionGrant, InteractionSourceIdentity


SimulationReply = Mapping[str, Any] | PendingResult


@dataclass(frozen=True, slots=True)
class SimulationControlHandle:
    """A control lease bound to one exact Connection boot/session.

    The token is intentionally absent from ``repr``. Handles are accepted only
    by a client using the same live Connection object and unchanged identity.
    """

    model_generation: int
    _control_token: str = field(repr=False)
    _connection: object = field(repr=False, compare=False)
    _boot_id: str = field(repr=False)
    _session_id: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ControlClaimResult:
    """Typed result of a completed control claim."""

    control: SimulationControlHandle
    status: Mapping[str, Any]


class SimulationClient:
    """Simulation operations over one caller-owned, connected ``Connection``."""

    __slots__ = ("_connection", "_boot_id", "_session_id")

    def __init__(self, connection: Connection) -> None:
        if connection.closed:
            raise RuntimeError("connection is closed")
        metadata = connection.metadata
        if "simulation" not in metadata.services:
            raise RuntimeError("connection does not advertise the simulation service")
        self._connection = connection
        self._boot_id = metadata.boot_id
        self._session_id = metadata.session_id

    @property
    def connection(self) -> Connection:
        """The caller-owned connection. Closing it invalidates this client."""

        return self._connection

    def describe(self) -> SimulationReply:
        return self._rpc("simulation_describe", {})

    def observe(self) -> SimulationReply:
        return self._rpc("simulation_observe", {})

    def capture_state(self, mask: int) -> SimulationReply:
        return self._rpc("simulation_capture_state", {"mask": _positive_uint32(mask, "mask")})

    def control_status(self) -> SimulationReply:
        return self._rpc("simulation_control_status", {})

    def clock_status(self) -> SimulationReply:
        """Read clock mode/status without claiming control or advancing time."""

        return self._rpc("simulation_clock_status", {})

    def claim_control(
        self, model_generation: int, ttl_s: float = 30
    ) -> ControlClaimResult | PendingResult:
        generation = _positive_int(model_generation, "model_generation")
        reply = self._rpc(
            "simulation_claim_control",
            {"model_generation": generation, "ttl_s": _ttl(ttl_s)},
        )
        if isinstance(reply, PendingResult):
            return reply
        return self._claim_result(reply, generation)

    def collect_claim(self, pending: PendingResult) -> ControlClaimResult | PendingResult:
        """Attempt the same pending claim ticket once and convert a finished result.

        This neither waits nor creates a request. If the server still reports
        pending, the same ``PendingResult`` shape is returned for another
        caller-directed attempt.
        """

        if not isinstance(pending, PendingResult):
            raise TypeError("pending must be a PendingResult")
        ticket = pending.ticket
        if ticket.op != "simulation_claim_control":
            raise ValueError("pending ticket is not a simulation_claim_control request")
        self._validate_live_identity()
        decoded = decode_request(ticket.payload)
        generation = _positive_int(
            decoded.body.get("model_generation"), "model_generation"
        )
        reply = self._connection.execute(ticket)
        if isinstance(reply, PendingResult):
            return reply
        return self._claim_result(reply, generation)

    def renew_control(
        self, handle: SimulationControlHandle, ttl_s: float = 30
    ) -> SimulationReply:
        body = self._controlled_body(handle)
        body["ttl_s"] = _ttl(ttl_s)
        return self._rpc("simulation_renew_control", body)

    def release_control(self, handle: SimulationControlHandle) -> SimulationReply:
        return self._rpc("simulation_release_control", self._controlled_body(handle))

    def configure_camera_stream(
        self,
        handle: SimulationControlHandle,
        camera_name: str,
        *,
        enabled: bool,
        rate_hz: float | None = None,
    ) -> SimulationReply:
        """Explicitly configure one baseline camera output for this model generation."""
        if not isinstance(camera_name, str) or not camera_name:
            raise ValueError("camera_name must be a non-empty string")
        if type(enabled) is not bool:
            raise ValueError("enabled must be bool")
        body = self._controlled_body(handle)
        body.update(camera_name=camera_name, enabled=enabled)
        if rate_hz is not None:
            body["rate_hz"] = _positive_finite(rate_hz, "rate_hz")
        return self._rpc("simulation_camera_stream_configure", body)

    def issue_interaction_grant(self, handle: SimulationControlHandle,
                                source: InteractionSourceIdentity,
                                viewer_boot_id: str, ttl_s: float = 30.0
                                ) -> InteractionGrant | PendingResult:
        if not isinstance(source, InteractionSourceIdentity):
            raise TypeError("source must be InteractionSourceIdentity")
        if not isinstance(viewer_boot_id, str) or not viewer_boot_id:
            raise ValueError("viewer_boot_id must be non-empty")
        ttl=_ttl(ttl_s)
        if ttl > 30: raise ValueError("interaction ttl_s must be at most 30 seconds")
        body=self._controlled_body(handle)
        body.update(source=source.to_wire(),viewer_boot_id=viewer_boot_id,ttl_s=ttl)
        reply=self._rpc("simulation_interaction_grant_issue",body)
        if isinstance(reply,PendingResult): return reply
        raw=reply.get("grant")
        if not isinstance(raw,Mapping): raise ValueError("grant issue returned invalid result")
        return InteractionGrant.from_wire(raw)

    def collect_interaction_grant(self, pending: PendingResult) -> InteractionGrant | PendingResult:
        if not isinstance(pending,PendingResult) or pending.ticket.op != "simulation_interaction_grant_issue":
            raise ValueError("pending must be simulation_interaction_grant_issue")
        self._validate_live_identity(); reply=self._connection.execute(pending.ticket)
        if isinstance(reply,PendingResult): return reply
        raw=reply.get("grant")
        if not isinstance(raw,Mapping): raise ValueError("grant issue returned invalid result")
        return InteractionGrant.from_wire(raw)

    def revoke_interaction_grant(self, handle: SimulationControlHandle,
                                 grant: InteractionGrant) -> SimulationReply:
        if not isinstance(grant,InteractionGrant): raise TypeError("grant must be InteractionGrant")
        body=self._controlled_body(handle)
        body.update(grant_token=grant.grant_token,source=grant.source.to_wire())
        return self._rpc("simulation_interaction_grant_revoke",body)

    def set_clock(
        self, handle: SimulationControlHandle, mode: str
    ) -> SimulationReply:
        if type(mode) is not str or mode not in {"stepped", "freerun"}:
            raise ValueError("mode must be exactly 'stepped' or 'freerun'")
        body = self._controlled_body(handle)
        body["mode"] = mode
        return self._rpc("simulation_set_clock", body)

    def set_control(
        self, handle: SimulationControlHandle, ctrl: Iterable[float]
    ) -> SimulationReply:
        body = self._controlled_body(handle)
        body["ctrl"] = _finite_vector(ctrl, "ctrl")
        return self._rpc("simulation_set_control", body)

    def set_actuators(
        self,
        handle: SimulationControlHandle,
        actuators: Mapping[str, Iterable[float]],
    ) -> SimulationReply:
        if not isinstance(actuators, Mapping):
            raise TypeError("actuators must be a mapping of names to vectors")
        updates: list[dict[str, Any]] = []
        for name, values in actuators.items():
            if not isinstance(name, str) or not name:
                raise ValueError("actuator names must be non-empty strings")
            updates.append({"name": name, "values": _finite_vector(values, f"actuators[{name!r}]")})
        body = self._controlled_body(handle)
        body["actuators"] = updates
        return self._rpc("simulation_set_actuators", body)

    def step(self, handle: SimulationControlHandle, count: int = 1) -> SimulationReply:
        body = self._controlled_body(handle)
        body["count"] = _bounded_count(count)
        return self._rpc("simulation_step", body)

    def reset(self, handle: SimulationControlHandle) -> SimulationReply:
        return self._rpc("simulation_reset", self._controlled_body(handle))

    def apply_state(
        self, handle: SimulationControlHandle, state: Mapping[str, Any]
    ) -> SimulationReply:
        if not isinstance(state, Mapping):
            raise TypeError("state must be the exact mapping returned by capture_state")
        body = self._controlled_body(handle)
        body["state"] = state
        return self._rpc("simulation_apply_state", body)

    def forward(self, handle: SimulationControlHandle) -> SimulationReply:
        return self._rpc("simulation_forward", self._controlled_body(handle))

    def _rpc(self, op: str, body: Mapping[str, Any]) -> SimulationReply:
        self._validate_live_identity()
        # Connection.rpc validates against the generated protocol schema and
        # performs exactly one prepared ticket attempt. Pending stays explicit.
        return self._connection.rpc(op, body)

    def _controlled_body(self, handle: SimulationControlHandle) -> dict[str, Any]:
        if not isinstance(handle, SimulationControlHandle):
            raise TypeError("handle must be a SimulationControlHandle")
        if handle._connection is not self._connection:
            raise ValueError("control handle belongs to a different Connection")
        self._validate_live_identity()
        if handle._boot_id != self._boot_id or handle._session_id != self._session_id:
            raise ValueError("control handle identity does not match this simulation session")
        return {
            "model_generation": handle.model_generation,
            "control_token": handle._control_token,
        }

    def _validate_live_identity(self) -> None:
        if self._connection.closed:
            raise RuntimeError("connection is closed")
        metadata = self._connection.metadata
        if metadata.boot_id != self._boot_id or metadata.session_id != self._session_id:
            raise RuntimeError("Connection boot/session changed; create a new SimulationClient")
        if "simulation" not in metadata.services:
            raise RuntimeError("Connection no longer advertises the simulation service")

    def _claim_result(
        self, reply: Mapping[str, Any], requested_generation: int
    ) -> ControlClaimResult:
        control = reply.get("control")
        status = reply.get("status")
        if not isinstance(control, Mapping) or not isinstance(status, Mapping):
            raise ValueError("claim_control result must contain control and status mappings")
        token = control.get("token")
        if not isinstance(token, str) or not token:
            raise ValueError("claim_control returned an invalid control token")
        generation = _positive_int(control.get("model_generation"), "control.model_generation")
        if generation != requested_generation:
            raise ValueError("claim_control returned a different model generation")
        handle = SimulationControlHandle(
            model_generation=generation,
            _control_token=token,
            _connection=self._connection,
            _boot_id=self._boot_id,
            _session_id=self._session_id,
        )
        frozen_status = (
            status
            if isinstance(status, MappingProxyType)
            else MappingProxyType(dict(status))
        )
        return ControlClaimResult(control=handle, status=frozen_status)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_uint32(value: Any, name: str) -> int:
    result = _positive_int(value, name)
    if result > (1 << 32) - 1:
        raise ValueError(f"{name} must fit an unsigned 32-bit integer")
    return result


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _ttl(value: Any) -> float:
    result = _positive_finite(value, "ttl_s")
    if result > 300:
        raise ValueError("ttl_s must be at most 300 seconds")
    return result


def _bounded_count(value: Any) -> int:
    result = _positive_int(value, "count")
    if result > 1024:
        raise ValueError("count must be between 1 and 1024")
    return result


def _finite_vector(values: Any, name: str) -> list[float]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a vector, not a scalar")
    result: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name}[{index}] must be a finite number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be a finite number")
        result.append(number)
    return result


__all__ = [
    "ControlClaimResult",
    "SimulationClient",
    "SimulationControlHandle",
    "SimulationReply",
]
