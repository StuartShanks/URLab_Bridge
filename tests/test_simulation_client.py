from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from urlab_client import SimulationClient
from urlab_client._wire.request_envelope import (
    RequestEnvelope,
    WireMap,
    encode_request,
    normalize_value,
)
from urlab_client.connection import Connection, PendingResult, RequestTicket
from urlab_client.simulation_client import ControlClaimResult, SimulationControlHandle
from urlab_client.interaction import InteractionGrant, InteractionSourceIdentity


class FakeConnection:
    """Bounded composition seam: established metadata plus one-attempt rpc."""

    def __init__(
        self,
        *,
        boot_id: str = "boot-a",
        session_id: str = "session-a",
        services: tuple[str, ...] = ("simulation",),
    ) -> None:
        self.metadata = SimpleNamespace(
            boot_id=boot_id,
            session_id=session_id,
            services=services,
        )
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.results: dict[str, Any] = {}
        self.pending_ops: set[str] = set()
        self.errors: dict[str, BaseException] = {}
        self.explicit_collections: list[RequestTicket] = []
        self.closed = False
        self._next_request_id = 1
        self._ticket_owner = object()

    def rpc(self, op: str, body: Any) -> Any:
        if self.closed:
            raise RuntimeError("connection is closed")
        self.calls.append((op, dict(body)))
        if op in self.errors:
            raise self.errors[op]
        if op in self.pending_ops:
            wire_body = WireMap(tuple(dict(body).items()))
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
                        body=wire_body,
                    )
                ),
                _owner=self._ticket_owner,
                _state=object(),  # unused by this bounded composition fake
            )
            self._next_request_id += 1
            return PendingResult(ticket)
        return self.results.get(op, {"op": f"{op}_ok"})

    def execute(self, ticket: RequestTicket) -> dict[str, Any]:
        self.explicit_collections.append(ticket)
        return self.results.get(ticket.op, {"op": f"{ticket.op}_ok"})


def claim_reply(*, token: str = "secret-control-token", generation: int = 7) -> dict[str, Any]:
    return {
        "control": {"token": token, "model_generation": generation},
        "status": {
            "claimed": True,
            "model_generation": generation,
            "source_kind": "compiled_model",
            "ttl_s": 30.0,
            "expires": 1234.5,
            "seconds_remaining": 30.0,
            "control_revision": 4,
        },
    }


def claimed_client(
    connection: FakeConnection | None = None,
) -> tuple[FakeConnection, SimulationClient, SimulationControlHandle]:
    connection = connection or FakeConnection()
    connection.results["simulation_claim_control"] = claim_reply()
    client = SimulationClient(connection)  # type: ignore[arg-type]
    result = client.claim_control(7)
    assert isinstance(result, ControlClaimResult)
    return connection, client, result.control


def test_constructor_is_passive_and_requires_advertised_service() -> None:
    connection = FakeConnection()
    client = SimulationClient(connection)  # type: ignore[arg-type]
    assert client.connection is connection
    assert connection.calls == []

    with pytest.raises(RuntimeError, match="does not advertise"):
        SimulationClient(FakeConnection(services=("render",)))  # type: ignore[arg-type]


def test_camera_stream_configuration_uses_exact_control_proof() -> None:
    connection, client, control = claimed_client()
    client.configure_camera_stream(control, "hero", enabled=True, rate_hz=15)
    assert connection.calls[-1] == ("simulation_camera_stream_configure", {
        "model_generation": 7, "control_token": "secret-control-token",
        "camera_name": "hero", "enabled": True, "rate_hz": 15.0})
    client.configure_camera_stream(control, "hero", enabled=False)
    assert "rate_hz" not in connection.calls[-1][1]
    with pytest.raises(ValueError, match="positive"):
        client.configure_camera_stream(control, "hero", enabled=True, rate_hz=0)


def test_interaction_grant_issue_and_revoke_use_exact_control_and_source() -> None:
    connection, client, control = claimed_client()
    source=InteractionSourceIdentity("producer","poses",3,"revision")
    connection.results["simulation_interaction_grant_issue"]={"grant":{
        "grant_token":"grant","source":source.to_wire(),"viewer_boot_id":"viewer",
        "clock_epoch":4,"expires_in_s":20.0}}
    grant=client.issue_interaction_grant(control,source,"viewer",20)
    assert isinstance(grant,InteractionGrant)
    assert connection.calls[-1] == ("simulation_interaction_grant_issue",{
        "model_generation":7,"control_token":"secret-control-token","source":source.to_wire(),
        "viewer_boot_id":"viewer","ttl_s":20.0})
    client.revoke_interaction_grant(control,grant)
    assert connection.calls[-1] == ("simulation_interaction_grant_revoke",{
        "model_generation":7,"control_token":"secret-control-token",
        "grant_token":"grant","source":source.to_wire()})
    with pytest.raises(ValueError,match="30"): client.issue_interaction_grant(control,source,"viewer",31)


def test_reads_use_exact_ops_and_bodies_without_lifecycle_side_effects() -> None:
    connection = FakeConnection()
    describe = {"model": {"generation": 7}, "joints": []}
    connection.results["simulation_describe"] = describe
    client = SimulationClient(connection)  # type: ignore[arg-type]

    assert client.describe() is describe
    client.observe()
    client.capture_state(0x11)
    client.control_status()
    client.clock_status()
    assert connection.calls == [
        ("simulation_describe", {}),
        ("simulation_observe", {}),
        ("simulation_capture_state", {"mask": 0x11}),
        ("simulation_control_status", {}),
        ("simulation_clock_status", {}),
    ]


def test_finished_claim_is_typed_and_token_is_not_in_repr() -> None:
    connection, client, handle = claimed_client()
    assert handle.model_generation == 7
    assert "secret-control-token" not in repr(handle)
    assert connection.calls == [
        ("simulation_claim_control", {"model_generation": 7, "ttl_s": 30.0})
    ]

    result = client.claim_control(7, ttl_s=2)
    assert isinstance(result, ControlClaimResult)
    assert result.status["control_revision"] == 4


def test_clock_mode_is_explicit_and_uses_control_identity() -> None:
    connection, client, handle = claimed_client()
    clock = {
        "mode": "freerun",
        "model_generation": 7,
        "time_step_s": 0.01,
        "accumulated_debt_s": 0.0,
        "dropped_time_s": 0.0,
        "dropped_step_count": 0,
        "max_steps_per_advance": 64,
        "max_retained_debt_s": 0.25,
    }
    connection.results["simulation_set_clock"] = {"changed": True, "clock": clock}
    assert client.set_clock(handle, "freerun")["clock"] is clock
    assert connection.calls[-1] == (
        "simulation_set_clock",
        {
            "model_generation": 7,
            "control_token": "secret-control-token",
            "mode": "freerun",
        },
    )
    with pytest.raises(ValueError, match="exactly 'stepped' or 'freerun'"):
        client.set_clock(handle, "statepushed")


def test_clock_status_result_is_the_direct_exact_tagged_map() -> None:
    clock = {
        "mode": "stepped",
        "model_generation": 0,
        "time_step_s": 0.0,
        "accumulated_debt_s": 0.0,
        "dropped_time_s": 0.0,
        "dropped_step_count": 0,
        "max_steps_per_advance": 64,
        "max_retained_debt_s": 0.25,
    }
    Connection._validate_typed_result(
        "simulation_clock_status", normalize_value(clock)
    )
    with pytest.raises(ValueError, match="tagged field mode"):
        Connection._validate_typed_result(
            "simulation_clock_status", normalize_value({"clock": clock})
        )


def test_control_methods_emit_exact_vector_and_state_bodies() -> None:
    connection, client, handle = claimed_client()
    state = {
        "model": {"generation": 7},
        "clock_epoch": 2,
        "mask": 3,
        "scalar": "float64",
        "complete_checkpoint": True,
        "state_size": 2,
        "state": (0.25, -0.5),
    }

    client.renew_control(handle, ttl_s=5)
    client.release_control(handle)
    client.set_control(handle, (1, -2.5))
    client.set_actuators(handle, {"arm": (0, 1.5), "gripper": [0.25]})
    client.step(handle, count=3)
    client.reset(handle)
    client.apply_state(handle, state)
    client.forward(handle)

    base = {"model_generation": 7, "control_token": "secret-control-token"}
    assert connection.calls[1:] == [
        ("simulation_renew_control", {**base, "ttl_s": 5.0}),
        ("simulation_release_control", base),
        ("simulation_set_control", {**base, "ctrl": [1.0, -2.5]}),
        (
            "simulation_set_actuators",
            {
                **base,
                "actuators": [
                    {"name": "arm", "values": [0.0, 1.5]},
                    {"name": "gripper", "values": [0.25]},
                ],
            },
        ),
        ("simulation_step", {**base, "count": 3}),
        ("simulation_reset", base),
        ("simulation_apply_state", {**base, "state": state}),
        ("simulation_forward", base),
    ]


@pytest.mark.parametrize("value", [True, 0, -1, 1.5])
def test_positive_integer_fields_reject_bool_noninteger_and_nonpositive(value: Any) -> None:
    connection = FakeConnection()
    client = SimulationClient(connection)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        client.claim_control(value)
    assert connection.calls == []


def test_vectors_ttl_mask_and_counts_are_finite_and_dimensioned() -> None:
    connection, client, handle = claimed_client()
    client.set_control(handle, [])
    client.set_actuators(handle, {"zero_width": []})
    assert connection.calls[-2:] == [
        (
            "simulation_set_control",
            {
                "model_generation": 7,
                "control_token": "secret-control-token",
                "ctrl": [],
            },
        ),
        (
            "simulation_set_actuators",
            {
                "model_generation": 7,
                "control_token": "secret-control-token",
                "actuators": [{"name": "zero_width", "values": []}],
            },
        ),
    ]
    before = len(connection.calls)
    invalid_calls = [
        lambda: client.capture_state(1 << 32),
        lambda: client.renew_control(handle, ttl_s=float("nan")),
        lambda: client.renew_control(handle, ttl_s=301),
        lambda: client.step(handle, count=0),
        lambda: client.step(handle, count=1025),
        lambda: client.set_control(handle, [1.0, float("inf")]),
        lambda: client.set_actuators(handle, {"arm": 1.0}),
        lambda: client.set_actuators(handle, {"": [1.0]}),
        lambda: client.apply_state(handle, [1.0, 2.0]),
    ]
    for invoke in invalid_calls:
        with pytest.raises((TypeError, ValueError)):
            invoke()
    assert len(connection.calls) == before


def test_foreign_closed_and_reconnected_connections_reject_handles() -> None:
    first, first_client, handle = claimed_client()
    second = FakeConnection(boot_id="boot-b", session_id="session-b")
    second_client = SimulationClient(second)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="different Connection"):
        second_client.release_control(handle)
    assert second.calls == []

    first.closed = True
    with pytest.raises(RuntimeError, match="closed"):
        first_client.step(handle)
    assert len(first.calls) == 1

    first.closed = False
    first.metadata = replace_metadata(first.metadata, boot_id="new-boot", session_id="new-session")
    with pytest.raises(RuntimeError, match="changed"):
        first_client.release_control(handle)
    assert len(first.calls) == 1


def replace_metadata(metadata: SimpleNamespace, **changes: Any) -> SimpleNamespace:
    values = vars(metadata).copy()
    values.update(changes)
    return SimpleNamespace(**values)


def test_pending_and_uncertain_results_are_returned_or_raised_once() -> None:
    pending_connection = FakeConnection()
    pending_connection.pending_ops.add("simulation_claim_control")
    pending_connection.results["simulation_claim_control"] = claim_reply()
    pending_client = SimulationClient(pending_connection)  # type: ignore[arg-type]
    pending = pending_client.claim_control(7)
    assert isinstance(pending, PendingResult)
    assert len(pending_connection.calls) == 1
    assert pending_connection.explicit_collections == []

    collected = pending_client.collect_claim(pending)
    assert isinstance(collected, ControlClaimResult)
    assert collected.control.model_generation == 7
    assert pending_connection.explicit_collections == [pending.ticket]
    assert len(pending_connection.calls) == 1

    uncertain, uncertain_client, handle = claimed_client()
    uncertain.errors["simulation_step"] = RuntimeError("outcome unknown")
    with pytest.raises(RuntimeError, match="outcome unknown"):
        uncertain_client.step(handle)
    assert [op for op, _ in uncertain.calls].count("simulation_step") == 1


def test_real_connection_exposes_permanent_closed_state() -> None:
    connection = Connection("tcp://127.0.0.1:1")
    try:
        assert connection.closed is False
    finally:
        connection.close()
    assert connection.closed is True
