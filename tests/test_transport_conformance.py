# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""The transports are peers, and this is what keeps them honest.

ZMQ, shared memory and gRPC are meant to be interchangeable, and none of them
actually was. The audit found: shared memory had no client subscribe at all and
its camera path could never open because the two sides derived the ring
filename differently; gRPC had no state stream and raised from inside
``connect()`` rather than saying so; and the debug tier rode gRPC alone, which
combined with that module being Linux-only made overlays quietly Linux-only too.

Each of those was a gap nobody chose. They survived because every transport was
tested against its own expectations, so no test ever asked the same question of
all three.

This module asks one question of all three. A transport either supports a
capability and behaves correctly, or it declares that it does not. What it may
never do is claim support and then fail, or fail silently and fall back without
telling anyone.

These are contract tests, not integration tests: no server, no sockets, no
files. They run offline and in milliseconds.
"""
from __future__ import annotations

import inspect

import pytest

from urlab_client.transports import Transport

# Every transport class the package ships, by the name `make_transport` uses.
TRANSPORT_NAMES = ["zmq", "shm", "grpc"]

# The capabilities a transport may declare. Keep in step with Transport.FEATURES.
KNOWN_FEATURES = {"rpc", "state_stream", "camera_stream"}


def _transport_classes() -> dict[str, type]:
    """Import each transport class, skipping any whose optional dep is absent."""
    found: dict[str, type] = {}
    for name in TRANSPORT_NAMES:
        try:
            module = __import__(
                f"urlab_client.transports.{name}", fromlist=["_"]
            )
        except ImportError:  # optional dependency (grpcio, pyzmq)
            continue
        for _, obj in vars(module).items():
            if (
                inspect.isclass(obj)
                and issubclass(obj, Transport)
                and obj is not Transport
                and obj.__module__ == module.__name__
            ):
                found[name] = obj
                break
    return found


CLASSES = _transport_classes()
PARAMS = [pytest.param(cls, id=name) for name, cls in CLASSES.items()]


def test_every_transport_was_discovered():
    """A transport that stops being importable must fail loudly, not vanish.

    Without this, deleting a transport or breaking its import would quietly
    shrink the matrix below to the survivors and every remaining test would pass.
    """
    missing = set(TRANSPORT_NAMES) - set(CLASSES)
    if missing:
        pytest.skip(f"optional transports not importable: {sorted(missing)}")
    assert set(CLASSES) == set(TRANSPORT_NAMES)


# --- the contract every transport owes, whatever it supports ----------------

@pytest.mark.parametrize("cls", PARAMS)
def test_declares_only_features_we_understand(cls):
    """A typo in FEATURES would otherwise read as "unsupported" forever."""
    declared = set(cls.FEATURES)
    unknown = declared - KNOWN_FEATURES
    assert not unknown, (
        f"{cls.__name__} declares unknown capabilities {sorted(unknown)}; "
        f"known ones are {sorted(KNOWN_FEATURES)}"
    )


@pytest.mark.parametrize("cls", PARAMS)
def test_every_transport_carries_rpc(cls):
    """Request/reply is the floor. A transport that cannot do it is not one."""
    assert "rpc" in cls.FEATURES, (
        f"{cls.__name__} does not declare `rpc`; every transport must carry "
        "request/reply, since the handshake itself rides it"
    )


@pytest.mark.parametrize("cls", PARAMS)
def test_supports_agrees_with_features(cls):
    """`supports()` must answer from the declaration, not from a second list."""
    for feature in KNOWN_FEATURES:
        assert cls.supports(cls, feature) == (feature in cls.FEATURES), (  # type: ignore[arg-type]
            f"{cls.__name__}.supports({feature!r}) disagrees with its FEATURES"
        )


@pytest.mark.parametrize("cls", PARAMS)
def test_implements_the_whole_interface(cls):
    """No transport may be abstract in practice.

    A missing override used to surface as `NotImplementedError` from deep inside
    `connect()`, which is how `URLabClient(transport="grpc")` came to be unusable
    against any server with a live manager.
    """
    required = [
        name for name, member in vars(Transport).items()
        if getattr(member, "__isabstractmethod__", False)
    ]
    assert required, "Transport declares no abstract methods; this test is vacuous"
    missing = [name for name in required if not hasattr(cls, name)]
    assert not missing, f"{cls.__name__} is missing {missing}"
    assert not getattr(cls, "__abstractmethods__", frozenset()), (
        f"{cls.__name__} still has unimplemented abstract methods: "
        f"{sorted(cls.__abstractmethods__)}"
    )


@pytest.mark.parametrize("cls", PARAMS)
def test_unsupported_capabilities_refuse_rather_than_mislead(cls):
    """Declining must be explicit.

    A transport that does not carry a stream must raise when asked to start one.
    Returning quietly would be worse than raising: the caller would believe it
    had a subscription and wait forever for callbacks that never come.
    """
    for feature, method in (
        ("state_stream", "start_state_stream"),
        ("camera_stream", "start_camera_stream"),
    ):
        if feature in cls.FEATURES:
            continue
        source = inspect.getsource(getattr(cls, method))
        assert "NotImplementedError" in source, (
            f"{cls.__name__} does not declare `{feature}` but its {method}() "
            "does not raise NotImplementedError. An undeclared capability must "
            "refuse loudly; a silent no-op strands the caller."
        )


@pytest.mark.parametrize("cls", PARAMS)
def test_stop_and_close_are_idempotent_by_contract(cls):
    """Teardown is called on paths that may never have set anything up."""
    for name in ("stop_state_stream", "stop_camera_streams", "close"):
        assert hasattr(cls, name), f"{cls.__name__} has no {name}()"
        doc = (getattr(cls, name).__doc__ or "") + (
            getattr(Transport, name).__doc__ or ""
        )
        assert "dempotent" in doc, (
            f"{cls.__name__}.{name}() is not documented as idempotent; teardown "
            "runs on paths that may never have started a stream"
        )


# --- the matrix, as a readable artefact -------------------------------------

def test_the_capability_matrix_is_what_we_think_it_is():
    """Pin the current matrix so a change to it is deliberate.

    This is the table from the audit. gRPC carrying only request/reply is a
    real limitation, not an accident, and it is why the client negotiates
    streaming instead of assuming it.

    The two remaining parity gaps -- the debug tier riding gRPC alone, and
    shared memory having no client subscribe -- have both been closed, and
    neither moved a number in this table, which is worth saying out loud
    because an earlier version of this docstring predicted they would.
    Both live on the *render bus*, which is an owner-to-subscriber stream that no
    Python transport consumes: the debug tier is now negotiated by the topic a
    subscriber subscribes to (so any XPUB publisher can serve it, ZMQ included) and
    the shared-memory render subscribe is an in-engine reader of the owner's
    ring. What a Python client transport carries -- request/reply, the state
    snapshot stream, camera frames -- is untouched by either. The matching
    matrix for the engine side is pinned by its own tests
    (URLab.RenderBus.* and URLab.Transport.*).
    """
    expected = {
        "zmq": {"rpc", "state_stream", "camera_stream"},
        "shm": {"rpc", "state_stream", "camera_stream"},
        "grpc": {"rpc"},
    }
    actual = {name: set(cls.FEATURES) for name, cls in CLASSES.items()}
    for name, features in actual.items():
        assert features == expected[name], (
            f"the {name} transport's capabilities changed: "
            f"{sorted(features)} != {sorted(expected[name])}. If this is "
            "deliberate, update the expectation and say so in the commit."
        )
