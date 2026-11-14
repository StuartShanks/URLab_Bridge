# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""The wire contract's tripwires.

This repo and the Unreal plugin describe one protocol from two sides. Nothing
used to compare them, which is how the farm launcher came to emit flags the
plugin had deleted and how the two protobuf toolchains drifted four major
versions apart without anyone noticing.

Three things are pinned here, none of which needs a running Unreal:

1. the vendored schema still matches the digest recorded when it was synced,
2. the vendored copy still matches the plugin's original when both repos are
   checked out side by side,
3. the Python protobuf descriptors still match the digests in `toolchain.lock`,
   which the plugin's C++ descriptors were compared against byte-for-byte.

Fix a failure by re-running `wire/sync_to_bridge.sh` in the plugin repo, never
by editing the vendored copy.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
WIRE = REPO / "wire"
PLUGIN_WIRE = REPO.parent / "UnrealRoboticsLab" / "wire"


def _lock(path: Path) -> dict[str, str]:
    """Parse a `key = value` lock file, ignoring comments and blanks."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip()
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def schema_lock() -> dict[str, str]:
    lock = WIRE / "SCHEMA.lock"
    if not lock.is_file():
        pytest.skip("wire/SCHEMA.lock absent - run wire/sync_to_bridge.sh in the plugin repo")
    return _lock(lock)


@pytest.mark.parametrize("name", ["urlab_wire.yaml", "toolchain.lock"])
def test_vendored_artefact_matches_its_recorded_digest(schema_lock, name):
    """The local copy has not been edited since it was vendored."""
    path = WIRE / name
    assert path.is_file(), f"{name} missing from wire/ - re-run the sync script"
    expected = schema_lock[f"{name}.sha256"]
    assert _sha256(path) == expected, (
        f"{name} no longer matches the digest recorded at sync time. "
        "Re-run wire/sync_to_bridge.sh in the plugin repo rather than editing "
        "the vendored copy."
    )


@pytest.mark.parametrize("name", ["urlab_wire.yaml", "toolchain.lock"])
def test_vendored_copy_matches_the_plugin_original(name):
    """The copy is not stale relative to the plugin, when the plugin is present."""
    original = PLUGIN_WIRE / name
    if not original.is_file():
        pytest.skip("plugin repo not checked out beside the bridge")
    assert _sha256(WIRE / name) == _sha256(original), (
        f"vendored {name} is stale - the plugin's copy has moved on. "
        "Re-run wire/sync_to_bridge.sh."
    )


def test_python_descriptors_match_the_locked_digests():
    """The Python protobuf descriptors are the ones the C++ side was compared to.

    `wire/check_descriptors.py` proved the two repos' descriptors byte-identical
    and `toolchain.lock` records their digests. Regenerating one side alone from
    a changed .proto trips this.
    """
    lock_path = WIRE / "toolchain.lock"
    if not lock_path.is_file():
        pytest.skip("wire/toolchain.lock absent - run wire/sync_to_bridge.sh")
    lock = _lock(lock_path)
    pytest.importorskip("google.protobuf", reason="protobuf runtime not installed")

    from urlab_client.transports._dmenv import load_stubs  # noqa: PLC0415 - optional dep

    dm_env_rpc_pb2, _, urlab_dm_env_rpc_pb2 = load_stubs()

    for module, key in (
        (urlab_dm_env_rpc_pb2, "urlab_dm_env_rpc"),
        (dm_env_rpc_pb2, "dm_env_rpc"),
    ):
        blob = module.DESCRIPTOR.serialized_pb
        assert len(blob) == int(lock[f"descriptor.{key}.bytes"]), (
            f"{key} descriptor changed size - the .proto moved on one side only. "
            "Regenerate both with wire/regen_proto.sh."
        )
        assert hashlib.sha256(blob).hexdigest().startswith(
            lock[f"descriptor.{key}.sha256"]
        ), (
            f"{key} descriptor content changed. Regenerate both sides with "
            "wire/regen_proto.sh so the C++ and Python descriptors stay identical."
        )


def test_toolchain_lock_records_the_known_grpcio_skew():
    """Blocker 6 stays visible until it is fixed.

    The vendored stubs refuse to import below grpcio 1.83, while pyproject
    declares a 1.62 floor, so installing to spec cannot import the gRPC
    transport. This asserts the lock still describes reality; when blocker 6 is
    fixed, the floors converge and this test is the one that tells you to
    delete it.
    """
    lock_path = WIRE / "toolchain.lock"
    if not lock_path.is_file():
        pytest.skip("wire/toolchain.lock absent")
    lock = _lock(lock_path)
    declared = lock["skew.declared_py_floor_grpcio"]
    actual = lock["skew.actual_py_stub_requirement"]
    assert declared != actual, (
        "The declared grpcio floor now matches what the stubs require - "
        "blocker 6 is fixed. Update wire/toolchain.lock and delete this test."
    )


# --- the schema is machine-readable, and says what it must say ---------------

VALID_STATUSES = {"ok", "drift", "dead", "phantom"}


@pytest.fixture(scope="module")
def schema() -> dict:
    yaml = pytest.importorskip("yaml", reason="pyyaml not installed")
    path = WIRE / "urlab_wire.yaml"
    if not path.is_file():
        pytest.skip("wire/urlab_wire.yaml absent - run wire/sync_to_bridge.sh")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_schema_parses_and_has_the_expected_shape(schema):
    """A malformed schema must fail here, not silently at generation time."""
    for key in ("schema_version", "conventions", "enums", "binary_structs", "messages"):
        assert key in schema, f"schema is missing top-level '{key}'"
    assert schema["messages"], "schema declares no messages"


def test_every_declared_field_status_is_one_we_understand(schema):
    """Guards against a typo turning into a silently ignored field state."""
    bad = []
    for name, message in schema["messages"].items():
        for field in message.get("fields") or []:
            status = field.get("status")
            if status is not None and status not in VALID_STATUSES:
                bad.append(f"{name}.{field.get('name')} = {status!r}")
    assert not bad, "unknown status values: " + ", ".join(bad)


def test_every_drift_carries_a_resolution(schema):
    """A recorded disagreement without a resolution slot cannot be tracked."""
    missing = []

    def walk(node, path):
        if isinstance(node, dict):
            if "what" in node and "resolution" not in node:
                missing.append(path)
            for key, value in node.items():
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(schema, "schema")
    assert not missing, "drift entries with no resolution: " + ", ".join(missing)


def test_the_conventions_are_stated(schema):
    """Units and quaternion order are the two things everyone gets wrong."""
    conventions = schema["conventions"]
    assert conventions["quaternion"] == "wxyz"
    assert conventions["units"]["length"] == "metre"
    assert conventions["serialisation"] == "msgpack"


def test_op_permissions_are_the_per_op_declarations(schema):
    """Every gated active op carries its declared permission, and nothing else."""
    from urlab_client._wire import generated

    declared = {
        message["op"]: message["permission"]
        for message in schema["messages"].values()
        if isinstance(message, dict)
        and message.get("typed_dispatch") == "active"
        and message["permission"] != "none"
    }
    assert generated.OP_PERMISSIONS == declared
    assert set(generated.OP_PERMISSIONS) <= generated.ACTIVE_TYPED_OPS


def test_dispatcher_and_typed_op_errors_match_schema(schema):
    """Generated dispatcher and per-op error tables match urlab_wire.yaml."""
    from urlab_client._wire import generated

    expected_dispatcher = frozenset(
        entry["code"] for entry in schema.get("dispatcher_errors", [])
    )
    assert generated.DISPATCHER_ERRORS == expected_dispatcher
    assert "session_expired" in generated.DISPATCHER_ERRORS
    assert "boot_mismatch" in generated.DISPATCHER_ERRORS
    assert "server_schema_error" in generated.DISPATCHER_ERRORS

    expected_typed = {
        message["op"]: tuple(entry["code"] for entry in message.get("errors", []))
        for message in schema["messages"].values()
        if isinstance(message, dict) and message.get("typed_dispatch") == "active"
    }
    assert generated.TYPED_OP_ERRORS == expected_typed
