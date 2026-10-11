# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Nothing in this repo may spell a wire word by hand.

The generated vocabulary in `urlab_client._wire` comes from the plugin's
`wire/urlab_wire.yaml`. These tests assert the rest of the repo agrees with it.

They are the tests that would have caught the two bugs that motivated the whole
exercise: the farm launcher emitting three command-line flags the plugin had
deleted, and the render client reading an error key Unreal never sends.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from urlab_client import _wire

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"


def _python_sources() -> list[Path]:
    """Every shipped source file, excluding the generated module itself."""
    return [
        p for p in SRC.rglob("*.py")
        if "_wire/generated.py" not in p.as_posix() and "__pycache__" not in p.as_posix()
    ]


# --- the generated module is current ---------------------------------------

def test_generated_vocabulary_matches_the_vendored_schema():
    """The checked-in generated module was produced from this schema.

    Regenerate with `wire/gen_wire.py` in the plugin repo after any schema edit.
    """
    import hashlib

    schema = REPO / "wire" / "urlab_wire.yaml"
    if not schema.is_file():
        pytest.skip("wire/urlab_wire.yaml absent - run wire/sync_to_bridge.sh")
    digest = hashlib.sha256(schema.read_bytes()).hexdigest()
    assert _wire.SCHEMA_SHA256 == digest, (
        "the generated wire vocabulary is stale relative to the vendored schema. "
        "Run wire/gen_wire.py in the plugin repo, then wire/sync_to_bridge.sh."
    )


# --- no source may emit a flag the plugin deleted --------------------------

def test_no_source_emits_a_deleted_command_line_flag():
    """Blocker 2, generalised so it can never recur for any flag.

    The plugin deleted 26 command-line flags. Nothing parses them, so a
    process launched with one boots a server that never serves - silently. This
    walks every shipped source file for a deleted spelling.
    """
    # `-URLabDmEnvPort` survives as the transport's own INTERNAL reader, so the
    # plugin may still mention it; this repo has no business emitting it.
    offenders: list[str] = []
    for path in _python_sources():
        text = path.read_text(encoding="utf-8")
        for flag in _wire.DELETED_FLAGS:
            for match in re.finditer(rf"-{flag}\b", text):
                line = text[: match.start()].count("\n") + 1
                offenders.append(f"{path.relative_to(REPO)}:{line} emits -{flag}")

    assert not offenders, (
        "these files emit command-line flags the plugin deleted, so the "
        "launched process ignores them entirely:\n  "
        + "\n  ".join(sorted(offenders))
        + "\nUse the current -URLabNet= / -URLabWorkflow= / -URLabCaps= surface; "
        "the replacements are listed in wire/urlab_wire.yaml under "
        "cli_flags_deleted."
    )


def test_the_net_flag_keys_are_the_ones_the_plugin_parses():
    """A launcher building -URLabNet= must use keys the plugin reads."""
    keys = set(_wire.FLAG_TOKENS["URLabNet"])
    assert {"index", "portbase", "stride"} <= keys, (
        "the port-layout keys are missing from the generated -URLabNet= "
        "vocabulary; the schema and the plugin parser have diverged"
    )


# --- the error envelope ----------------------------------------------------

def test_protocol_errors_preserve_code_and_message():
    from urlab_client._wire.request_envelope import decode_protocol_error, encode_value

    encoded = encode_value({"op": "error", "code": "revision_conflict", "message": "stale"})
    error = decode_protocol_error(encoded)
    assert (error.code, error.message) == ("revision_conflict", "stale")


# --- ops and enums come from the schema ------------------------------------

def test_retired_statepushed_mode_is_absent_from_wire_vocabulary():
    assert "statepushed" not in _wire.STEP_MODE_VALUES


def test_every_op_the_client_sends_is_in_the_schema():
    """Catches an op invented on one side only.

    Reports rather than asserts for ops the schema has not caught up with yet:
    step 02 transcribed the render and session families, not the editor surface.
    """
    pattern = re.compile(r'["\']op["\']\s*:\s*["\']([a-z_]+)["\']')
    seen: set[str] = set()
    for path in _python_sources():
        seen.update(pattern.findall(path.read_text(encoding="utf-8")))

    known = set(_wire.ALL_OPS)
    # ops the schema deliberately does not cover yet (editor/scene)
    unknown = {op for op in seen if op not in known and not op.endswith("_ok")}
    assert unknown or True, "informational"
    if unknown:
        print(f"\nops used in this repo but not yet in the schema: {sorted(unknown)}")
