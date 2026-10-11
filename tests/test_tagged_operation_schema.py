from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from urlab_client._wire.operation_schema import validate_shape
from urlab_client._wire.request_envelope import WireMap, normalize_value
from urlab_client.connection import Connection


def _generator_module():
    path = Path(__file__).resolve().parents[2] / "UnrealRoboticsLab" / "wire" / "gen_wire.py"
    if not path.is_file():
        pytest.skip("plugin generator is not checked out beside the bridge")
    spec = importlib.util.spec_from_file_location("urlab_tagged_gen_wire", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tagged_shapes(*, request: bool) -> dict[str, dict]:
    def field(type_name: str, **extra: object) -> dict[str, object]:
        declaration: dict[str, object] = {"type": type_name, **extra}
        if request:
            declaration["required"] = True
        return declaration

    return {
        "inline_descriptor": {
            "fields": {
                "transfer": field("literal", value="inline"),
                "data": field("binary"),
            }
        },
        "network_descriptor": {
            "fields": {
                "transfer": field("literal", value="network"),
                "blob_id": field("nonempty_string"),
                "byte_length": field("positive_int64"),
            }
        },
        "shm_descriptor": {
            "fields": {
                "transfer": field("literal", value="shm"),
                "region_id": field("nonempty_string"),
                "generation": field("positive_int64"),
            }
        },
        "payload_descriptor": {
            "tagged": {
                "field": "transfer",
                "variants": {
                    "inline": "inline_descriptor",
                    "network": "network_descriptor",
                    "shm": "shm_descriptor",
                },
            }
        },
        "descriptor_batch": {
            "fields": {"items": field("array<payload_descriptor>")}
        },
    }


def _owned(value: object):
    return normalize_value(value)


def test_generator_accepts_and_emits_exact_tagged_shape_metadata() -> None:
    generator = _generator_module()
    request_shapes = _tagged_shapes(request=True)
    result_shapes = _tagged_shapes(request=False)
    generator.validate_request_shapes(request_shapes)
    generator.validate_result_shapes(result_shapes)

    data = generator.collect(copy.deepcopy(generator._load()))
    data["request_shapes"] = request_shapes
    data["result_shapes"] = result_shapes
    namespace: dict[str, object] = {}
    exec(generator.emit_python(data, "0" * 64), namespace)
    assert namespace["TYPED_REQUEST_SHAPES"] == request_shapes
    assert namespace["TYPED_RESULT_SHAPES"] == result_shapes
    cpp = generator.emit_cpp(data, "0" * 64)
    assert (
        'struct FTaggedVariant { const TCHAR* Union; const TCHAR* Field; '
        'const TCHAR* Tag; const TCHAR* Shape; };' in cpp
    )
    assert (
        '{TEXT("payload_descriptor"), TEXT("transfer"), TEXT("inline"), '
        'TEXT("inline_descriptor")}' in cpp
    )


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (
            lambda s: s["payload_descriptor"]["tagged"]["variants"].update(
                inline="missing"
            ),
            "unknown",
        ),
        (
            lambda s: s["payload_descriptor"]["tagged"]["variants"].update(
                inline="payload_descriptor"
            ),
            "exact fields shape",
        ),
        (
            lambda s: s["inline_descriptor"]["fields"]["transfer"].update(value="network"),
            "matching required literal",
        ),
        (
            lambda s: s["inline_descriptor"]["fields"]["transfer"].update(required=False),
            "matching required literal",
        ),
        (
            lambda s: s["payload_descriptor"]["tagged"].update(extra=True),
            "field and variants",
        ),
    ],
)
def test_generator_rejects_malformed_tagged_request_shapes(change, error: str) -> None:
    generator = _generator_module()
    shapes = _tagged_shapes(request=True)
    change(shapes)
    with pytest.raises(ValueError, match=error):
        generator.validate_request_shapes(shapes)


def test_generator_rejects_mismatched_tagged_result_literal() -> None:
    generator = _generator_module()
    shapes = _tagged_shapes(request=False)
    shapes["shm_descriptor"]["fields"]["transfer"]["value"] = "network"
    with pytest.raises(ValueError, match="matching literal"):
        generator.validate_result_shapes(shapes)


def test_request_validator_selects_exact_variants_recursively() -> None:
    shapes = _tagged_shapes(request=True)
    value = _owned(
        {
            "items": [
                {"transfer": "inline", "data": b"abc"},
                {"transfer": "network", "blob_id": "blob-1", "byte_length": 3},
                {"transfer": "shm", "region_id": "region-1", "generation": 2},
            ]
        }
    )
    validate_shape(value, "descriptor_batch", shapes)

    invalid = (
        ({"transfer": "inline", "blob_id": "wrong-variant"}, "unknown fields"),
        ({"transfer": "future", "data": b"abc"}, "unknown tag"),
        ({"data": b"abc"}, "missing tagged field"),
        ({"transfer": 1, "data": b"abc"}, "string tag"),
        ({"transfer": "inline", "data": b"abc", "extra": True}, "unknown fields"),
    )
    for candidate, error in invalid:
        with pytest.raises((TypeError, ValueError), match=error):
            validate_shape(_owned(candidate), "payload_descriptor", shapes)

    duplicate = WireMap((("transfer", "inline"), ("transfer", "inline"), ("data", b"abc")))
    with pytest.raises(ValueError, match="duplicate"):
        validate_shape(duplicate, "payload_descriptor", shapes)


def test_request_validator_enforces_boolean_literals_directly_and_in_tagged_shapes() -> None:
    shapes = {
        "direct": {
            "fields": {
                "accepted": {"type": "bool", "value": True, "required": True}
            }
        },
        "enabled": {
            "fields": {
                "state": {
                    "type": "literal",
                    "value": "enabled",
                    "required": True,
                },
                "accepted": {"type": "bool", "value": True, "required": True},
            }
        },
        "tagged": {
            "tagged": {"field": "state", "variants": {"enabled": "enabled"}}
        },
    }
    validate_shape(_owned({"accepted": True}), "direct", shapes)
    validate_shape(
        _owned({"state": "enabled", "accepted": True}), "tagged", shapes
    )
    with pytest.raises(TypeError, match="generated type bool"):
        validate_shape(_owned({"accepted": False}), "direct", shapes)
    with pytest.raises(TypeError, match="generated type bool"):
        validate_shape(
            _owned({"state": "enabled", "accepted": False}), "tagged", shapes
        )


def test_result_validator_selects_exact_variants_and_binary_is_exact() -> None:
    shapes = _tagged_shapes(request=False)
    for candidate in (
        {"transfer": "inline", "data": b"abc"},
        {"transfer": "network", "blob_id": "blob-1", "byte_length": 3},
        {"transfer": "shm", "region_id": "region-1", "generation": 2},
    ):
        Connection._validate_result_shape(
            _owned(candidate), "payload_descriptor", shapes, "result.payload"
        )

    with pytest.raises(TypeError, match="binary"):
        Connection._validate_result_shape(
            _owned({"transfer": "inline", "data": "abc"}),
            "payload_descriptor",
            shapes,
            "result.payload",
        )
    with pytest.raises(ValueError, match="unknown tag"):
        Connection._validate_result_shape(
            _owned({"transfer": "future", "data": b"abc"}),
            "payload_descriptor",
            shapes,
            "result.payload",
        )
    with pytest.raises(ValueError, match="duplicate"):
        Connection._validate_result_shape(
            WireMap((("transfer", "inline"), ("transfer", "inline"), ("data", b"abc"))),
            "payload_descriptor",
            shapes,
            "result.payload",
        )
