"""Recursive validation for generated protocol-v2 operation request bodies."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from . import generated
from .request_envelope import WireMap, WireValue, normalize_value


def validate_request_body(op: str, body: Mapping[str, Any] | WireMap) -> WireMap:
    """Bound/copy a body, then validate the active op's exact generated shape."""
    metadata = generated.TYPED_OP_METADATA.get(op)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"op {op!r} has no active generated protocol-2 declaration")
    shape_name = metadata.get("request_shape")
    if not isinstance(shape_name, str):
        raise ValueError(f"op {op!r} has invalid generated request metadata")
    normalized = normalize_value(body)
    if not isinstance(normalized, WireMap):
        raise TypeError("body must be a mapping")
    validate_shape(normalized, shape_name, generated.TYPED_REQUEST_SHAPES, "body")
    return normalized


def validate_shape(
    value: WireValue,
    shape_name: str,
    shapes: Mapping[str, Any] | None = None,
    path: str = "body",
) -> None:
    """Validate one already-owned wire value against a named recursive shape."""
    declarations = generated.TYPED_REQUEST_SHAPES if shapes is None else shapes
    shape = declarations.get(shape_name)
    if not isinstance(shape, Mapping):
        raise ValueError(f"generated request shape {shape_name!r} is invalid")
    if not isinstance(value, WireMap):
        raise TypeError(f"{path} must be a map")

    tagged = shape.get("tagged")
    if isinstance(tagged, Mapping):
        names = [name for name, _ in value.entries]
        if len(names) != len(set(names)):
            raise ValueError(f"{path} contains duplicate fields")
        discriminator = tagged.get("field")
        variants = tagged.get("variants")
        if not isinstance(discriminator, str) or not isinstance(variants, Mapping):
            raise ValueError(f"generated request shape {shape_name!r} is invalid")
        try:
            tag = value[discriminator]
        except KeyError as exc:
            raise ValueError(f"{path} is missing tagged field {discriminator}") from exc
        if type(tag) is not str:
            raise TypeError(f"{path}.{discriminator} must be a string tag")
        variant = variants.get(tag)
        if not isinstance(variant, str):
            raise ValueError(f"{path}.{discriminator} has unknown tag {tag!r}")
        validate_shape(value, variant, declarations, path)
        return

    if not isinstance(shape.get("fields"), Mapping):
        raise ValueError(f"generated request shape {shape_name!r} is invalid")

    fields = shape["fields"]
    names = [name for name, _ in value.entries]
    if len(names) != len(set(names)):
        raise ValueError(f"{path} contains duplicate fields")
    unknown = sorted(set(names) - set(fields))
    if unknown:
        raise ValueError(f"{path} contains unknown fields: {', '.join(unknown)}")
    missing = sorted(
        name
        for name, declaration in fields.items()
        if declaration.get("required") is True and name not in names
    )
    if missing:
        raise ValueError(f"{path} is missing fields: {', '.join(missing)}")

    for name, declaration in fields.items():
        if name not in names:
            continue
        item = value[name]
        item_path = f"{path}.{name}"
        _validate_value(item, declaration, declarations, item_path)
        length_from = declaration.get("length_from")
        if length_from is not None:
            expected = _resolve_length(value, str(length_from), item_path)
            if not isinstance(item, tuple) or len(item) != expected:
                raise ValueError(f"{item_path} length does not match {length_from}")


def _validate_value(
    value: WireValue,
    declaration: Mapping[str, Any],
    shapes: Mapping[str, Any],
    path: str,
) -> None:
    type_name = declaration.get("type")
    if type_name == "string":
        valid = isinstance(value, str)
    elif type_name == "nonempty_string":
        valid = isinstance(value, str) and bool(value)
    elif type_name == "bool":
        literal = declaration.get("value")
        valid = type(value) is bool and (
            literal is None or (type(literal) is bool and value is literal)
        )
    elif type_name == "finite_float":
        valid = type(value) is float and math.isfinite(value)
    elif type_name == "finite_vec3":
        valid = (isinstance(value, tuple) and len(value) == 3
                 and all(type(item) is float and math.isfinite(item) for item in value))
    elif type_name == "int64":
        valid = type(value) is int and -(1 << 63) <= value <= (1 << 63) - 1
    elif type_name == "nonnegative_int64":
        valid = type(value) is int and 0 <= value <= (1 << 63) - 1
    elif type_name == "positive_int64":
        valid = type(value) is int and 1 <= value <= (1 << 63) - 1
    elif type_name == "positive_uint32":
        valid = type(value) is int and 1 <= value <= (1 << 32) - 1
    elif type_name == "binary":
        valid = type(value) is bytes
    elif type_name == "literal":
        literal = declaration.get("value")
        valid = isinstance(literal, str) and type(value) is str and value == literal
    elif isinstance(type_name, str) and type_name.startswith("array<") and type_name.endswith(">"):
        if not isinstance(value, tuple):
            valid = False
        else:
            element_type = type_name[6:-1]
            for index, item in enumerate(value):
                _validate_value(item, {"type": element_type}, shapes, f"{path}[{index}]")
            valid = True
    elif isinstance(type_name, str) and type_name in shapes:
        validate_shape(value, type_name, shapes, path)
        valid = True
    else:
        raise ValueError(f"{path} has unsupported generated type {type_name!r}")
    if not valid:
        raise TypeError(f"{path} must have generated type {type_name}")


def _resolve_length(scope: WireMap, dotted_path: str, field_path: str) -> int:
    current: WireValue = scope
    components = dotted_path.split(".")
    if not dotted_path or any(not component for component in components):
        raise ValueError(f"{field_path} has an invalid length source {dotted_path!r}")
    for component in components:
        if not isinstance(current, WireMap):
            raise ValueError(f"{field_path} length source {dotted_path!r} is not a map path")
        try:
            current = current[component]
        except KeyError as exc:
            raise ValueError(
                f"{field_path} length source {dotted_path!r} is missing"
            ) from exc
    if type(current) is not int or not 0 <= current <= (1 << 63) - 1:
        raise ValueError(f"{field_path} length source {dotted_path!r} is not nonnegative")
    return current
