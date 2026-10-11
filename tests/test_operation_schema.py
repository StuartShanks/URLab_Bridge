from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path

import pytest

from urlab_client._wire import generated
from urlab_client._wire.operation_schema import validate_request_body, validate_shape
from urlab_client._wire.request_envelope import WireMap, normalize_value
from urlab_client.connection import Connection


def _owned(value):
    return normalize_value(value)


def test_active_read_request_shapes_are_exact_and_metadata_is_explicit() -> None:
    assert validate_request_body("simulation_describe", {}) == WireMap(())
    assert validate_request_body("simulation_observe", {}) == WireMap(())
    assert validate_request_body("simulation_capture_state", {"mask": 0x3FFF})["mask"] == 0x3FFF
    reads = {
        "simulation_describe",
        "simulation_observe",
        "simulation_capture_state",
        "simulation_control_status",
        "simulation_clock_status",
    }
    claim = {"simulation_claim_control"}
    controlled = {
        "simulation_renew_control",
        "simulation_release_control",
        "simulation_set_control",
        "simulation_set_actuators",
        "simulation_step",
        "simulation_reset",
        "simulation_apply_state",
        "simulation_forward",
        "simulation_set_clock",
        "simulation_camera_stream_configure",
        "simulation_interaction_grant_issue",
        "simulation_interaction_grant_revoke",
    }
    payload = {
        "payload_begin",
        "payload_write",
        "payload_commit",
        "payload_read",
        "payload_ack",
        "payload_release",
    }
    selection = {"data_select"}
    render = {
        "render_owner_status",
        "render_owner_attach",
        "render_owner_renew",
        "render_owner_release",
        "render_source_install",
        "render_scene_patch",
        "render_scene_describe",
        "render_capture_submit",
        "render_capture_poll",
        "render_capture_cancel",
        "render_capture_release",
        "render_capture_history_query",
    }
    viewer = {"viewer_owner_status", "viewer_owner_attach", "viewer_owner_renew",
              "viewer_owner_release", "viewer_source_install", "viewer_scene_patch", "viewer_stream_bind",
              "viewer_camera_stream_configure", "viewer_interaction_submit"}
    streams = {"pose_stream_describe", "camera_stream_describe", "interaction_submit"}
    editor = {
        "editor_create_level", "editor_current_level", "editor_destroy_asset",
        "editor_snapshot", "editor_duplicate_actor", "editor_actor_hierarchy",
        "editor_ensure_manager", "editor_load_level", "editor_save_level",
        "editor_import_xml", "editor_spawn_actor", "editor_spawn_grid",
        "editor_spawn_light", "editor_remove_actor", "editor_set_actor_transform",
        "editor_begin_pie", "editor_stop_pie", "editor_pie_status",
        "editor_list_actors", "editor_find_actors", "editor_get_actor_bounds",
        "editor_list_blueprints", "editor_select_actor", "editor_add_quick_convert",
        "editor_remove_quick_convert",
    }
    assert generated.ACTIVE_TYPED_OPS == reads | claim | controlled | payload | selection | render | viewer | streams | editor
    for op in reads | claim | controlled:
        authority = "none" if op in reads else "session" if op in claim else "control"
        permission = "none" if op in reads else "accept_input"
        assert generated.TYPED_OP_METADATA[op] == {
            "request_shape": op,
            "service": "simulation",
            "permission": permission,
            "authority": authority,
            "execution": "simulation_queue",
            "adapters": ["zmq"],
        }
    for op in payload:
        assert generated.TYPED_OP_METADATA[op] == {
            "request_shape": op,
            "service": "data",
            "permission": "none",
            "authority": "session",
            "execution": "payload_queue",
            "adapters": ["zmq", "grpc"],
        }
    assert generated.TYPED_OP_METADATA["data_select"] == {
        "request_shape": "data_select",
        "service": "data",
        "permission": "none",
        "authority": "session",
        "execution": "payload_queue",
        "adapters": ["zmq"],
    }
    for op in render:
        status = op == "render_owner_status"
        install = op in {"render_source_install", "render_scene_patch"}
        assert generated.TYPED_OP_METADATA[op] == {
            "request_shape": "render_scene_patch_request" if op == "render_scene_patch" else op,
            "service": "render",
            "permission": "none" if status else "accept_model_load" if install else "camera_rpc",
            "authority": "none" if status else "render_owner",
            "execution": "render_queue",
            "adapters": ["zmq", "grpc"],
        }
    for op in viewer:
        status = op == "viewer_owner_status"
        install = op in {"viewer_source_install", "viewer_scene_patch"}
        release = op == "viewer_owner_release"
        assert generated.TYPED_OP_METADATA[op] == {
            "request_shape": "viewer_scene_patch" if op == "viewer_scene_patch" else op, "service": "viewer",
            "permission": "none" if status or release else "accept_model_load" if install else "accept_input",
            "authority": "none" if status else "viewer_owner",
            "execution": "render_queue", "adapters": ["zmq"],
        }
    assert generated.TYPED_OP_METADATA["pose_stream_describe"] == {
        "request_shape": "pose_stream_describe", "service": "streams",
        "permission": "none", "authority": "none", "execution": "render_queue",
        "adapters": ["zmq"],
    }
    for op in editor:
        editor_reads = {
            "editor_actor_hierarchy", "editor_current_level", "editor_find_actors",
            "editor_get_actor_bounds", "editor_list_actors", "editor_list_blueprints",
            "editor_pie_status", "editor_snapshot",
        }
        assert generated.TYPED_OP_METADATA[op] == {
            "request_shape": op, "service": "editor",
            "permission": "none" if op in editor_reads else "accept_editor_commands",
            "authority": "none",
            "execution": "editor_queue", "adapters": ["zmq"],
        }


def test_editor_result_shapes_use_the_final_typed_keys() -> None:
    fields = generated.TYPED_RESULT_SHAPES
    for operation in ("editor_duplicate_actor", "editor_spawn_actor", "editor_spawn_light"):
        names = set(fields[operation]["fields"])
        assert {"actor_name", "actor_path"} <= names
        assert "name" not in names and "path" not in names
    assert set(fields["editor_select_actor"]["fields"]) == {"actor_name"}
    assert "actor_name" in fields["editor_add_quick_convert"]["fields"]
    assert "target" not in fields["editor_add_quick_convert"]["fields"]
    assert "actor_name" in fields["editor_remove_quick_convert"]["fields"]
    assert "target" not in fields["editor_remove_quick_convert"]["fields"]
    assert "target" not in fields["editor_set_actor_transform"]["fields"]
    assert fields["editor_actor_hierarchy"]["fields"]["nodes"]["type"] == "array<editor_hierarchy_node>"
    assert fields["editor_spawn_grid"]["fields"]["actors"]["type"] == "array<editor_spawned_actor>"


def test_grpc_is_limited_to_connection_data_and_render_services() -> None:
    grpc_services = {
        metadata["service"]
        for metadata in generated.TYPED_OP_METADATA.values()
        if "grpc" in metadata["adapters"]
    }
    assert grpc_services <= {"data", "render"}
    for operation, metadata in generated.TYPED_OP_METADATA.items():
        if metadata["service"] in {"simulation", "viewer", "streams", "editor"}:
            assert "grpc" not in metadata["adapters"], operation


@pytest.mark.parametrize("mask", [True, 0, -1, 1.0, 1 << 32])
def test_active_capture_mask_keeps_exact_numeric_type(mask) -> None:
    with pytest.raises(TypeError):
        validate_request_body("simulation_capture_state", {"mask": mask})


def test_active_shapes_reject_unknown_missing_and_duplicate_fields() -> None:
    with pytest.raises(ValueError, match="unknown"):
        validate_request_body("simulation_describe", {"extra": 1})
    with pytest.raises(ValueError, match="missing"):
        validate_request_body("simulation_capture_state", {})
    with pytest.raises(ValueError, match="duplicate"):
        validate_request_body(
            "simulation_capture_state", WireMap((("mask", 1), ("mask", 1)))
        )


def test_neutral_render_source_shape_is_exact_and_tagged() -> None:
    neutral = {
        "format": "neutral",
        "bodies": [{"name": ""}],
        "geoms": [],
        "meshes": [],
        "textures": [],
        "materials": [{"name": "mat"}],
        "model_cameras": [],
        "lights": [],
        "initial_frame": {
            "frame_id": 0,
            "clock_epoch": 0,
            "has_source_time": False,
        },
    }
    request = {
        "generation": 1,
        "owner_token": "owner",
        "expected_revision": "",
        "source": neutral,
        "options": {"visible_group_mask": 1},
    }
    assert validate_request_body("render_source_install", request)["source"]["format"] == "neutral"

    unknown_role = copy.deepcopy(request)
    unknown_role["source"]["materials"][0]["texture_roles"] = {"custom": 0}
    with pytest.raises(ValueError, match="unknown"):
        validate_request_body("render_source_install", unknown_role)

    missing_frame = copy.deepcopy(request)
    del missing_frame["source"]["initial_frame"]
    with pytest.raises(ValueError, match="missing"):
        validate_request_body("render_source_install", missing_frame)

    forged_view = copy.deepcopy(request)
    forged_view["source"]["textures"] = [{
        "name": "pixel", "width": 1, "height": 1,
        "rgba8": {
            "payload": {"blob_id": "blob", "sha256": "ab" * 32},
            "byte_offset": 0, "byte_length": 4, "extra": 1,
        },
    }]
    with pytest.raises(ValueError, match="unknown"):
        validate_request_body("render_source_install", forged_view)


def test_render_capture_camera_override_shape_is_exact() -> None:
    body = {
        "generation": 1, "owner_token": "owner", "expected_revision": "rev",
        "cameras": [{"name": "cam", "override": {
            "mode": "depth", "resolution": {"width": 320, "height": 240},
            "depth_near_m": 0.1, "depth_far_m": 20.0,
        }}],
        "timeout_s": 2.0,
        "frame": {"frame_id": 1, "clock_epoch": 0, "has_source_time": False},
        "pose": {"kind": "qpos"},
    }
    assert validate_request_body("render_capture_submit", body)["cameras"][0]["name"] == "cam"
    bad = copy.deepcopy(body)
    bad["cameras"][0]["override"]["unknown"] = 1
    with pytest.raises(ValueError, match="unknown"):
        validate_request_body("render_capture_submit", bad)


def _model_identity() -> dict[str, object]:
    return {
        "content_sha256": "ab" * 32,
        "generation": 4,
        "mujoco_version": 3011001,
        "nq": 2,
        "nv": 2,
        "nu": 1,
        "na": 0,
        "nsensordata": 1,
    }


def test_active_nested_control_and_captured_state_validate_exactly() -> None:
    named = _owned(
        {
            "model_generation": 4,
            "control_token": "lease",
            "actuators": [
                {"name": "motor_a", "values": [1.0, -2.0]},
                {"name": "motor_b", "values": []},
            ],
        }
    )
    assert validate_request_body("simulation_set_actuators", named) == named

    body = _owned(
        {
            "model_generation": 4,
            "control_token": "lease",
            "state": {
                "model": _model_identity(),
                "clock_epoch": 2,
                "mask": 3,
                "scalar": "float64",
                "complete_checkpoint": True,
                "state_size": 2,
                "state": [1.0, 2.0],
            },
        }
    )
    assert validate_request_body("simulation_apply_state", body) == body
    bad_body = body.to_builtin()
    bad_body["state"]["state"] = [1.0]
    with pytest.raises(ValueError, match="length does not match state_size"):
        validate_request_body("simulation_apply_state", bad_body)
    missing_identity = body.to_builtin()
    del missing_identity["state"]["model"]["content_sha256"]
    with pytest.raises(ValueError, match="missing"):
        validate_request_body("simulation_apply_state", missing_identity)
    bad_nested = _owned(
        {
            "model_generation": 4,
            "control_token": "lease",
            "actuators": [{"name": "", "values": [1.0]}],
        }
    )
    with pytest.raises(TypeError, match=r"actuators\[0\]\.name"):
        validate_request_body("simulation_set_actuators", bad_nested)


def _status(*, claimed: bool = True) -> dict[str, object]:
    return {
        "claimed": claimed,
        "model_generation": 4 if claimed else 0,
        "source_kind": "remote" if claimed else "none",
        "ttl_s": 30.0 if claimed else 0.0,
        "expires": claimed,
        "seconds_remaining": 25.0 if claimed else 0.0,
        "control_revision": 3,
    }


def _observation() -> dict[str, object]:
    return {
        "model": _model_identity(),
        "clock_epoch": 2,
        "step_sequence": 7,
        "time": 0.25,
        "qpos": [0.0, 1.0],
        "qvel": [0.0, 0.0],
        "ctrl": [0.5],
        "sensordata": [1.0],
    }


def test_active_control_result_shapes_are_exact_and_use_strict_handle_types() -> None:
    assert generated.SIMULATION_CONTROL_SOURCE_KIND_VALUES == ("none", "local", "remote")
    Connection._validate_typed_result(
        "simulation_control_status", _owned(_status(claimed=False))
    )
    Connection._validate_typed_result(
        "simulation_claim_control",
        _owned({"control": {"token": "lease", "model_generation": 4}, "status": _status()}),
    )
    for op in ("simulation_renew_control", "simulation_release_control"):
        Connection._validate_typed_result(op, _owned({"changed": True, "status": _status()}))
    mutation = _owned(
        {"committed": True, "observation": _observation(), "status": _status()}
    )
    for op in (
        "simulation_set_control",
        "simulation_set_actuators",
        "simulation_step",
        "simulation_reset",
        "simulation_apply_state",
        "simulation_forward",
    ):
        Connection._validate_typed_result(op, mutation)

    with pytest.raises(TypeError, match="nonempty_string"):
        Connection._validate_typed_result(
            "simulation_claim_control",
            _owned({"control": {"token": "", "model_generation": 4}, "status": _status()}),
        )
    with pytest.raises(TypeError, match="positive_int64"):
        Connection._validate_typed_result(
            "simulation_claim_control",
            _owned({"control": {"token": "lease", "model_generation": 0}, "status": _status()}),
        )


def test_synthetic_shape_covers_every_primitive_and_nested_length_path() -> None:
    shapes = {
        "sized": {
            "fields": {
                "count": {"type": "nonnegative_int64", "required": True},
                "values": {
                    "type": "array<finite_float>",
                    "length_from": "count",
                    "required": True,
                },
            }
        },
        "all": {
            "fields": {
                "text": {"type": "string", "required": True},
                "name": {"type": "nonempty_string", "required": True},
                "enabled": {"type": "bool", "required": True},
                "ratio": {"type": "finite_float", "required": True},
                "index": {"type": "nonnegative_int64", "required": True},
                "generation": {"type": "positive_int64", "required": True},
                "mask": {"type": "positive_uint32", "required": True},
                "blob": {"type": "binary", "required": True},
                "scalar": {"type": "literal", "value": "float64", "required": True},
                "vectors": {"type": "array<sized>", "required": True},
                "optional": {"type": "string", "required": False},
            }
        },
    }
    value = _owned(
        {
            "text": "",
            "name": "motor",
            "enabled": True,
            "ratio": 0.5,
            "index": 0,
            "generation": 1,
            "mask": 1,
            "blob": b"bytes",
            "scalar": "float64",
            "vectors": [{"count": 2, "values": [1.0, 2.0]}],
        }
    )
    validate_shape(value, "all", shapes)
    for replacement in (1, math.inf, math.nan):
        assert isinstance(value, WireMap)
        bad = WireMap(
            tuple((name, replacement if name == "ratio" else item) for name, item in value.entries)
        )
        with pytest.raises(TypeError):
            validate_shape(bad, "all", shapes)


def _generator_module():
    path = Path(__file__).resolve().parents[2] / "UnrealRoboticsLab" / "wire" / "gen_wire.py"
    if not path.is_file():
        pytest.skip("plugin generator is not checked out beside the bridge")
    spec = importlib.util.spec_from_file_location("urlab_test_gen_wire", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generator_rejects_request_shape_cycles() -> None:
    generator = _generator_module()
    cyclic = {
        "a": {"fields": {"b": {"type": "b", "required": True}}},
        "b": {"fields": {"a": {"type": "a", "required": True}}},
    }
    with pytest.raises(ValueError, match="cycle"):
        generator.validate_request_shapes(cyclic)


def test_generator_rejects_active_op_with_missing_metadata() -> None:
    generator = _generator_module()
    schema = copy.deepcopy(generator._load())
    del schema["messages"]["simulation_describe"]["service"]
    with pytest.raises(ValueError, match="lacks explicit metadata.*service"):
        generator.collect(schema)


def test_generator_rejects_active_op_without_exact_result_shape() -> None:
    generator = _generator_module()
    schema = copy.deepcopy(generator._load())
    del schema["protocol_v2_result_shapes"]["simulation_claim_control"]
    with pytest.raises(ValueError, match="has no exact result shape"):
        generator.collect(schema)
