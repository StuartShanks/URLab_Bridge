from __future__ import annotations

import pytest

from urlab_client.scene_patch import validate_frame_visualization, validate_scene_patch


def test_scene_patch_accepts_multiple_atomic_sections_and_empty_visualization_selection():
    patch = validate_scene_patch({
        "materials": [{"material_index": 2, "roughness": 0.3, "rgba": [1, 0.5, 0, 1]}],
        "geom_poses": [{"geom_index": 0, "position_m": [1, 2, 3],
                        "quaternion_wxyz": [2, 0, 0, 0]}],
        "visualization_features": [],
    })
    assert patch["materials"][0]["rgba"] == [1.0, 0.5, 0.0, 1.0]
    assert patch["geom_poses"][0]["quaternion_wxyz"] == [1.0, 0.0, 0.0, 0.0]
    assert patch["visualization_features"] == []


def test_scene_patch_rejects_unknown_or_empty_changes():
    with pytest.raises(ValueError, match="unknown fields"):
        validate_scene_patch({"appearance": []})
    with pytest.raises(ValueError, match="at least one supported change"):
        validate_scene_patch({})
    with pytest.raises(ValueError, match="must be non-empty"):
        validate_scene_patch({"lights": []})


def test_scene_patch_rejects_duplicate_targets_and_bad_last_item():
    with pytest.raises(ValueError, match="duplicate material_index"):
        validate_scene_patch({"materials": [
            {"material_index": 0, "emission": 1},
            {"material_index": 0, "roughness": 0.2},
        ]})
    with pytest.raises(ValueError, match="exactly 4"):
        validate_scene_patch({"materials": [
            {"material_index": 0, "emission": 1},
            {"material_index": 1, "rgba": [1, 1, 1]},
        ]})


def test_scene_patch_validates_camera_and_environment_as_complete_ranges():
    value = validate_scene_patch({
        "cameras": [{"name": "front", "optics": {
            "resolution": {"width": 640, "height": 480},
            "projection": "perspective", "vertical_fov_degrees": 45,
            "orthographic_width_m": 0, "clip_near_m": 0.01,
            "clip_far_m": 100,
        }}],
        "environment": {"ambient_color_rgba": [0, 0, 0, 1],
                        "ambient_intensity": 0.5, "skybox_enabled": False},
    })
    assert value["cameras"][0]["optics"]["resolution"] == {"width": 640, "height": 480}
    assert value["environment"]["skybox_enabled"] is False

    with pytest.raises(ValueError, match="complete optics"):
        validate_scene_patch({"cameras": [{"name": "front", "optics": {"resolution": {"width": 1, "height": 1}}}]})
    with pytest.raises(ValueError, match="outside its valid range"):
        validate_scene_patch({"environment": {"ambient_intensity": -1}})


def test_scene_patch_rejects_unrecognized_visualization_features():
    with pytest.raises(ValueError, match="unsupported feature"):
        validate_scene_patch({"visualization_features": ["made_up"]})


def test_cartesian_visualization_requires_immutable_payload_views():
    view = {"payload": {"blob_id": "blob-1", "sha256": "abc"},
            "byte_offset": 0, "byte_length": 36}
    result = validate_frame_visualization({
        "deformables": [{"name": "flex", "vertex_positions_cm": view}],
        "debug_meshes": [{"name": "contacts", "rgba": [1, 0, 0, 1],
                          "positions_cm": view, "triangles": {**view, "byte_length": 12}}],
    })
    assert result["deformables"][0]["vertex_positions_cm"]["byte_length"] == 36
    assert result["debug_meshes"][0]["rgba"] == [1.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="positive byte length"):
        validate_frame_visualization({"debug_meshes": [{
            "name": "bad", "rgba": [1, 1, 1, 1], "positions_cm": {**view, "byte_length": 0},
            "triangles": view,
        }]})
