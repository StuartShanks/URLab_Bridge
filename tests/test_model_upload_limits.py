# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""The client's asset-count ceiling mirrors the server's and is enforced."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from urlab_client import _model_upload
from urlab_client._model_upload import MAX_ASSETS, flatten_model, require_asset_count

# FURLabRenderSourceIngress::MaxSourceRefs - 1 (one ref is the primary model).
SERVER_MAX_ASSETS = 62

_SERVER_HEADER = (
    Path(__file__).resolve().parents[2]
    / "UnrealRoboticsLab/Source/URLab/Public/Bridge/RenderSourceIngress.h"
)


def test_client_ceiling_matches_server() -> None:
    assert MAX_ASSETS == SERVER_MAX_ASSETS


@pytest.mark.skipif(not _SERVER_HEADER.is_file(), reason="plugin checkout not beside the bridge")
def test_client_ceiling_matches_server_header() -> None:
    text = _SERVER_HEADER.read_text(encoding="utf-8")
    refs = int(re.search(r"MaxSourceRefs\s*=\s*(\d+);", text).group(1))
    assert re.search(r"MaxAssets\s*=\s*MaxSourceRefs\s*-\s*1;", text)
    assert MAX_ASSETS == refs - 1


def test_require_asset_count() -> None:
    assert require_asset_count(MAX_ASSETS) == MAX_ASSETS
    with pytest.raises(ValueError, match=str(MAX_ASSETS)):
        require_asset_count(MAX_ASSETS + 1)


def _model_with_meshes(tmp_path: Path, count: int) -> Path:
    meshes = "".join(f'<mesh name="m{i}" file="m{i}.obj"/>' for i in range(count))
    for i in range(count):
        (tmp_path / f"m{i}.obj").write_text("v 0 0 0\n")
    path = tmp_path / "model.xml"
    path.write_text(f"<mujoco><asset>{meshes}</asset></mujoco>")
    return path


def test_flatten_accepts_the_ceiling(tmp_path: Path) -> None:
    _, assets = flatten_model(_model_with_meshes(tmp_path, MAX_ASSETS))
    assert len(assets) == MAX_ASSETS


def test_flatten_rejects_above_the_ceiling(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at most"):
        flatten_model(_model_with_meshes(tmp_path, MAX_ASSETS + 1))


def test_docstrings_cite_no_removed_server_guard() -> None:
    source = Path(_model_upload.__file__).read_text(encoding="utf-8")
    assert "RpcHandlers_ModelUpload" not in source
    assert "IsBareFilename" not in source
