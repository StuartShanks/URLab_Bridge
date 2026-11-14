# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unit tests for putting an in-memory MjModel on the wire (plan step 12, gap 1).

The interesting cases are the two ways this can go silently wrong: MuJoCo's
``mj_saveLastXML`` handing back a *different* model's XML, and a compiled MJB
crossing a MuJoCo version boundary.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from urlab_client import model_transfer  # noqa: E402
from urlab_client.model_transfer import (  # noqa: E402
    ModelVersionMismatch,
    compiled_model_bytes,
    model_fingerprint,
    recover_xml,
    send_model,
    server_mujoco_version,
)
from urlab_client.renderer import Renderer  # noqa: E402

XML_A = """
<mujoco>
  <worldbody>
    <camera name="cam0"/>
    <body name="a"><geom size="0.1"/></body>
  </worldbody>
</mujoco>
"""

XML_B = """
<mujoco>
  <worldbody>
    <body name="b1"><geom size="0.2"/></body>
    <body name="b2"><geom size="0.3"/></body>
  </worldbody>
</mujoco>
"""


class _FakeClient:
    def __init__(self):
        self.loaded = []

    def load_xml(self, xml, **kwargs):
        self.loaded.append(("xml", xml, kwargs))

    def load_mjb(self, mjb, **kwargs):
        self.loaded.append(("mjb", mjb, kwargs))

    def claim_owner(self, ttl_s=30.0, *, wait_timeout_s=30.0):
        return object()

    def renew_owner(self, owner, ttl_s=30.0):
        return {"changed": True}

    def release_owner(self, owner):
        return {"changed": True}

    def wait(self, value, *, wait_timeout_s=30.0):
        return value

    def install_xml(self, owner, expected_revision, xml, **kwargs):
        self.loaded.append(("xml", xml, kwargs))
        return {"scene_revision": "typed-revision"}

    def install_mjb(self, owner, expected_revision, mjb, **kwargs):
        self.loaded.append(("mjb", mjb, kwargs))
        return {"scene_revision": "typed-revision"}


# -- fingerprint / recovery ------------------------------------------------
def test_fingerprint_separates_two_models():
    a = mujoco.MjModel.from_xml_string(XML_A)
    b = mujoco.MjModel.from_xml_string(XML_B)
    assert model_fingerprint(a) != model_fingerprint(b)


def test_recover_xml_round_trips_the_last_parsed_model():
    model = mujoco.MjModel.from_xml_string(XML_A)
    text = recover_xml(model)
    assert text is not None and "<mujoco" in text
    assert model_fingerprint(mujoco.MjModel.from_xml_string(text)) == \
        model_fingerprint(model)


def test_recover_xml_refuses_another_models_xml():
    """The trap: mj_saveLastXML serialises the last model *parsed*, not the one
    it is handed -- verified, and it does not even warn. Recovery must notice."""
    model_a = mujoco.MjModel.from_xml_string(XML_A)
    mujoco.MjModel.from_xml_string(XML_B)      # A is no longer "last"
    assert recover_xml(model_a) is None


def test_recover_xml_refuses_a_model_that_needs_asset_files(tmp_path):
    # A model whose meshes live on disk cannot be shipped from memory alone:
    # the recovered XML's file= paths resolve against a meshdir we cannot know.
    obj = tmp_path / "cube.obj"
    obj.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
        "f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n"
    )
    xml = tmp_path / "m.xml"
    xml.write_text(
        '<mujoco><asset><mesh name="m" file="cube.obj"/></asset>'
        '<worldbody><body><geom type="mesh" mesh="m"/></body></worldbody></mujoco>'
    )
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert recover_xml(model) is None


# -- MJB version gate ------------------------------------------------------
def test_compiled_bytes_round_trip_when_versions_agree(monkeypatch, tmp_path):
    monkeypatch.setenv("URLAB_SERVER_MUJOCO_VERSION", mujoco.__version__)
    model = mujoco.MjModel.from_xml_string(XML_A)
    blob = compiled_model_bytes(model)
    path = tmp_path / "m.mjb"
    path.write_bytes(blob)
    assert model_fingerprint(mujoco.MjModel.from_binary_path(str(path))) == \
        model_fingerprint(model)


def test_mjb_route_refuses_version_skew_and_names_both(monkeypatch):
    monkeypatch.setenv("URLAB_SERVER_MUJOCO_VERSION", "9.9.9")
    model = mujoco.MjModel.from_xml_string(XML_A)
    with pytest.raises(ModelVersionMismatch) as excinfo:
        compiled_model_bytes(model)
    message = str(excinfo.value)
    assert mujoco.__version__ in message and "9.9.9" in message
    assert "model_xml=" in message                 # the fix is named
    assert excinfo.value.client_version == mujoco.__version__
    assert excinfo.value.server_version == "9.9.9"


def test_version_skew_can_be_overridden(monkeypatch):
    monkeypatch.setenv("URLAB_SERVER_MUJOCO_VERSION", "9.9.9")
    model = mujoco.MjModel.from_xml_string(XML_A)
    assert compiled_model_bytes(model, allow_version_skew=True)


def test_server_version_is_unknown_without_a_report(monkeypatch):
    monkeypatch.delenv("URLAB_SERVER_MUJOCO_VERSION", raising=False)
    assert server_mujoco_version() is None
    assert server_mujoco_version(SimpleNamespace(metadata=SimpleNamespace())) is None
    model = mujoco.MjModel.from_xml_string(XML_A)
    with pytest.raises(ModelVersionMismatch, match="did not report"):
        compiled_model_bytes(model)


def _connected(version):
    """A client whose connection metadata reports ``version``."""
    return SimpleNamespace(connection=SimpleNamespace(
        metadata=SimpleNamespace(mujoco_version=version)))


def test_reported_server_version_gates_mjb(monkeypatch):
    monkeypatch.delenv("URLAB_SERVER_MUJOCO_VERSION", raising=False)
    model = mujoco.MjModel.from_xml_string(XML_A)
    assert compiled_model_bytes(model, server=_connected(mujoco.__version__))
    with pytest.raises(ModelVersionMismatch, match="9.9.9"):
        compiled_model_bytes(model, server=_connected("9.9.9"))


def test_reported_version_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv("URLAB_SERVER_MUJOCO_VERSION", mujoco.__version__)
    model = mujoco.MjModel.from_xml_string(XML_A)
    with pytest.raises(ModelVersionMismatch):
        compiled_model_bytes(model, server=_connected("9.9.9"))
    server = SimpleNamespace(_connection=SimpleNamespace(
        metadata=SimpleNamespace(mujoco_version="9.9.9")))
    assert server_mujoco_version(server) == "9.9.9"


# -- route selection -------------------------------------------------------
def test_supplied_xml_wins(tmp_path):
    xml = tmp_path / "scene.xml"
    xml.write_text(XML_A)
    client = _FakeClient()
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert send_model(client, model, model_xml=str(xml)) == "xml"
    assert client.loaded[0][0] == "xml" and client.loaded[0][1] == str(xml)


def test_recovered_xml_is_used_when_it_verifies():
    client = _FakeClient()
    model = mujoco.MjModel.from_xml_string(XML_A)   # last parsed -> recoverable
    assert send_model(client, model) == "xml_recovered"
    assert client.loaded[0][0] == "xml"


def test_falls_back_to_mjb_when_xml_cannot_be_recovered(monkeypatch):
    monkeypatch.setenv("URLAB_SERVER_MUJOCO_VERSION", mujoco.__version__)
    monkeypatch.setattr(model_transfer, "recover_xml", lambda model: None)
    monkeypatch.setattr(model_transfer, "recover_xml_and_assets", lambda model, **_: None)
    client = _FakeClient()
    model = mujoco.MjModel.from_xml_string(XML_A)
    assert send_model(client, model) == "mjb"
    kind, blob, _kw = client.loaded[0]
    assert kind == "mjb" and isinstance(blob, bytes) and blob


def test_unrecoverable_model_on_a_skewed_server_refuses_to_guess(monkeypatch):
    monkeypatch.setenv("URLAB_SERVER_MUJOCO_VERSION", "3.11.1")
    monkeypatch.setattr(model_transfer, "local_mujoco_version", lambda: "3.11.0")
    monkeypatch.setattr(model_transfer, "recover_xml", lambda model: None)
    monkeypatch.setattr(model_transfer, "recover_xml_and_assets", lambda model, **_: None)
    client = _FakeClient()
    model = mujoco.MjModel.from_xml_string(XML_A)
    with pytest.raises(ModelVersionMismatch, match="3.11.0"):
        send_model(client, model)
    assert client.loaded == []      # nothing corrupt was sent


# -- as the Renderer uses it ----------------------------------------------
def test_renderer_reports_the_route_it_took(tmp_path):
    xml = tmp_path / "scene.xml"
    xml.write_text(XML_A)
    model = mujoco.MjModel.from_xml_path(str(xml))
    client = _FakeClient()
    client.render_mjdata = lambda *a, **k: {}      # never called here
    with Renderer(model, client=client, model_xml=str(xml)) as r:
        assert r.model_route == "xml"
    assert client.loaded[0][0] == "xml"


def test_renderer_surfaces_a_version_mismatch_at_construction(monkeypatch):
    monkeypatch.setenv("URLAB_SERVER_MUJOCO_VERSION", "9.9.9")
    monkeypatch.setattr("urlab_client.renderer.recover_xml", lambda model: None)
    monkeypatch.setattr("urlab_client.renderer.recover_xml_and_assets", lambda model, **_: None)
    model = mujoco.MjModel.from_xml_string(XML_A)
    with pytest.raises(ModelVersionMismatch):
        Renderer(model, client=_FakeClient())


def test_compiled_bytes_are_a_real_mjb():
    """Guards the buffer plumbing: mj_saveModel writes into a preallocated
    array, and getting the size wrong would ship a truncated model."""
    model = mujoco.MjModel.from_xml_string(XML_A)
    blob = compiled_model_bytes(model, allow_version_skew=True)
    assert len(blob) == int(mujoco.mj_sizeModel(model))
    assert np.frombuffer(blob[:4], np.uint8).any()


def test_by_reference_texture_extraction_via_mj_loadTexture(tmp_path):
    """MuJoCo 4.x supports by-reference textures (embed="false", tex_adr == -1).
    _encode_texture_png must decode them via mj_loadTexture rather than indexing tex_data[-1:]."""
    if not hasattr(mujoco, "mj_loadTexture"):
        pytest.skip("mujoco build lacks mj_loadTexture")
    png_path = tmp_path / "checker.png"
    arr = np.full((4, 4, 3), (10, 200, 30), dtype=np.uint8)
    png_path.write_bytes(model_transfer._encode_png(arr))
    xml = f"""
<mujoco model="byref_tex">
  <asset>
    <texture name="t" type="2d" file="{png_path}" embed="false"/>
    <material name="m" texture="t"/>
  </asset>
  <worldbody>
    <geom type="box" size="0.1 0.1 0.1" material="m"/>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    assert int(model.tex_adr[0]) < 0
    png_bytes, type_str, gridsize, gridlayout = model_transfer._encode_texture_png(model, 0)
    assert type_str == "2d"
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
