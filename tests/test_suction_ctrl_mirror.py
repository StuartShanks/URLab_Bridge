# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""set_suction must mirror into the client's local ctrl buffer.

The step request streams `ctrl_array` positionally over ALL server
actuators (`_build_step_request`), and the server maps it onto every
actuator via SetNetworkControl. `set_suction` used to be a bare RPC
passthrough that only wrote the ENGINE-side value — so the very next
client.step() re-streamed the stale local 0.0 and clobbered the suction
back off. Live consequence: the held object dropped off the cup at every
mirror-sync step (the HomeInterior book-pick failures).
"""

from __future__ import annotations

import numpy as np
import pytest

from urlab_client import URLabClient


@pytest.fixture(scope="module")
def suction_handshake(tmp_path_factory):
    import mujoco

    mjcf = """
    <mujoco model="suction_test">
      <worldbody>
        <body name="bot_base" pos="0 0 0.2">
          <joint name="bot_j1" type="hinge" axis="0 0 1" range="-3 3"/>
          <geom type="capsule" size="0.02 0.05" fromto="0 0 0 0.1 0 0"/>
          <body name="bot_cup" pos="0.1 0 0">
            <geom name="bot_cup_geom" type="cylinder" size="0.03 0.01"
                  margin="0.03" gap="0.03"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="bot_j1" joint="bot_j1" kp="50"/>
        <adhesion name="bot_suction" body="bot_cup" ctrlrange="0 1" gain="100"/>
      </actuator>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(mjcf)
    path = tmp_path_factory.mktemp("mjb") / "suction_test.mjb"
    mujoco.mj_saveModel(model, str(path))
    return {
        "op": "hello_ok",
        "session_id": "s",
        "urlab_version": "u",
        "mujoco_version": mujoco.__version__,
        "mjb": path.read_bytes(),
        "articulations": [
            {
                "prefix": "bot",
                "default_control_mode": "raw",
                "actuator_types": {"j1": "position", "suction": "adhesion"},
            }
        ],
        "global_cameras": {},
        "entities": {},
    }


@pytest.fixture
def client(suction_handshake):
    c = URLabClient(step_mode="direct")
    c.mujoco_version_check = False
    c._apply_handshake(suction_handshake)
    # Advertise set_suction so the pre-fix generic passthrough would also
    # resolve it; the hand-written method takes precedence when present.
    c._ops_meta = dict(getattr(c, "_ops_meta", {}) or {})
    c._ops_meta["set_suction"] = {"namespace": "runtime"}
    # Stub the transport: capture RPCs, reply ok.
    c._sent = []
    def _rpc(op, payload, expected_op=None, **kw):
        c._sent.append((op, dict(payload)))
        return {"op": f"{op}_ok"}
    c._rpc = _rpc
    return c


def _suction_slot(art):
    a = art.actuators["suction"]
    assert a.trn_type == "body", a.trn_type
    return a._local_index


def test_set_suction_mirrors_into_ctrl_array(client):
    """The bug: engine got 1.0 but ctrl_array stayed 0.0, so the next
    step() streamed the stale 0.0 back over the engine value."""
    art = client.articulations["bot"]
    idx = _suction_slot(art)
    assert art.ctrl_array[idx] == 0.0

    client.runtime.set_suction(articulation="bot", value=1.0)

    # RPC still goes out unchanged...
    assert client._sent and client._sent[-1][0] == "set_suction"
    assert client._sent[-1][1]["value"] == 1.0
    # ...and the local buffer now agrees with the engine.
    assert art.ctrl_array[idx] == 1.0


def test_step_request_reasserts_suction(client):
    """The actual failure path: the outgoing step ctrl must carry the
    suction value instead of clobbering it back to zero."""
    art = client.articulations["bot"]
    idx = _suction_slot(art)
    client.runtime.set_suction(articulation="bot", value=1.0)
    req = art._build_step_request(control_mode=None)
    assert req["ctrl"][idx] == 1.0


def test_set_suction_clamps_mirror_to_unit_range(client):
    """Server clamps to [0,1]; the mirror must match the engine state,
    not the raw argument."""
    art = client.articulations["bot"]
    idx = _suction_slot(art)
    client.runtime.set_suction(articulation="bot", value=7.5)
    assert art.ctrl_array[idx] == 1.0
    client.runtime.set_suction(articulation="bot", value=-2.0)
    assert art.ctrl_array[idx] == 0.0


def test_set_suction_unknown_articulation_still_rpcs(client):
    """Mirroring is best-effort: an unknown articulation name must not
    break the RPC (the server is the authority on name resolution)."""
    client.runtime.set_suction(articulation="nope", value=1.0)
    assert client._sent[-1][0] == "set_suction"
    # and the known articulation's buffer is untouched
    art = client.articulations["bot"]
    assert art.ctrl_array[_suction_slot(art)] == 0.0
