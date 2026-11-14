from __future__ import annotations

import math

import numpy as np
import pytest

from urlab_client._wire.operation_schema import validate_request_body
from urlab_client.interaction import (InteractionDrag, InteractionGrant, InteractionSourceIdentity,
                                      InteractionWrench, MujocoInteractionHandler)

_GRANT = InteractionGrant("token", InteractionSourceIdentity("boot", "stream", 1, "rev"), "viewer", 0, 5.0)


def test_wrench_wire_round_trip_and_schema():
    wrench = InteractionWrench(2, (1, 2, 3), (0, 0, 1), body_frame=True, point_m=(0.1, 0, 0),
                               duration_s=0.2, channel="drag")
    wire = wrench.to_wire()
    validate_request_body("interaction_submit", {"grant": _GRANT.to_wire(), "wrench": wire})
    assert InteractionWrench.from_wire(wire) == wrench
    plain = InteractionWrench(0, (1, 0, 0), (0, 0, 0)).to_wire()
    assert set(plain) == {"body_index", "force_n", "torque_nm", "interaction_id"}
    validate_request_body("interaction_submit", {"grant": _GRANT.to_wire(), "wrench": plain})


def test_wrench_identity_and_validation():
    first = InteractionWrench(0, (1, 0, 0), (0, 0, 0)); second = InteractionWrench(0, (1, 0, 0), (0, 0, 0))
    assert first.interaction_id != second.interaction_id and first.renewed().interaction_id != first.interaction_id
    assert first.renewed(force_n=(2, 0, 0)).force_n == (2.0, 0.0, 0.0)
    for bad in ({"duration_s": -1}, {"duration_s": 31}, {"duration_s": math.inf}, {"channel": ""},
                {"point_m": (1, 2)}, {"body_frame": 1}):
        with pytest.raises(ValueError): InteractionWrench(0, (0, 0, 0), (0, 0, 0), **bad)


def test_drag_streams_holds_on_one_channel():
    sent = []
    drag = InteractionDrag(sent.append, 3, lease_s=0.1, channel="mouse")
    drag.update((1, 0, 0), point_m=(0, 0, 1)); drag.update((2, 0, 0)); drag.release()
    assert [(w.channel, w.duration_s, w.force_n[0]) for w in sent] == [
        ("mouse", 0.1, 1.0), ("mouse", 0.1, 2.0), ("mouse", 0.0, 0.0)]
    assert len({w.interaction_id for w in sent}) == 3
    with pytest.raises(ValueError): InteractionDrag(sent.append, 0, lease_s=0)


_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="slider" euler="0 0 90">
      <joint type="slide" axis="1 0 0"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
    <body name="spinner" pos="0 0 1">
      <joint type="hinge" axis="0 0 1"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _mujoco():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_XML); data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return mujoco, model, data


def _step(mujoco, model, data, handler, wrenches):
    token = handler.begin_next_step(tuple((str(index), w) for index, w in enumerate(wrenches)))
    mujoco.mj_step(model, data); handler.finish_next_step(token)


def test_mujoco_handler_frames_point_and_restore():
    mujoco, model, data = _mujoco(); handler = MujocoInteractionHandler(model, data)
    assert handler.validate_target(2) and not handler.validate_target(3)
    data.xfrc_applied[1] = [0, 0, 0, 0, 0, 0.5]
    _step(mujoco, model, data, handler, [InteractionWrench(1, (1, 0, 0), (0, 0, 0))])
    assert abs(data.qvel[0]) < 1e-12
    np.testing.assert_allclose(data.xfrc_applied[1], [0, 0, 0, 0, 0, 0.5])
    _step(mujoco, model, data, handler, [InteractionWrench(1, (1, 0, 0), (0, 0, 0), body_frame=True)])
    assert data.qvel[0] > 0
    _step(mujoco, model, data, handler, [InteractionWrench(2, (0, 1, 0), (0, 0, 0), point_m=(1, 0, 1))])
    assert data.qvel[1] > 0


def test_held_wrench_integrates_force_times_duration():
    mujoco, model, data = _mujoco(); handler = MujocoInteractionHandler(model, data)
    wrench = InteractionWrench.hold(1, (1, 0, 0), duration_s=0.1, body_frame=True)
    for _ in range(10): _step(mujoco, model, data, handler, [wrench])
    assert data.qvel[0] == pytest.approx(0.1, rel=1e-6)
