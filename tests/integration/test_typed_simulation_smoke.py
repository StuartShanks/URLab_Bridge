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

"""Live packaged acceptance for the typed simulation workflow over ZMQ.

The packaged server is launched with ``-URLabWorkflow=simulation`` and a native
source manifest naming ``tests/fixtures/golden_scene.xml``, in the stepped clock.
Using only the public :class:`SimulationClient` API, the test verifies:

1. the installed model is described with the fixture's joints, actuators,
   sensors and cameras, and the stepped clock reports the fixture timestep;
2. one session claims control while a second, independent session is refused
   with ``control_claimed`` yet can still observe;
3. ``set_control`` commits ctrl without advancing time, and ``step`` advances
   ``step_sequence``/``time`` and moves ``qpos`` exactly as a local MuJoCo run
   of the same fixture and controls does;
4. a camera stream configured under the control lease delivers frames over the
   selected data path whose ``source_time`` tracks the stepped simulation time;
5. after ``release_control`` the stale handle is refused, the second session can
   claim, and the server process exits on close.

Parametrized over network and shared-memory data; both are advertised by the
packaged simulation workflow.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from urlab_client import (
    Connection,
    OutputReader,
    RenderServer,
    SimulationClient,
    URLabRPCError,
)
from urlab_client.connection import PendingResult

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = [
    pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for live simulation smoke"),
]

_FIXTURE = Path(__file__).parents[1] / "fixtures" / "golden_scene.xml"
_CAMERA = "head"


def _settle(connection: Connection, value):
    deadline = time.monotonic() + 30.0
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{value.ticket.op} remained pending")
        time.sleep(0.01)
        value = connection.execute(value.ticket)
    return value


def _claim(client: SimulationClient, generation: int):
    deadline = time.monotonic() + 30.0
    claim = client.claim_control(generation)
    while isinstance(claim, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError("simulation_claim_control remained pending")
        time.sleep(0.01)
        claim = client.collect_claim(claim)
    return claim


def _open_simulation(endpoint: str, data: str) -> Connection:
    deadline = time.monotonic() + 30.0
    while True:
        connection = Connection(endpoint, data=data, timeout_ms=30_000)
        connection.connect()
        if "simulation" in connection.metadata.services:
            return connection
        connection.close()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{endpoint} did not advertise simulation")
        time.sleep(0.05)


def _mean_luma(frame) -> float:
    """Mean of the RGB channels over an rgba8 camera frame."""
    assert frame.encoding == "rgba8", frame.encoding
    px = bytes(frame.pixels)
    total = n = 0
    for y in range(frame.height):
        row = y * frame.stride_bytes
        for x in range(frame.width):
            i = row + 4 * x
            total += px[i] + px[i + 1] + px[i + 2]
            n += 3
    return total / n


def _read_frame_at(reader: OutputReader, source_time: float):
    """Return the first camera frame whose source_time equals ``source_time``."""
    deadline = time.monotonic() + 10.0
    seen = []
    while time.monotonic() < deadline:
        frame = reader.read_latest(timeout_ms=1000)
        if frame is None:
            continue
        seen.append((frame.frame_id, frame.source_time))
        if frame.has_source_time and frame.source_time == pytest.approx(source_time, abs=1e-12):
            return frame
    raise AssertionError(f"no camera frame at source_time={source_time}; saw {seen[-10:]}")


@pytest.mark.parametrize("data", ["network", "shm"])
def test_live_simulation_control_step_and_handoff(tmp_path: Path, data: str) -> None:
    model = mujoco.MjModel.from_xml_path(str(_FIXTURE))
    local = mujoco.MjData(model)
    manifest = tmp_path / "simulation_source.json"
    manifest.write_text(json.dumps({"format": "xml", "path": str(_FIXTURE.resolve())}), encoding="utf-8")

    server = RenderServer.launch(
        binary=_BINARY,
        target=_TARGET,
        auto_port=True,
        wait=True,
        command="zmq",
        data=data,
        workflow="simulation",
        caps=("rpc", "accept_input", "camera_frames", "camera_rpc"),
        extra_args=(f"-URLabSimulationSource={manifest}", "-URLabClock=stepped"),
        _connect_session=False,
        log_dir=str(tmp_path),
    )
    first = second = None
    try:
        first = _open_simulation(server.endpoint, data)
        second = _open_simulation(server.endpoint, data)
        assert first.selected_data == data
        assert second.selected_data == data
        assert first.metadata.session_id != second.metadata.session_id
        sim = SimulationClient(first)
        other = SimulationClient(second)

        # Describe: the server compiled exactly the fixture.
        described = _settle(first, sim.describe())
        identity = described["model"]
        generation = identity["generation"]
        assert generation >= 1
        assert (identity["nq"], identity["nv"], identity["nu"], identity["nsensordata"]) == (
            model.nq, model.nv, model.nu, model.nsensordata)
        assert [j["name"] for j in described["joints"]] == ["shoulder", "elbow"]
        assert [a["name"] for a in described["actuators"]] == ["shoulder_act", "elbow_act"]
        assert [s["name"] for s in described["sensors"]] == ["shoulder_pos", "elbow_pos"]
        assert [c["name"] for c in described["cameras"]] == [_CAMERA]

        clock = _settle(first, sim.clock_status())
        assert clock["mode"] == "stepped"
        assert clock["model_generation"] == generation
        assert clock["time_step_s"] == pytest.approx(model.opt.timestep)

        initial = _settle(first, sim.observe())
        assert initial["step_sequence"] == 0
        assert initial["time"] == 0.0
        assert list(initial["qpos"]) == pytest.approx(local.qpos.tolist(), abs=0.0)
        assert list(initial["ctrl"]) == [0.0, 0.0]
        epoch = initial["clock_epoch"]

        # Claim: exclusive; a second session is refused but still observes.
        assert _settle(first, sim.control_status())["claimed"] is False
        claim = _claim(sim, generation)
        handle = claim.control
        assert handle.model_generation == generation
        assert claim.status["claimed"] is True
        assert claim.status["source_kind"] == "remote"
        with pytest.raises(URLabRPCError) as refused:
            _claim(other, generation)
        assert refused.value.code == "control_claimed"
        assert _settle(second, other.control_status())["claimed"] is True

        # Camera stream under the lease, read over the selected data path.
        configured = _settle(first, sim.configure_camera_stream(handle, _CAMERA, enabled=True, rate_hz=30.0))
        assert configured["enabled"] is True
        assert configured["stream"]["camera_name"] == _CAMERA
        reader = OutputReader(first)
        try:
            stream = reader.open_camera(_CAMERA)
            assert stream["stream_id"] == configured["stream"]["stream_id"]
            frame0 = _read_frame_at(reader, 0.0)
            assert frame0.camera_name == _CAMERA
            assert frame0.scene_revision == stream["source_revision"]
            assert len(frame0.pixels) == frame0.stride_bytes * frame0.height
            assert frame0.clock_epoch == epoch
            # The head camera looks at the lit floor: real content, not black.
            assert _mean_luma(frame0) > 20, _mean_luma(frame0)

            # Write ctrl: committed, echoed, and time does not move.
            ctrl_a = [0.5, -0.3]
            written = _settle(first, sim.set_control(handle, ctrl_a))
            assert written["committed"] is True
            assert list(written["observation"]["ctrl"]) == ctrl_a
            assert written["observation"]["step_sequence"] == 0
            assert written["observation"]["time"] == 0.0
            assert written["status"]["control_revision"] > claim.status["control_revision"]

            # Step: time, step count and qpos advance exactly as MuJoCo implies.
            local.ctrl[:] = ctrl_a
            for _ in range(100):
                mujoco.mj_step(model, local)
            stepped = _settle(first, sim.step(handle, 100))
            obs = stepped["observation"]
            assert stepped["committed"] is True
            assert obs["step_sequence"] == 100
            assert obs["time"] == pytest.approx(local.time, abs=1e-12)
            assert obs["clock_epoch"] == epoch
            np.testing.assert_allclose(obs["qpos"], local.qpos, rtol=0, atol=1e-9)
            np.testing.assert_allclose(obs["qvel"], local.qvel, rtol=0, atol=1e-9)
            # The position actuators drive each joint toward its ctrl target.
            assert obs["qpos"][0] > 0.25 and obs["qpos"][1] < -0.15

            frame1 = _read_frame_at(reader, obs["time"])
            assert frame1.frame_id > frame0.frame_id
            assert frame1.stream_generation == frame0.stream_generation

            # Reverse the controls and step again in several calls.
            ctrl_b = [-0.4, 0.6]
            _settle(first, sim.set_control(handle, ctrl_b))
            local.ctrl[:] = ctrl_b
            for _ in range(150):
                mujoco.mj_step(model, local)
            for count in (50, 50, 50):
                last = _settle(first, sim.step(handle, count))["observation"]
            assert last["step_sequence"] == 250
            assert last["time"] == pytest.approx(local.time, abs=1e-12)
            np.testing.assert_allclose(last["qpos"], local.qpos, rtol=0, atol=1e-9)
            assert last["qpos"][0] < obs["qpos"][0] and last["qpos"][1] > obs["qpos"][1]

            # The independent session observes the same authoritative state.
            seen = _settle(second, other.observe())
            assert seen["step_sequence"] == 250
            assert list(seen["qpos"]) == list(last["qpos"])
            assert list(seen["ctrl"]) == ctrl_b
        finally:
            reader.close()

        # Release: the old handle is dead and the other session may claim.
        released = _settle(first, sim.release_control(handle))
        assert released["changed"] is True
        assert released["status"]["claimed"] is False
        with pytest.raises(URLabRPCError) as stale:
            _settle(first, sim.step(handle, 1))
        assert stale.value.code == "not_control_owner"
        assert _settle(first, sim.observe())["step_sequence"] == 250

        handoff = _claim(other, generation)
        assert handoff.status["claimed"] is True
        moved = _settle(second, other.step(handoff.control, 1))["observation"]
        assert moved["step_sequence"] == 251
        assert _settle(second, other.release_control(handoff.control))["status"]["claimed"] is False
    finally:
        for connection in (second, first):
            if connection is not None:
                connection.close()
        server.close()
    assert not server.is_alive()
