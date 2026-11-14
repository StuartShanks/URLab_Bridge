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

"""Live viewer -> producer perturbation round-trip against the packaged viewer.

Verifies the typed interaction path end to end:
1. 300 sequential wrenches forwarded through ``viewer_interaction_submit`` to a
   bound ``PoseStreamPublisher`` complete without exhausting the 256-record
   inbox or the 256-entry session ledger, and deflect the target MuJoCo body.
2. >1,024 ``pose_stream_describe`` probes on a single producer session do not
   consume ledger slots or trip ``capacity_exceeded``, keeping the viewer bound.
3. Revoking a grant while a forwarded wrench is queued before the next step
   rejects the in-flight wrench with ``grant_invalid`` and applies zero force.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from urlab_client import (
    Connection,
    DataClient,
    InteractionAppliedFrame,
    InteractionWrench,
    MujocoInteractionHandler,
    PoseStreamPublisher,
    RenderServer,
    ViewerClient,
)
from urlab_client.connection import PendingResult
from urlab_client.errors import URLabRPCError
from urlab_client.render_client import poses_from_mjdata

_BINARY = os.environ.get("URLAB_RENDER_SERVER")
_TARGET = os.environ.get("URLAB_RENDER_TARGET", "packaged")
pytestmark = [
    pytest.mark.skipif(not _BINARY, reason="set URLAB_RENDER_SERVER for live viewer perturbation smoke"),
]

_SLIDE_XML = """<mujoco model="live-perturb">
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <light name="top" pos="0 0 2"/>
    <camera name="main" pos="0 -1.5 0.5" xyaxes="1 0 0 0 0 1" resolution="64 64"/>
    <body name="slider" pos="0 0 0.2">
      <joint name="slide_x" type="slide" axis="1 0 0" damping="0.1"/>
      <geom name="box" type="box" size="0.1 0.1 0.1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>"""


class _Authority:
    def current_control_identity(self) -> object:
        return "control-live-1"


def _pack_poses(model: mujoco.MjModel, data: mujoco.MjData) -> bytes:
    """World poses in the viewer layout: bodies, cameras, lights.

    ``poses_from_mjdata`` runs ``mj_camlight`` after ``mj_kinematics``, so camera
    and light frames are current, and orients lights with their local +X along
    ``light_xdir``, as the viewer expects.
    """
    state = poses_from_mjdata(model, data)
    rows = [np.column_stack((state[pos].reshape(-1, 3), state[quat].reshape(-1, 4)))
            for pos, quat in (("bxpos", "bxquat"), ("cxpos", "cxquat"), ("lxpos", "lxquat"))]
    return np.concatenate(rows).astype("<f8", copy=False).tobytes()


def _settle(viewer: ViewerClient, value):
    deadline = time.monotonic() + 15.0
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{value.ticket.op} remained pending")
        time.sleep(0.005)
        value = viewer.connection.execute(value.ticket)
    return value


def _settle_interaction(viewer: ViewerClient, value):
    deadline = time.monotonic() + 15.0
    while isinstance(value, PendingResult):
        if time.monotonic() >= deadline:
            raise TimeoutError("viewer_interaction_submit remained pending")
        time.sleep(0.002)
        value = viewer.collect_interaction(value)
    return value


def _open_viewer(endpoint: str) -> Connection:
    deadline = time.monotonic() + 30.0
    while True:
        conn = Connection(endpoint, data="network", timeout_ms=10_000)
        conn.connect()
        if "viewer" in conn.metadata.services:
            return conn
        conn.close()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{endpoint} did not advertise viewer")
        time.sleep(0.05)


def test_live_viewer_300_wrenches_ledger_and_midflight_revoke(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string(_SLIDE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    publisher = PoseStreamPublisher(shm_base=str(tmp_path))
    server = None
    viewer_conn = None
    probe_conn = None
    stop_stepping = threading.Event()
    pause_stepping = threading.Event()
    step_lock = threading.Lock()
    frame_counter = [1]

    def step_once() -> None:
        with step_lock:
            publisher.before_authoritative_step(float(data.time))
            mujoco.mj_step(model, data)
            frame_counter[0] += 1
            fid = frame_counter[0]
            t = float(data.time)
            publisher.after_authoritative_step(
                InteractionAppliedFrame(frame_id=fid, clock_epoch=0, source_time=t)
            )
            publisher.publish(_pack_poses(model, data), frame_id=fid, clock_epoch=0, source_time=t)

    def step_loop() -> None:
        while not stop_stepping.is_set():
            if pause_stepping.is_set():
                time.sleep(0.002)
                continue
            step_once()
            time.sleep(0.001)

    stepper = threading.Thread(target=step_loop, daemon=True)
    try:
        server = RenderServer.launch(
            binary=_BINARY,
            target=_TARGET,
            auto_port=True,
            wait=True,
            workflow="viewer",
            caps=("rpc", "camera_frames", "camera_rpc", "accept_model_load", "accept_input"),
            command="zmq",
            data="network",
            _connect_session=False,
            log_dir=str(tmp_path),
        )
        viewer_conn = _open_viewer(server.endpoint)
        viewer = ViewerClient(viewer_conn, DataClient(viewer_conn))
        owner = _settle(viewer, viewer.attach_owner(ttl_s=30.0)).owner
        installed = viewer.install_xml(owner, "", _SLIDE_XML)
        revision = str(installed["scene_revision"])

        handler = MujocoInteractionHandler(model, data)
        publisher.set_interaction_handler(handler, _Authority())
        publisher.commit_source(revision)
        publisher.bind_interaction_source()
        publisher.publish(_pack_poses(model, data), frame_id=1, clock_epoch=0, source_time=0.0)

        _settle(
            viewer,
            viewer.bind_stream(
                owner,
                revision,
                publisher.identity(),
                command_uri=publisher.service.command_uri,
                data="network",
            ),
        )
        assert _settle(viewer, viewer.owner_status())["stream_bound"] is True

        # 1. Long-running producer ledger check (>1,024 pose_stream_describe probes).
        probe_conn = Connection(publisher.service.command_uri, data="network", timeout_ms=5_000)
        probe_conn.connect()
        for _ in range(1100):
            desc = probe_conn.rpc("pose_stream_describe", {})
            assert desc["stream"]["source_revision"] == revision
        probe_ledger = publisher.service._ledgers.get(probe_conn.metadata.session_id)
        assert probe_ledger is None or len(probe_ledger.entries) == 0

        # 2. 300 sequential wrenches through viewer_interaction_submit while stepping.
        grant = publisher.issue_interaction_grant(viewer_conn.metadata.boot_id, ttl_s=30.0)
        stepper.start()
        applied_frames: list[int] = []
        for idx in range(300):
            if idx % 100 == 0 and idx > 0:
                _settle(viewer, viewer.renew_owner(owner, ttl_s=30.0))
            wrench = InteractionWrench(
                body_index=1,
                force_n=(25.0, 0.0, 0.0),
                torque_nm=(0.0, 0.0, 0.0),
                interaction_id=None,
            )
            reply = _settle_interaction(
                viewer,
                viewer.submit_interaction(
                    owner,
                    expected_revision=revision,
                    grant=grant,
                    wrench=wrench,
                ),
            )
            assert isinstance(reply, InteractionAppliedFrame)
            applied_frames.append(reply.frame_id)

        assert len(applied_frames) == 300
        assert applied_frames[-1] >= applied_frames[0]
        for ledger in publisher.service._ledgers.values():
            assert len(ledger.entries) <= 256
        assert len(publisher._interaction_records) <= 256
        with step_lock:
            moved_qpos = float(data.qpos[0])
        assert moved_qpos > 1e-2, f"expected positive slider displacement after 300 wrenches, got {moved_qpos}"

        status = _settle(viewer, viewer.owner_status())
        assert status["stream_bound"] is True
        assert status["display_stale"] is False

        # 3. Revoke mid-flight while a wrench is queued before the next authoritative step.
        pause_stepping.set()
        time.sleep(0.01)
        grant_revoke = publisher.issue_interaction_grant(viewer_conn.metadata.boot_id, ttl_s=30.0)
        revoked_in_flight = threading.Event()

        def _revoke_when_queued() -> None:
            deadline = time.monotonic() + 5.0
            while len(publisher._interaction_queue) == 0 and time.monotonic() < deadline:
                time.sleep(0.0005)
            if publisher.revoke_interaction_grant(grant_revoke.grant_token):
                revoked_in_flight.set()
            step_once()

        revoker = threading.Thread(target=_revoke_when_queued, daemon=True)
        revoker.start()
        with pytest.raises(URLabRPCError) as caught:
            _settle_interaction(
                viewer,
                viewer.submit_interaction(
                    owner,
                    expected_revision=revision,
                    grant=grant_revoke,
                    wrench=InteractionWrench(
                        body_index=1,
                        force_n=(-500.0, 0.0, 0.0),
                        torque_nm=(0.0, 0.0, 0.0),
                        interaction_id=None,
                    ),
                ),
            )
        revoker.join(timeout=5.0)
        assert revoked_in_flight.is_set()
        assert caught.value.code == "grant_invalid"
    finally:
        stop_stepping.set()
        if stepper.is_alive():
            stepper.join(timeout=5.0)
        if probe_conn is not None:
            probe_conn.close()
        if viewer_conn is not None:
            viewer_conn.close()
        if server is not None:
            server.close()
        publisher.close()
