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

"""Unit tests for legacy registry parsing and command transport selection."""

from __future__ import annotations

import json
import os
import socket
import time

import pytest

from urlab_client.discovery import (
    DEFAULT_PORT_BASE,
    DEFAULT_PORT_STRIDE,
    RegistryEntry,
    _derive_ports,
    default_registry_dir,
    discover,
    parse_host_port,
    pid_alive,
)


def _parse_endpoint(endpoint):
    """(host, port) for an endpoint, defaulting to the standard step port."""
    host, port = parse_host_port(endpoint, default_port=DEFAULT_PORT_BASE)
    return host, int(port)


# -- pid_alive --------------------------------------------------------------

def test_pid_alive_self():
    assert pid_alive(os.getpid()) is True


def test_pid_alive_invalid():
    assert pid_alive(0) is False
    assert pid_alive(-1) is False


def test_pid_alive_dead_pid():
    # A very high PID is almost certainly not running.
    assert pid_alive(4_000_000_000) is False


# -- port + endpoint helpers ------------------------------------------------

def test_derive_ports_default():
    step, state, cam = _derive_ports(0)
    assert (step, state, cam) == (5559, 5560, 5561)
    step, state, cam = _derive_ports(2)
    assert (step, state, cam) == (5579, 5580, 5581)


def test_parse_endpoint_forms():
    assert _parse_endpoint("host:6000") == ("host", 6000)
    assert _parse_endpoint("tcp://1.2.3.4:5559") == ("1.2.3.4", 5559)
    assert _parse_endpoint("myhost") == ("myhost", DEFAULT_PORT_BASE)


def test_default_registry_dir_env_override(monkeypatch):
    monkeypatch.setenv("URLAB_REGISTRY_DIR", os.path.join("X", "reg"))
    assert default_registry_dir() == os.path.join("X", "reg")


# -- RegistryEntry ----------------------------------------------------------

def _reg_dict(**over):
    # The host is this machine's, because the pid half of the liveness rule only
    # applies to an entry written locally (a remote pid cannot be checked from
    # here). Tests that only care about the parsed fields override it.
    base = {
        "instance_id": "inst-a",
        "index": 1,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "step_port": 5569,
        "state_port": 5570,
        "cam_base_port": 5571,
        "manager_present": True,
        "busy": False,
        "urlab_version": "urlab/test",
        "capabilities": ["render_sync", "model_upload"],
        "registry_written_at": 123.0,
    }
    base.update(over)
    return base


def test_instance_from_registry_and_address():
    inst = RegistryEntry.from_registry(_reg_dict(host="myhost"))
    assert inst.address == "tcp://myhost"
    assert inst.step_port == 5569
    assert inst.source == "registry"
    assert inst.capabilities == ("render_sync", "model_upload")


def test_instance_has_caps_superset():
    inst = RegistryEntry.from_registry(_reg_dict())
    assert inst.has_caps(None) is True
    assert inst.has_caps([]) is True
    assert inst.has_caps(["render_sync"]) is True
    assert inst.has_caps(["render_sync", "model_upload"]) is True
    assert inst.has_caps(["render_sync", "gpu_direct"]) is False


def test_instance_is_stale():
    inst = RegistryEntry.from_registry(_reg_dict(), mtime=time.time() - 100.0)
    assert inst.is_stale(ttl_s=30.0) is True
    assert inst.is_stale(ttl_s=200.0) is False
    # No mtime (static instance) is never stale.
    fresh = RegistryEntry.from_registry(_reg_dict())
    assert fresh.is_stale(ttl_s=1.0) is False



# -- discover ---------------------------------------------------------------

def _write_reg(directory, name, data, *, mtime=None):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_discover_filters_dead_and_stale(tmp_path):
    directory = str(tmp_path)
    _write_reg(directory, "inst-a_1.json", _reg_dict(instance_id="alive", pid=os.getpid()))
    _write_reg(
        directory,
        "inst-b_2.json",
        _reg_dict(instance_id="dead", pid=4_000_000_000, index=2),
    )
    old = time.time() - 500.0
    _write_reg(
        directory,
        "inst-c_3.json",
        _reg_dict(instance_id="stale", pid=os.getpid(), index=3),
        mtime=old,
    )

    alive = discover(directory, ttl_s=30.0)
    ids = {i.instance_id for i in alive}
    assert ids == {"alive"}

    full = discover(directory, include_dead=True, include_stale=True)
    assert {i.instance_id for i in full} == {"alive", "dead", "stale"}


def test_discover_skips_corrupt_file(tmp_path):
    directory = str(tmp_path)
    _write_reg(directory, "good_1.json", _reg_dict(instance_id="good", pid=os.getpid()))
    with open(os.path.join(directory, "bad_2.json"), "w", encoding="utf-8") as handle:
        handle.write("{not valid json")
    alive = discover(directory)
    assert {i.instance_id for i in alive} == {"good"}
