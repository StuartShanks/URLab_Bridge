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

"""Unit tests for the urlab_farm launcher: editor / project resolution and the
launch command line. No editor process is spawned."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from urlab_farm import launcher


def test_find_editor_explicit_file(tmp_path):
    exe = tmp_path / launcher._editor_binary_name()
    exe.write_text("stub")
    assert launcher.find_editor(str(exe)) == exe


def test_find_editor_from_env_root(tmp_path, monkeypatch):
    platform_dir = "Win64" if os.name == "nt" else "Linux"
    bindir = tmp_path / "Engine" / "Binaries" / platform_dir
    bindir.mkdir(parents=True)
    exe = bindir / launcher._editor_binary_name()
    exe.write_text("stub")
    monkeypatch.delenv("UNREAL_ENGINE", raising=False)
    monkeypatch.setenv("UE_ROOT", str(tmp_path))
    assert launcher.find_editor() == exe


def test_find_editor_missing_raises(monkeypatch):
    monkeypatch.delenv("UE_ROOT", raising=False)
    monkeypatch.delenv("UNREAL_ENGINE", raising=False)
    with pytest.raises(FileNotFoundError):
        launcher.find_editor("Z:/no/such/editor.exe")


def test_find_project_explicit(tmp_path):
    proj = tmp_path / "Demo.uproject"
    proj.write_text("{}")
    assert launcher.find_project(str(proj)) == proj


def test_find_project_walks_up(tmp_path, monkeypatch):
    proj = tmp_path / "Demo.uproject"
    proj.write_text("{}")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    assert launcher.find_project() == proj


def test_find_project_missing_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        launcher.find_project()


def test_build_launch_command_flags(tmp_path):
    editor = tmp_path / "UnrealEditor"
    project = tmp_path / "Demo.uproject"
    cmd = launcher.build_launch_command(
        editor, project, 3,
        port_base=5559, port_stride=10, headless=True,
        log_path=str(tmp_path / "i3.log"),
    )
    assert cmd[0] == str(editor)
    assert cmd[1] == str(project)
    # One consolidated -URLabNet= flag. The three separate flags this used to
    # assert were deleted from the plugin; nothing parses them, so
    # every farm instance booted at index -1 on the default port. This test
    # pinned the dead spelling as correct, which is why the suite stayed green.
    net = next(a for a in cmd if a.startswith("-URLabNet="))
    keys = dict(kv.split("=", 1) for kv in net[len("-URLabNet="):].split(","))
    assert keys["index"] == "3"
    assert keys["portbase"] == "5559"
    assert keys["stride"] == "10"
    assert any(a.startswith("-abslog=") for a in cmd)
    assert "-RenderOffscreen" in cmd
    assert "-nullrhi" not in cmd


def test_build_launch_command_not_headless(tmp_path):
    cmd = launcher.build_launch_command(
        Path("ed"), Path("p.uproject"), 0,
        port_base=5559, port_stride=10, headless=False,
        log_path="x.log",
    )
    assert "-RenderOffscreen" not in cmd


def test_up_count_validation():
    with pytest.raises(ValueError):
        launcher.up(0)


def test_kill_pid_already_dead():
    # A dead PID is trivially "gone".
    assert launcher.kill_pid(4_000_000_000) is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group lifecycle")
def test_owned_process_group_cleanup_terminates_launcher_and_child(tmp_path):
    child_pid_path = tmp_path / "child.pid"
    log_path = tmp_path / "tree.log"
    program = (
        "import pathlib, subprocess, sys; "
        "child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "child.wait()"
    )
    process = launcher.spawn_detached(
        [sys.executable, "-c", program, str(child_pid_path)], str(log_path)
    )
    child_pid = 0
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not child_pid_path.is_file():
            time.sleep(0.01)
        assert child_pid_path.is_file()
        child_pid = int(child_pid_path.read_text())
        assert os.getpgid(process.pid) == process.pid
        assert os.getpgid(child_pid) == process.pid

        assert launcher.kill_owned_process_group(
            process, process.pid, timeout_s=2.0
        )
        assert process.poll() is not None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and launcher.pid_alive(child_pid):
            time.sleep(0.01)
        assert not launcher.pid_alive(child_pid)
    finally:
        if child_pid and launcher.pid_alive(child_pid):
            os.kill(child_pid, signal.SIGKILL)
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5.0)


def test_build_launch_command_gives_each_instance_its_grpc_port_and_bind(tmp_path):
    nets = []
    for index in range(3):
        cmd = launcher.build_launch_command(
            Path("ed"), Path("p.uproject"), index,
            port_base=5559, port_stride=10, headless=True, log_path="x.log",
            grpc_base=50100, bind="10.0.0.2",
        )
        net = next(a for a in cmd if a.startswith("-URLabNet="))
        nets.append(dict(kv.split("=", 1) for kv in net[len("-URLabNet="):].split(",")))
    assert [n["grpc"] for n in nets] == ["50100", "50101", "50102"]
    assert {n["bind"] for n in nets} == {"10.0.0.2"}


def test_up_strips_inherited_instance_overrides(tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr(launcher, "find_editor", lambda explicit=None: Path("ed"))
    monkeypatch.setattr(launcher, "find_project", lambda explicit=None: Path("p.uproject"))
    monkeypatch.setattr(
        launcher, "_spawn_process",
        lambda cmd, log_path, env=None: spawned.append((cmd, env)) or SimpleNamespace(pid=7),
    )
    monkeypatch.setenv("URLAB_STATE_PORT", "7000")
    launched = launcher.up(2, log_dir=str(tmp_path), grpc_base=50200)
    assert [inst.grpc_port for inst in launched] == [50200, 50201]
    assert all("URLAB_STATE_PORT" not in env and "PATH" in env for _cmd, env in spawned)
