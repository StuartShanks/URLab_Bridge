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

"""Render-farm launcher: spawn / stop / list Unreal editor instances.

Each instance is a standalone editor process launched with
``-URLabNet=index=i,portbase=...,stride=...,grpc=...,bind=...`` so the UE side
derives distinct step / state / camera ports (``PortBase + i*PortStride +
{0,1,2}``), a distinct gRPC port (``grpc_base + i``) and a per-PID SHM session,
and writes its registry file for :class:`urlab_client.RenderPool` discovery.
This module owns process spawning and cross-platform termination.

Every instance shares one project directory: two editors can already do that
for pure rendering, because the render-only path writes no assets. An
asset-writing farm path would need per-instance ``Content/`` first.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Mapping, Optional

from urlab_client._wire import FLAG_URLABNET as FLAG_NET

from urlab_client.discovery import (
    DEFAULT_GRPC_PORT,
    DEFAULT_PORT_BASE,
    DEFAULT_PORT_STRIDE,
    RegistryEntry,
    default_registry_dir,
    discover,
    pid_alive,
)

logger = logging.getLogger(__name__)


@dataclass
class LaunchedInstance:
    """One spawned editor process and its assigned ports."""

    index: int
    pid: int
    step_port: int
    state_port: int
    cam_base_port: int
    log_path: str
    project_path: str
    grpc_port: int = 0


def default_log_dir() -> str:
    """Per-instance log directory, alongside the registry: ``URLAB_LOG_DIR`` if
    set, else the platform cache ``.../URLab/logs``."""
    override = os.environ.get("URLAB_LOG_DIR")
    if override:
        return override
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache"
        )
    return os.path.join(base, "URLab", "logs")


def _editor_binary_name() -> str:
    return "UnrealEditor.exe" if os.name == "nt" else "UnrealEditor"


def _engine_editor_from_root(root: str) -> Optional[Path]:
    platform_dir = "Win64" if os.name == "nt" else "Linux"
    candidate = (
        Path(root) / "Engine" / "Binaries" / platform_dir / _editor_binary_name()
    )
    return candidate if candidate.is_file() else None


def find_editor(explicit: Optional[str] = None) -> Path:
    """Resolve the UnrealEditor binary.

    Order: ``--editor`` path, then ``$UE_ROOT`` / ``$UNREAL_ENGINE`` engine
    roots, then a small set of platform default install locations. Raises
    :class:`FileNotFoundError` with actionable guidance if none is found.
    """
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        # Allow passing an engine root as --editor too.
        from_root = _engine_editor_from_root(explicit)
        if from_root is not None:
            return from_root
        raise FileNotFoundError(
            f"--editor {explicit!r} is not an UnrealEditor binary or engine root"
        )

    for env_var in ("UE_ROOT", "UNREAL_ENGINE"):
        root = os.environ.get(env_var)
        if root:
            found = _engine_editor_from_root(root)
            if found is not None:
                return found

    exe = _editor_binary_name()
    if os.name == "nt":
        defaults = [
            Path(r"C:\Program Files\Epic Games")
        ]
        for base in defaults:
            if base.is_dir():
                for child in sorted(base.glob("UE_*")):
                    found = _engine_editor_from_root(str(child))
                    if found is not None:
                        return found
    else:
        for base in (
            Path.home() / "UnrealEngine",
            Path("/opt/UnrealEngine"),
            Path("/usr/local/UnrealEngine"),
        ):
            found = _engine_editor_from_root(str(base))
            if found is not None:
                return found

    raise FileNotFoundError(
        f"could not locate {exe}. Pass --editor <path>, or set $UE_ROOT / "
        "$UNREAL_ENGINE to your engine root (the dir containing Engine/)."
    )


def find_project(explicit: Optional[str] = None) -> Path:
    """Resolve the ``.uproject`` to launch: ``--project`` if given, else the
    first ``.uproject`` found walking up from the current directory."""
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise FileNotFoundError(f"--project {explicit!r} does not exist")
    here = Path.cwd().resolve()
    for directory in (here, *here.parents):
        matches = sorted(directory.glob("*.uproject"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "no .uproject found walking up from the current directory; "
        "pass --project <path>"
    )


def _staged_binary_suffix() -> str:
    """The extension a cooked/staged Unreal launch script carries on this OS."""
    return ".exe" if os.name == "nt" else ".sh"


def _staged_platform_dir() -> str:
    return "Windows" if os.name == "nt" else "Linux"


def find_packaged_binary(
    explicit: Optional[str] = None, *, project: Optional[str] = None
) -> Path:
    """Resolve the **cooked packaged** server binary (D1's default target).

    Order: ``explicit`` path, then ``$URLAB_RENDER_SERVER`` / ``$URLAB_SERVER``,
    then the staged build beside the project
    (``<project dir>/Saved/StagedBuilds/<Linux|Windows>/<Name>.sh|.exe``).

    A packaged build is the default target precisely because it is the artefact
    that ships; the editor is a fallback for a box that has not cooked one, so
    the failure message names both routes rather than silently degrading to the
    editor (which renders differently -- see blocker 17).
    """
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise FileNotFoundError(
            f"packaged server {explicit!r} does not exist"
        )

    for env_var in ("URLAB_RENDER_SERVER", "URLAB_SERVER"):
        value = os.environ.get(env_var)
        if value:
            path = Path(value)
            if path.is_file():
                return path
            raise FileNotFoundError(
                f"${env_var}={value!r} is not a file"
            )

    project_path = find_project(project)
    staged = (
        project_path.parent / "Saved" / "StagedBuilds" / _staged_platform_dir()
    )
    suffix = _staged_binary_suffix()
    if staged.is_dir():
        preferred = staged / f"{project_path.stem}{suffix}"
        if preferred.is_file():
            return preferred
        for candidate in sorted(staged.glob(f"*{suffix}")):
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"no cooked packaged build found under {staged}. Pass "
        "binary=<path to the staged .sh/.exe>, set $URLAB_RENDER_SERVER, cook "
        "one, or launch the editor instead with target='editor'."
    )


def spawn_detached(
    cmd: List[str],
    log_path: str,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> subprocess.Popen:
    """Spawn a detached Unreal process with std streams discarded (UE logs to
    the ``-abslog`` file). Cross-platform detach: a new process group on
    Windows, a new session on POSIX, so terminating this launcher never signals
    the children.

    Shared by the farm (``up``) and by :class:`urlab_client.RenderServer` --
    one spawn implementation, so a detach/quoting fix lands for both.
    ``env`` (when given) *replaces* the child environment wholesale, matching
    ``subprocess.Popen``; both callers pass a merged environment built by
    :func:`urlab_client.render_server.instance_env`.
    """
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    creationflags = 0
    start_new_session = False
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    else:
        start_new_session = True
    return subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        close_fds=True,
        creationflags=creationflags,
        start_new_session=start_new_session,
        env=dict(env) if env is not None else None,
    )


# Historical private spelling, kept so nothing in-tree has to change at once.
_spawn_process = spawn_detached


def build_launch_command(
    editor: Path,
    project: Path,
    index: int,
    *,
    port_base: int,
    port_stride: int,
    headless: bool,
    log_path: str,
    grpc_base: int = DEFAULT_GRPC_PORT,
    bind: str = "127.0.0.1",
) -> List[str]:
    """Assemble the editor command line for one instance.

    The port layout rides the consolidated ``-URLabNet=`` flag. It used to be
    three separate flags, which the plugin has since deleted; nothing
    parsed them any more, so every instance booted at index -1 on the default
    port and the whole farm collided. The key names come from the generated wire
    vocabulary so a rename in the schema lands here too. The gRPC port is not
    part of the strided block, so each instance gets ``grpc_base + index``
    explicitly; without it every editor would bind the default port.
    """
    net = ",".join([
        f"index={index}",
        f"portbase={port_base}",
        f"stride={port_stride}",
        f"grpc={grpc_base + index}",
        f"bind={bind}",
    ])
    cmd: List[str] = [
        str(editor),
        str(project),
        f"-{FLAG_NET}={net}",
        f"-abslog={log_path}",
        # Unattended + no splash so a farm of editors starts without prompts.
        "-unattended",
        "-nosplash",
        "-stdout",
        "-fullstdoutlogoutput",
    ]
    if headless:
        # Real GPU still required for readback -- RenderOffscreen (NOT nullrhi).
        cmd.append("-RenderOffscreen")
    return cmd


def up(
    count: int,
    *,
    port_base: int = DEFAULT_PORT_BASE,
    port_stride: int = DEFAULT_PORT_STRIDE,
    project: Optional[str] = None,
    editor: Optional[str] = None,
    headless: bool = False,
    log_dir: Optional[str] = None,
    grpc_base: int = DEFAULT_GRPC_PORT,
    bind: str = "127.0.0.1",
) -> List[LaunchedInstance]:
    """Spawn ``count`` editor instances and return their assigned ports.

    The instances outlive this call by design (``down`` stops them). They bind
    ``bind`` (loopback by default; pass ``0.0.0.0`` to serve other hosts).

    Raises :class:`FileNotFoundError` (before spawning anything) if the editor
    or project cannot be resolved.
    """
    from urlab_client.render_server import instance_env

    if count < 1:
        raise ValueError(f"--count must be >= 1, got {count}")
    editor_path = find_editor(editor)
    project_path = find_project(project)
    logs_root = log_dir or default_log_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")

    launched: List[LaunchedInstance] = []
    for index in range(count):
        step = port_base + index * port_stride
        state = step + 1
        cam_base = step + 2
        log_path = os.path.join(logs_root, f"urlab_farm_i{index}_{stamp}.log")
        cmd = build_launch_command(
            editor_path,
            project_path,
            index,
            port_base=port_base,
            port_stride=port_stride,
            headless=headless,
            log_path=log_path,
            grpc_base=grpc_base,
            bind=bind,
        )
        proc = _spawn_process(cmd, log_path, env=instance_env(None))
        launched.append(
            LaunchedInstance(
                index=index,
                pid=proc.pid,
                step_port=step,
                state_port=state,
                cam_base_port=cam_base,
                log_path=log_path,
                project_path=str(project_path),
                grpc_port=grpc_base + index,
            )
        )
        logger.info(
            "launched instance %d pid=%d step=%d state=%d cam_base=%d grpc=%d log=%s",
            index, proc.pid, step, state, cam_base, grpc_base + index, log_path,
        )
    return launched


def kill_pid(pid: int, *, timeout_s: float = 5.0) -> bool:
    """Terminate a process tree cross-platform. Returns True if the process is
    gone afterward. Windows uses ``taskkill /T /F`` (tree + force); POSIX sends
    SIGTERM, waits, then SIGKILL."""
    if not pid_alive(pid):
        return True
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
        )
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if not pid_alive(pid):
                return True
            time.sleep(0.1)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return True
    # Final confirmation.
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.1)
    return not pid_alive(pid)


def owned_process_group_alive(
    process: subprocess.Popen, process_group: int
) -> bool:
    """Whether an exact private group returned by ``spawn_detached`` remains."""
    if os.name == "nt":
        return process.poll() is None
    if process_group <= 1 or process.pid != process_group:
        raise ValueError("owned process group must match its spawned leader PID")
    if process_group == os.getpgrp():
        raise ValueError("refusing to inspect the current process group")
    # poll() also reaps the direct child when the launcher shell exits, so a
    # dead leader does not keep the group looking alive as a zombie.
    process.poll()
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_owned_process_group(
    process: subprocess.Popen,
    process_group: int,
    *,
    timeout_s: float = 5.0,
    force: bool = False,
) -> bool:
    """Terminate one POSIX process group created by :func:`spawn_detached`.

    A staged ``.sh`` launcher can wait on a native child. Killing only the shell
    then reparents the still-running native server. This helper is deliberately
    narrower than :func:`kill_pid`: the caller must provide the exact ``Popen``
    returned by ``spawn_detached`` and its matching session-leader PID. It never
    accepts the caller's own process group.
    """
    if os.name == "nt":
        return kill_pid(process.pid, timeout_s=timeout_s)
    if not owned_process_group_alive(process, process_group):
        return True
    try:
        os.killpg(process_group, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        process.poll()
        return True
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not owned_process_group_alive(process, process_group):
            return True
        time.sleep(0.1)
    if force:
        return not owned_process_group_alive(process, process_group)
    try:
        os.killpg(process_group, signal.SIGKILL)
    except ProcessLookupError:
        process.poll()
        return True
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not owned_process_group_alive(process, process_group):
            return True
        time.sleep(0.1)
    return not owned_process_group_alive(process, process_group)


def down(registry_dir: Optional[str] = None) -> List[RegistryEntry]:
    """Terminate every instance in the registry and remove its file.

    Returns the list of instances that were acted on (including entries whose
    PID was already dead, whose stale file is cleaned up anyway)."""
    directory = registry_dir or default_registry_dir()
    instances = discover(directory, include_dead=True, include_stale=True)
    for inst in instances:
        if inst.pid > 0:
            killed = kill_pid(inst.pid)
            logger.info(
                "instance %s pid=%d terminated=%s",
                inst.instance_id or "?", inst.pid, killed,
            )
        if inst.registry_path and os.path.exists(inst.registry_path):
            try:
                os.remove(inst.registry_path)
            except OSError as exc:  # pragma: no cover - best-effort
                logger.warning("could not remove %s: %s", inst.registry_path, exc)
    return instances


def ps(registry_dir: Optional[str] = None) -> List[RegistryEntry]:
    """Return all registry entries (alive and dead) for display."""
    directory = registry_dir or default_registry_dir()
    return discover(directory, include_dead=True, include_stale=True)


__all__ = [
    "LaunchedInstance",
    "build_launch_command",
    "default_log_dir",
    "down",
    "find_editor",
    "find_packaged_binary",
    "find_project",
    "kill_pid",
    "kill_owned_process_group",
    "owned_process_group_alive",
    "ps",
    "spawn_detached",
    "up",
]
