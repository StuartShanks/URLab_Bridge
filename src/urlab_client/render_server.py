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

"""Start, wait for, and tear down render-server processes from Python.

Until now nothing in the bridge *started* a server: every quickstart handed you
a command line to paste into another terminal, and ``session join`` printed one
rather than running it. That is fine for an operator and useless for a script,
a test, or a drop-in renderer -- so this module makes the process a first-class
object with a lifetime (plan step 11, decision D11)::

    from urlab_client import RenderServer

    with RenderServer.launch() as srv:          # cooked binary, D1's default
        installed = srv.load_xml("scene.xml")

and, for :class:`~urlab_client.RenderPool`::

    with RenderServer.launch_pool(3) as farm:
        with farm.pool() as pool:
            pool.install_xml("scene.xml")

**The cooked packaged build is the default target** (D1). The editor is a
fallback for a box that has not cooked one; it renders *differently* (blocker
17: cooked textures have no mips), so which one you ran is worth knowing and is
recorded on :attr:`RenderServer.target`.

Process machinery -- detached spawn, cross-platform tree kill, log redirection,
binary resolution -- is **not** duplicated here: it lives in
:mod:`urlab_farm.launcher` and is imported lazily (the farm package imports
``urlab_client``, so a module-level import would be circular).

Readiness is a real wait, not a sleep: the RPC port is polled until it accepts a
connection while the child is checked for early death, and a timeout raises
:class:`RenderServerError` carrying the tail of the server's own log -- the
question you would otherwise have to go and answer by hand.
"""
from __future__ import annotations

import atexit
import inspect
import ipaddress
import logging
import os
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Mapping, Optional, Sequence, Tuple

from ._wire import (
    CAPABILITY_CLI_TOKENS,
    DELETED_FLAGS,
    WORKFLOW_VALUES,
    FLAG_TOKENS,
    FLAG_URLABCAPS,
    FLAG_URLABWORKFLOW,
    FLAG_URLABNET,
    FLAG_URLABSCENE,
)
from .connection import Connection
from .data_client import DataClient
from .errors import URLabTimeoutError
from .render_client import OwnerLease, RenderClient, RenderOwnerHandle

__all__ = [
    "RenderServer",
    "RenderServerPool",
    "RenderServerError",
    "DEFAULT_GRPC_PORT",
    "DEFAULT_RENDER_MAP",
    "free_port",
]

logger = logging.getLogger(__name__)

# The UE dm_env_rpc ListenPort a render server binds by default.
DEFAULT_GRPC_PORT = 50051

# The map that stands up the renderer. Overridable with $URLAB_MAP.
DEFAULT_RENDER_MAP = "/Game/FastPath/FastPathRender"

# Cold-booting Unreal (shader/PSO warm-up on a fresh box) is slow, so the wait
# is generous by default; it is a *deadline*, not an expected duration.
DEFAULT_READY_TIMEOUT_S = 180.0

# The capability this launcher's servers cannot do without, split by kind: `rpc`
# stands the bridge up (without it :50051 never binds), `camera_frames` builds and
# streams the cameras (without it render() comes back with no pixels) and
# `camera_rpc` authorises the camera ops against them. The last two were one
# `cameras` token until the split, which is why an instance could authorise ops
# against cameras it had never built.
CAP_RPC = CAPABILITY_CLI_TOKENS["rpc"]
DEFAULT_CAPS: Tuple[str, ...] = (
    CAP_RPC,
    CAPABILITY_CLI_TOKENS["camera_frames"],
    CAPABILITY_CLI_TOKENS["camera_rpc"],
    CAPABILITY_CLI_TOKENS["accept_model_load"],
)

# A render server holds no physics of its own, so every pose it draws arrives with
# a render request. That is the drive; "no model yet" is a lifecycle state, not a
# fourth one.
DEFAULT_WORKFLOW = "render"

_LOG_TAIL_LINES = 25


class RenderServerError(RuntimeError):
    """A managed render server failed to start, or died while we waited.

    Carries ``log_path`` and ``log_tail`` so the caller (or a test) can say what
    the server itself reported without opening a second terminal.
    """

    def __init__(
        self,
        message: str,
        *,
        log_path: Optional[str] = None,
        log_tail: str = "",
    ) -> None:
        super().__init__(message if not log_tail else f"{message}\n--- log tail ---\n{log_tail}")
        self.log_path = log_path
        self.log_tail = log_tail


def free_port(start: int = DEFAULT_GRPC_PORT, *, host: str = "127.0.0.1",
              attempts: int = 64) -> int:
    """First port at or above ``start`` that nothing is listening on.

    Inherently a hint, not a reservation: between the probe and the server's
    bind another process could take it. :meth:`RenderServer.launch` therefore
    never trusts the port alone: the server refuses to share it (no
    ``SO_REUSEPORT``), exits on a bind failure, and readiness only succeeds
    once the server answering the port reports the instance id this launch
    gave it.
    """
    for offset in range(max(1, attempts)):
        port = start + offset
        if not _port_open(host, port, timeout_s=0.15):
            return port
    raise RenderServerError(
        f"no free TCP port in [{start}, {start + attempts}) on {host}"
    )


def _free_port_avoiding(start: int, host: str, taken: set, attempts: int = 64) -> int:
    """:func:`free_port`, also skipping ports already promised to servers this
    process is starting but which have not bound yet."""
    for offset in range(max(1, attempts)):
        port = start + offset
        if port in taken:
            continue
        if not _port_open(host, port, timeout_s=0.15):
            return port
    raise RenderServerError(
        f"no free TCP port in [{start}, {start + attempts}) on {host}"
    )


def _port_open(host: str, port: int, *, timeout_s: float = 0.25) -> bool:
    """True if something accepts a TCP connection on ``host:port`` right now."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _log_tail(path: Optional[str], lines: int = _LOG_TAIL_LINES) -> str:
    """Last ``lines`` of the server's log, best-effort (a missing/locked log is
    not itself an error worth raising over an error)."""
    if not path:
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return "".join(handle.readlines()[-lines:]).rstrip()
    except OSError:
        return ""


_INSTANCE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Environment variables the plugin reads as per-instance network overrides. A
# value inherited from the caller's shell would count as an explicit override
# and survive the port derivation, so every server we launch would bind the same
# port. The launcher passes the network shape on the command line instead, and
# strips these from the inherited environment (an explicit ``env=`` entry still
# wins).
_INSTANCE_ENV_VARS = frozenset({
    "URLAB_INSTANCE_ID",
    "URLAB_INSTANCE_INDEX",
    "URLAB_PORT_BASE",
    "URLAB_PORT_STRIDE",
    "URLAB_STEP_PORT",
    "URLAB_STATE_PORT",
    "URLAB_CAM_BASE_PORT",
    "URLAB_BIND_ADDRESS",
    "URLAB_RENDER_BUS_PORT",
    "URLAB_BROADCAST_ON_RENDER_BUS",
})


def instance_env(env: Optional[Mapping[str, str]]) -> dict:
    """The environment for a launched server: ours minus per-instance network
    overrides, with ``env`` merged on top. Replacing the whole environment
    instead would drop HOME/PATH/DISPLAY/XDG_RUNTIME_DIR and Unreal fails to
    boot or to write its registry entry."""
    merged = {k: v for k, v in os.environ.items() if k not in _INSTANCE_ENV_VARS}
    if env:
        merged.update({str(k): str(v) for k, v in env.items()})
    return merged


def _check_bind(bind: str) -> str:
    """Validate a ``bind=`` address: an IP literal the sockets can bind."""
    try:
        ipaddress.ip_address(bind)
    except ValueError:
        raise ValueError(f"bind={bind!r} must be an IPv4/IPv6 address literal") from None
    return bind


def _bind_for_host(host: str) -> str:
    """The interface to bind so that ``host`` (the address we dial) reaches it."""
    if host == "localhost":
        return "127.0.0.1"
    try:
        ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(
            f"host={host!r} is not an IP literal; pass bind= with the interface "
            "address the server should listen on"
        ) from None
    return host


def _check_flag_tokens(flag: str, tokens: Sequence[str]) -> None:
    """Reject a token the plugin's generated vocabulary does not declare.

    The farm launcher spent a release emitting three flags the plugin had
    deleted (blocker 2) because nothing checked. Checking against ``_wire`` is
    cheap and turns that class of bug into a ``ValueError`` at the call site.
    A leading ``-`` negates a capability, as the plugin's parser allows.
    """
    allowed = set(FLAG_TOKENS.get(flag, ()))
    unknown = [t for t in tokens if t.removeprefix("-") not in allowed]
    if unknown:
        raise ValueError(
            f"-{flag}: unknown token(s) {unknown}; the wire schema declares "
            f"{sorted(allowed)}"
        )


# Flags the plugin still recognises only to refuse the launch. Passing one would
# boot a process that serves nothing, so they are rejected like deleted flags.
_REFUSED_FLAGS = frozenset({"URLabDrive", "URLabSourceFind"})
_REJECTED_FLAGS_LOWER = {name.lower(): name for name in DELETED_FLAGS | _REFUSED_FLAGS}


def _check_extra_args(extra_args: Sequence[str]) -> None:
    """Refuse a command-line flag the plugin no longer parses.

    A deleted flag parses as nothing, so it produces a server that silently
    never serves -- exactly the failure this whole step exists to remove.
    Unreal matches flag names case-insensitively, and so does this check.
    """
    for arg in extra_args:
        name = arg.lstrip("-").split("=", 1)[0]
        canonical = _REJECTED_FLAGS_LOWER.get(name.lower())
        if canonical is not None:
            raise ValueError(
                f"{arg!r} uses -{canonical}, which the plugin deleted or refuses: the "
                "server would boot without serving. Use "
                f"-{FLAG_URLABWORKFLOW} / -{FLAG_URLABCAPS} / -{FLAG_URLABNET}."
            )
        if name.lower() == FLAG_URLABNET.lower():
            raise ValueError(
                f"{arg!r}: -{FLAG_URLABNET} is owned by the launcher (ports, bind, "
                "instance id); use the launch() parameters instead"
            )


def build_server_command(
    binary: str,
    *,
    target: str = "packaged",
    project: Optional[str] = None,
    map_name: str = DEFAULT_RENDER_MAP,
    step_port: int = 5559,
    grpc_port: int = DEFAULT_GRPC_PORT,
    index: int = 0,
    workflow: str = DEFAULT_WORKFLOW,
    caps: Sequence[str] = DEFAULT_CAPS,
    headless: bool = True,
    cam_max_height: Optional[int] = None,
    log_path: str = "",
    extra_args: Sequence[str] = (),
    bind: str = "127.0.0.1",
    instance_id: str = "",
    parent_pid: Optional[int] = None,
) -> List[str]:
    """Assemble one render-server command line.

    Every flag name comes from the generated wire vocabulary (``_wire``) rather
    than a literal, and both the workflow value and the capability tokens are
    checked against it before we spawn -- a typo becomes a ``ValueError`` here
    instead of a server that boots, binds nothing, and times out later.

    ``target="editor"`` prepends the ``.uproject`` and appends ``-game``. That
    is the editor's standalone-game route, kept as a documented fallback rather
    than the default.

    ``instance_id`` is reported back in the connect metadata, which is how
    readiness proves the port is answered by this process. ``parent_pid`` makes
    the server exit when that process dies, so a killed client cannot orphan it.
    """
    if workflow not in WORKFLOW_VALUES:
        raise ValueError(
            f"workflow={workflow!r} is not a wire workflow value; expected one of "
            f"{list(WORKFLOW_VALUES)}"
        )
    caps = tuple(caps)
    _check_flag_tokens(FLAG_URLABCAPS, caps)
    _check_extra_args(extra_args)
    if CAP_RPC not in caps:
        raise ValueError(
            f"-{FLAG_URLABCAPS} must include {CAP_RPC!r}: without it no bridge is "
            "stood up and the RPC port never binds"
        )

    cmd: List[str] = [str(binary)]
    if target == "editor":
        if not project:
            raise ValueError("target='editor' needs a .uproject path")
        cmd.append(str(project))
    cmd.append(str(map_name))
    if target == "editor":
        cmd.append("-game")

    net_keys = []
    if instance_id:
        if not _INSTANCE_ID.fullmatch(instance_id):
            raise ValueError(
                f"instance_id={instance_id!r} must be 1-64 characters of [A-Za-z0-9_-]"
            )
        net_keys.append(f"id={instance_id}")
    net_keys += [f"index={int(index)}", f"step={int(step_port)}",
                 f"grpc={int(grpc_port)}", f"bind={_check_bind(bind)}"]
    if parent_pid is not None:
        net_keys.append(f"parent={int(parent_pid)}")
    net = ",".join(net_keys)
    cmd += [
        f"-{FLAG_URLABWORKFLOW}={workflow}",
        f"-{FLAG_URLABCAPS}={','.join(caps)}",
        f"-{FLAG_URLABNET}={net}",
    ]
    if cam_max_height is not None:
        cmd.append(f"-{FLAG_URLABSCENE}=cammax={int(cam_max_height)}")
    if log_path:
        cmd.append(f"-abslog={log_path}")
    cmd += ["-nosplash", "-unattended", "-stdout", "-fullstdoutlogoutput"]
    if headless:
        # A real GPU is still required for readback: RenderOffscreen, not nullrhi.
        cmd.append("-RenderOffscreen")
    cmd += list(extra_args)
    return cmd


# eq=False: identity semantics matter -- two servers with equal fields are
# still two processes, and the orphan registry removes by identity.
@dataclass(eq=False)
class RenderServer:
    """One render-server process this client owns (or has attached to).

    Construct with :meth:`launch` (spawns and waits) or :meth:`attach` (an
    already-running server, never terminated by us). The connected
    :class:`~urlab_client.RenderClient` is :attr:`client`; the handful of client
    owner attachment and source installation are explicit typed operations, so
    the context-manager form reads as one object::

        with RenderServer.launch() as srv:
            srv.load_xml("scene.xml")
            installed = srv.load_xml("scene.xml")
    """

    host: str = "127.0.0.1"
    step_port: int = 5559
    grpc_port: int = DEFAULT_GRPC_PORT
    command: str = "grpc"
    data: str = "network"
    pid: int = 0
    target: str = "packaged"
    argv: Tuple[str, ...] = ()
    log_path: Optional[str] = None
    owns_process: bool = True
    process_group: int = 0
    instance_id: str = ""
    _process: Optional[object] = field(default=None, repr=False)
    _connection: Optional[Connection] = field(default=None, repr=False)
    _client: Optional[RenderClient] = field(default=None, repr=False)
    _owner: Optional[RenderOwnerHandle] = field(default=None, repr=False)
    _lease: Optional[OwnerLease] = field(default=None, repr=False)
    _scene_revision: str = field(default="", repr=False)
    _closed: bool = field(default=False, repr=False)

    # -- construction ------------------------------------------------------
    @classmethod
    def launch(
        cls,
        *,
        target: str = "packaged",
        binary: Optional[str] = None,
        project: Optional[str] = None,
        editor: Optional[str] = None,
        map_name: Optional[str] = None,
        host: str = "127.0.0.1",
        step_port: Optional[int] = None,
        grpc_port: Optional[int] = None,
        index: int = 0,
        auto_port: bool = True,
        workflow: str = DEFAULT_WORKFLOW,
        caps: Sequence[str] = DEFAULT_CAPS,
        headless: bool = True,
        cam_max_height: Optional[int] = None,
        extra_args: Sequence[str] = (),
        env: Optional[Mapping[str, str]] = None,
        log_path: Optional[str] = None,
        log_dir: Optional[str] = None,
        timeout_s: float = DEFAULT_READY_TIMEOUT_S,
        wait: bool = True,
        recv_timeout_ms: int = 10_000,
        model: Optional[str] = None,
        command: str = "grpc",
        data: str = "network",
        bind: Optional[str] = None,
        exit_with_parent: bool = True,
        _connect_session: bool = True,
    ) -> "RenderServer":
        """Spawn a render server and return it once it answers.

        ``target`` is ``"packaged"`` (default, D1) or ``"editor"``. The binary
        is resolved by :func:`urlab_farm.launcher.find_packaged_binary` /
        ``find_editor``; ``$URLAB_RENDER_SERVER``, ``$URLAB_UPROJECT`` and
        ``$URLAB_MAP`` are honoured so a machine can be configured once.

        ``model`` (a path) is loaded through the client *after* the server is
        ready. There is no boot model flag any more: every workflow gets its scene
        over the wire, so the same call works for xml / mjb / mjz and reports a
        bad model as a load error rather than a silent boot failure.

        ``bind`` is the interface the server listens on; it defaults to ``host``
        (loopback unless you say otherwise). Pass ``bind="0.0.0.0"`` to serve
        other machines: the server has no authentication. ``env`` is merged over
        this process's environment. With ``exit_with_parent`` (default) the
        server exits when this Python process dies, however it dies.

        Raises :class:`RenderServerError` if the process dies or never answers
        within ``timeout_s``; the message carries the tail of its log.
        """
        launcher = _launcher()  # lazy: urlab_farm imports urlab_client
        server = cls._spawn(
            launcher, target=target, binary=binary, project=project,
            editor=editor, map_name=map_name, host=host, step_port=step_port,
            grpc_port=grpc_port, index=index, auto_port=auto_port,
            workflow=workflow, caps=caps, headless=headless,
            cam_max_height=cam_max_height, extra_args=extra_args, env=env,
            log_path=log_path, log_dir=log_dir, command=command, data=data,
            bind=bind, exit_with_parent=exit_with_parent,
        )
        try:
            if wait:
                server.wait_ready(timeout_s=timeout_s)
                if _connect_session:
                    server.connect(recv_timeout_ms=recv_timeout_ms)
                    server.attach_owner()
                if model:
                    if not _connect_session:
                        raise ValueError("model loading requires a connected single server")
                    server.load_any(model)
        except BaseException:
            # A half-started server is an orphan the caller never asked for.
            server.close()
            raise
        return server

    @classmethod
    def _spawn(
        cls,
        launcher,
        *,
        target: str,
        binary: Optional[str],
        project: Optional[str],
        editor: Optional[str],
        map_name: Optional[str],
        host: str,
        step_port: Optional[int],
        grpc_port: Optional[int],
        index: int,
        auto_port: bool,
        workflow: str,
        caps: Sequence[str],
        headless: bool,
        cam_max_height: Optional[int],
        extra_args: Sequence[str],
        env: Optional[Mapping[str, str]],
        log_path: Optional[str],
        log_dir: Optional[str],
        command: str,
        data: str,
        bind: Optional[str],
        exit_with_parent: bool,
        avoid_ports: Sequence[int] = (),
    ) -> "RenderServer":
        """Start one server process and register it; does not wait."""
        if target == "packaged":
            exe = str(launcher.find_packaged_binary(binary, project=project))
            project_path: Optional[str] = None
        elif target == "editor":
            exe = str(launcher.find_editor(editor or binary))
            project_path = str(launcher.find_project(
                project or os.environ.get("URLAB_UPROJECT")
            ))
        else:
            raise ValueError(
                f"target={target!r}: expected 'packaged' (default) or 'editor'"
            )

        if command not in {"zmq", "grpc"}:
            raise ValueError("command must be 'zmq' or 'grpc'")
        if data not in {"network", "auto", "shm"}:
            raise ValueError("data must be 'network', 'auto', or 'shm'")
        if command == "grpc" and data == "shm":
            raise ValueError("grpc command transport cannot negotiate required SHM data")
        want_step = int(step_port if step_port is not None else 5559 + index * 10)
        want_grpc = int(grpc_port if grpc_port is not None else DEFAULT_GRPC_PORT + index)
        bind_address = _check_bind(bind) if bind is not None else _bind_for_host(host)
        if auto_port:
            taken = set(int(port) for port in avoid_ports)
            want_step = _free_port_avoiding(want_step, host, taken)
            taken.add(want_step)
            want_grpc = _free_port_avoiding(want_grpc, host, taken)
        elif _port_open(host, want_step) or _port_open(host, want_grpc):
            raise RenderServerError(
                f"one of {host}:{want_step}/{want_grpc} is already in use; pass other ports or "
                "auto_port=True"
            )

        instance_id = f"urlab-render-{uuid.uuid4().hex[:16]}"
        path = log_path or os.path.join(
            log_dir or launcher.default_log_dir(),
            f"urlab_render_{want_step}_{want_grpc}_{time.strftime('%Y%m%d_%H%M%S')}.log",
        )
        cmd = build_server_command(
            exe,
            target=target,
            project=project_path,
            map_name=map_name or os.environ.get("URLAB_MAP") or DEFAULT_RENDER_MAP,
            step_port=want_step, grpc_port=want_grpc,
            index=index,
            workflow=workflow,
            caps=caps,
            headless=headless,
            cam_max_height=cam_max_height,
            log_path=path,
            extra_args=extra_args,
            bind=bind_address,
            instance_id=instance_id,
            parent_pid=os.getpid() if exit_with_parent else None,
        )
        proc = launcher.spawn_detached(cmd, path, env=instance_env(env))
        server = cls(
            host=host, step_port=want_step, grpc_port=want_grpc,
            command=command, data=data, pid=proc.pid, target=target,
            argv=tuple(cmd), log_path=path, owns_process=True,
            process_group=proc.pid if os.name != "nt" else 0,
            instance_id=instance_id,
            _process=proc,
        )
        _register(server)
        logger.info("render server pid=%d %s:%d id=%s log=%s",
                    proc.pid, host, server.command_port, instance_id, path)
        return server

    @classmethod
    def attach(
        cls,
        endpoint: str = "grpc://127.0.0.1:50051",
        *,
        data: str = "auto",
        recv_timeout_ms: int = 10_000,
    ) -> "RenderServer":
        """Wrap a server at an exact ``tcp://`` or ``grpc://`` endpoint.

        ``owns_process`` is False, so :meth:`close` disconnects but never kills
        a process this session did not start.
        """
        from .connection_endpoint import CommandEndpoint
        parsed = CommandEndpoint.parse(endpoint)
        command = "zmq" if parsed.scheme == "tcp" else "grpc"
        if command == "grpc" and data == "shm":
            raise ValueError("grpc command transport cannot negotiate required SHM data")
        server = cls(
            host=parsed.host, step_port=parsed.port if command == "zmq" else 0,
            grpc_port=parsed.port if command == "grpc" else 0,
            command=command, data=data, pid=0, target="attached", owns_process=False,
        )
        server.connect(recv_timeout_ms=recv_timeout_ms)
        return server

    @classmethod
    def launch_pool(
        cls,
        count: int,
        *,
        step_port: Optional[int] = None,
        grpc_port: Optional[int] = None,
        index: int = 0,
        **kwargs,
    ) -> "RenderServerPool":
        """Launch ``count`` servers on consecutive ports and return them as a
        :class:`RenderServerPool`, whose ``endpoints`` feed
        :class:`~urlab_client.RenderPool` directly.

        Every process is started before any is waited on, and the readiness
        waits run concurrently, so a pool cold-boots in about the time of one
        server. If any server fails to start, or the optional ``model`` fails
        to install, every server is terminated before the error propagates.
        """
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        launch_params = inspect.signature(cls.launch).parameters
        unknown = sorted(set(kwargs) - set(launch_params))
        if unknown:
            raise TypeError(f"launch_pool() got unexpected keyword argument(s) {unknown}")
        if "_connect_session" in kwargs:
            raise TypeError("launch_pool() always leaves sessions to the pool")
        model = kwargs.pop("model", None)
        wait = kwargs.pop("wait", True)
        timeout_s = kwargs.pop("timeout_s", DEFAULT_READY_TIMEOUT_S)
        recv_timeout_ms = kwargs.pop("recv_timeout_ms", 10_000)
        if kwargs.get("log_path"):
            raise ValueError("launch_pool() needs one log per server; pass log_dir instead")
        spawn_kwargs = {
            name: param.default for name, param in launch_params.items() if name in _SPAWN_KEYS
        }
        spawn_kwargs.update(kwargs)
        base_step = int(step_port if step_port is not None else 5559)
        base_grpc = int(grpc_port if grpc_port is not None else DEFAULT_GRPC_PORT)
        launcher = _launcher()
        servers: List[RenderServer] = []
        try:
            promised: List[int] = []
            for offset in range(count):
                spawn_kwargs.update(
                    step_port=base_step + offset * 10, grpc_port=base_grpc + offset,
                    index=index + offset,
                )
                server = cls._spawn(launcher, avoid_ports=tuple(promised), **spawn_kwargs)
                servers.append(server)
                promised += [server.step_port, server.grpc_port]
            if wait:
                _wait_all_ready(servers, timeout_s)
            farm = RenderServerPool(servers, recv_timeout_ms=recv_timeout_ms)
            if model:
                _install_model_on_pool(farm, model)
        except BaseException:
            for started in servers:
                started.close()
            raise
        return farm

    # -- readiness ---------------------------------------------------------
    def wait_ready(
        self,
        *,
        timeout_s: float = DEFAULT_READY_TIMEOUT_S,
        poll_interval_s: float = 0.25,
    ) -> "RenderServer":
        """Block until this server answers on its RPC port.

        Two things are watched, because they fail differently: the child process
        (a crash-on-boot must not be waited out for three minutes; the server
        exits on a refused launch or a failed bind) and the port. An open port
        alone does not prove anything about *which* process holds it, so for a
        server we launched readiness also requires the connect metadata to carry
        the instance id we gave it; any other answer is an error, not a wait.
        The registry entry is *not* the gate: it is written on a heartbeat and
        cannot confirm the endpoint we are about to dial.
        """
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            if _port_open(self.host, self.command_port) and self._answers_as_us():
                return self
            if self.owns_process and self.pid and not self.is_alive():
                raise RenderServerError(
                    f"render server (pid {self.pid}) exited before "
                    f"{self.endpoint} accepted a connection",
                    log_path=self.log_path, log_tail=_log_tail(self.log_path),
                )
            if time.monotonic() >= deadline:
                raise RenderServerError(
                    f"render server did not answer on {self.endpoint} "
                    f"within {timeout_s:.0f}s (pid {self.pid or '?'}). A cold "
                    "Unreal boot compiles shaders; raise timeout_s if the log "
                    "shows progress.",
                    log_path=self.log_path, log_tail=_log_tail(self.log_path),
                )
            time.sleep(poll_interval_s)

    def _answers_as_us(self) -> bool:
        """Whether the server on our port completes a connect as our instance.

        False while it is not yet answering connects (still booting). Raises
        when a *different* instance answers: the port belongs to another
        process, and waiting longer would only hand the caller that process.
        """
        if not self.instance_id:
            return True
        try:
            connection = Connection(self.endpoint, data="network", timeout_ms=2_000)
            try:
                connection.connect()
                metadata = connection.metadata
            finally:
                connection.close()
        except Exception as exc:
            logger.debug("readiness connect to %s not answered yet: %s", self.endpoint, exc)
            return False
        self._check_identity(metadata)
        return True

    def _check_identity(self, metadata) -> None:
        reported = str(getattr(metadata, "instance_id", "") or "")
        if self.instance_id and reported != self.instance_id:
            raise RenderServerError(
                f"{self.endpoint} is served by instance {reported!r}, not the "
                f"{self.instance_id!r} this launch started (pid {self.pid or '?'}); "
                "another process holds the port",
                log_path=self.log_path, log_tail=_log_tail(self.log_path),
            )

    def is_alive(self) -> bool:
        """True if the spawned process is still running (always True for an
        attached server, whose pid we do not know)."""
        if not self.owns_process or not self.pid:
            return True
        # A short-lived shell launcher can remain as a zombie until reaped;
        # kill(pid, 0) then reports it as live after its UE child has crashed.
        if self._process is not None:
            poll = getattr(self._process, "poll", None)
            if callable(poll):
                return poll() is None
        from .discovery import pid_alive

        return pid_alive(self.pid)

    # -- client ------------------------------------------------------------
    def connect(self, *, recv_timeout_ms: int = 10_000) -> RenderClient:
        """Connect (once) and return the :class:`RenderClient` for this server.

        Refuses after :meth:`close`: silently reconnecting to a process we have
        just terminated would turn a use-after-close into a mystery timeout.
        """
        if self._closed:
            raise RenderServerError(
                f"render server {self.endpoint} is closed; launch another one"
            )
        if self._client is None:
            deadline = time.monotonic() + recv_timeout_ms / 1000.0
            while True:
                connection = Connection(
                    self.endpoint, data=self.data,
                    timeout_ms=recv_timeout_ms,
                )
                connection.connect()
                try:
                    self._check_identity(connection.metadata)
                except BaseException:
                    connection.close()
                    raise
                if "render" in connection.metadata.services:
                    self._connection = connection
                    self._client = RenderClient(
                        connection, DataClient(connection, verify_shm_digest=False)
                    )
                    break
                connection.close()
                if time.monotonic() >= deadline:
                    raise RenderServerError(
                        f"{self.endpoint} became reachable but did not advertise render"
                    )
                time.sleep(0.05)
        return self._client

    def attach_owner(self, ttl_s: float = 30.0, *, wait_timeout_s: float = 30.0) -> RenderOwnerHandle:
        """Attach the render owner once and keep its lease renewed until close."""
        if self._owner is not None:
            return self._owner
        try:
            self._owner = self.client.claim_owner(ttl_s, wait_timeout_s=wait_timeout_s)
        except URLabTimeoutError as exc:
            raise RenderServerError(f"render owner attach did not complete: {exc}") from exc
        self._lease = OwnerLease(self.client, self._owner, ttl_s)
        return self._owner

    @property
    def scene_revision(self) -> str:
        """Revision of the scene this server's owner installed, or ``""``."""
        return self._scene_revision

    @property
    def client(self) -> RenderClient:
        """The connected render client (connecting on first access)."""
        return self.connect()

    @property
    def endpoint(self) -> str:
        """Exact selected command URI consumed by ``Connection`` and ``RenderPool``."""
        scheme = "tcp" if self.command == "zmq" else "grpc"
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{scheme}://{host}:{self.command_port}"

    @property
    def command_port(self) -> int:
        return self.step_port if self.command == "zmq" else self.grpc_port

    def _install(self, method: str, value, **kwargs) -> Mapping[str, object]:
        owner = self.attach_owner()
        result = getattr(self.client, method)(owner, self._scene_revision, value, **kwargs)
        self._scene_revision = str(result["scene_revision"])
        return result

    def load_xml(self, xml, **kwargs) -> Mapping[str, object]:
        from ._model_upload import flatten_model
        text, paths = flatten_model(xml, asset_root=kwargs.pop("asset_root", None))
        assets = kwargs.pop("assets", None)
        if assets is None:
            assets = {name: _read_bytes(path) for name, path in paths.items()}
        return self._install("install_xml", text, assets=assets, **kwargs)

    def load_mjb(self, mjb, **kwargs) -> Mapping[str, object]:
        value = _read_bytes(mjb) if isinstance(mjb, (str, os.PathLike)) else bytes(mjb)
        return self._install("install_mjb", value, **kwargs)

    def load_mjz(self, mjz, **kwargs) -> Mapping[str, object]:
        value = _read_bytes(mjz) if isinstance(mjz, (str, os.PathLike)) else bytes(mjz)
        return self._install("install_mjz", value, **kwargs)

    def load_any(self, path: str, **kwargs) -> None:
        """Load a model file, picking the route from its extension.

        The XML route is preferred wherever it applies because the server
        compiles MJCF with its **own** libmujoco, which is what makes it immune
        to the MJB version skew described in :mod:`urlab_client.model_transfer`.
        """
        suffix = os.path.splitext(str(path))[1].lower()
        if suffix == ".mjb":
            self.load_mjb(path, **kwargs)
        elif suffix == ".mjz":
            self.load_mjz(path, **kwargs)
        else:
            self.load_xml(path, **kwargs)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        """Disconnect and, if we spawned it, terminate the process tree.

        Idempotent, and safe to call from ``atexit``: leaving an Unreal process
        behind is the one failure mode a spawning API must not have.
        """
        if self._closed:
            return
        self._closed = True
        _unregister(self)
        try:
            lease, self._lease = self._lease, None
            if lease is not None:
                lease.stop()
            client, self._client = self._client, None
            if client is not None and self._owner is not None:
                try:
                    client.wait(client.release_owner(self._owner), wait_timeout_s=5.0)
                except (OSError, RuntimeError) as exc:
                    logger.debug("render owner release failed: %s", exc)
            self._owner = None
            connection, self._connection = self._connection, None
            if connection is not None:
                connection.close()
        finally:
            self._terminate_process()

    def _terminate_process(self) -> None:
        if self.owns_process and self.pid:
            launcher = _launcher()
            if os.name != "nt" and self.process_group and self._process is not None:
                gone = launcher.kill_owned_process_group(
                    self._process, self.process_group
                )
            else:
                gone = launcher.kill_pid(self.pid)
            self._process = None
            logger.info("render server pid=%d terminated=%s", self.pid, gone)

    def __enter__(self) -> "RenderServer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class RenderServerPool:
    """``count`` managed servers, ready to hand to :class:`RenderPool`.

    ``endpoints`` is the list :meth:`RenderPool.from_endpoints` takes;
    :meth:`pool` builds (and caches) the pool itself so the common case is one
    ``with`` block.
    """

    def __init__(self, servers: Sequence[RenderServer], *, recv_timeout_ms: int = 10_000) -> None:
        self._servers: List[RenderServer] = list(servers)
        self._recv_timeout_ms = recv_timeout_ms
        self._pool = None

    @property
    def servers(self) -> List[RenderServer]:
        return list(self._servers)

    @property
    def endpoints(self) -> List[str]:
        """Exact command URIs in launch order."""
        return [s.endpoint for s in self._servers]

    @property
    def clients(self) -> List[RenderClient]:
        if self._pool is None:
            raise RenderServerError("pool sessions are owned by RenderPool; call pool()")
        return [state.client for state in self._pool._states]

    def __len__(self) -> int:
        return len(self._servers)

    def __iter__(self):
        return iter(self._servers)

    def __getitem__(self, i: int) -> RenderServer:
        return self._servers[i]

    def pool(self, **kwargs):
        """A :class:`~urlab_client.RenderPool` over these servers (cached).

        Imported lazily so this module stays importable without the pool's
        dependencies, and so ``urlab_client`` has no import-order requirement.
        """
        if self._pool is None:
            from .pool import RenderPool

            kwargs.setdefault("data", self._servers[0].data)
            kwargs.setdefault("recv_timeout_ms", self._recv_timeout_ms)
            if any(server.data != self._servers[0].data for server in self._servers):
                raise RenderServerError("all managed pool servers must use one data policy")
            self._pool = RenderPool(self.endpoints, **kwargs)
            self._pool.connect()
            self._pool.attach_owners()
        return self._pool

    def close(self) -> None:
        """Close the pool (if built) and terminate every server."""
        if self._pool is not None:
            pool, self._pool = self._pool, None
            pool.close()
        for server in self._servers:
            server.close()

    def __enter__(self) -> "RenderServerPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _read_bytes(path) -> bytes:
    with open(os.fspath(path), "rb") as handle:
        return handle.read()


def _install_model_on_pool(farm: "RenderServerPool", model) -> None:
    """Broadcast one model file to every server of ``farm``, by extension.

    The file is read before any session is opened, so a bad path fails without
    touching the servers.
    """
    suffix = os.path.splitext(str(model))[1].lower()
    if suffix in (".mjb", ".mjz"):
        data = _read_bytes(model)
        pool = farm.pool()
        (pool.install_mjb if suffix == ".mjb" else pool.install_mjz)(data)
        return
    from ._model_upload import flatten_model
    text, paths = flatten_model(model)
    assets = {name: _read_bytes(path) for name, path in paths.items()}
    farm.pool().install_xml(text, assets=assets)


def _wait_all_ready(servers: Sequence[RenderServer], timeout_s: float) -> None:
    """Wait for every server concurrently; raise the first failure after all
    waits have finished, so no wait thread outlives the call."""
    errors: List[BaseException] = []
    lock = threading.Lock()

    def wait_one(server: RenderServer) -> None:
        try:
            server.wait_ready(timeout_s=timeout_s)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=wait_one, args=(server,), daemon=True,
                         name=f"RenderServerReady-{server.command_port}")
        for server in servers
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


_SPAWN_KEYS = frozenset(inspect.signature(RenderServer._spawn).parameters) - {
    "launcher", "avoid_ports",
}


# -- orphan protection ------------------------------------------------------
# A script that forgets its `with` block (or dies on an exception) must still
# not leave an Unreal process holding a GPU. Servers we spawned are tracked and
# terminated at interpreter exit; close() removes them from the set.
_LIVE: "List[RenderServer]" = []


def _register(server: RenderServer) -> None:
    _LIVE.append(server)


def _unregister(server: RenderServer) -> None:
    try:
        _LIVE.remove(server)
    except ValueError:
        pass


@atexit.register
def _terminate_all() -> None:  # pragma: no cover - exercised by close() tests
    for server in list(_LIVE):
        server.close()


def _launcher():
    """The farm launcher module, imported on use.

    ``urlab_farm.launcher`` imports ``urlab_client.pool``; importing it at
    module scope here would make ``import urlab_client`` circular. Keeping the
    import lazy is what lets the two packages share one spawn/terminate
    implementation instead of growing a second copy.
    """
    from urlab_farm import launcher

    return launcher
