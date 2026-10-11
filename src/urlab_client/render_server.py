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
import logging
import os
import socket
import time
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
from .connection import Connection, PendingResult
from .data_client import DataClient
from .render_client import RenderClient, RenderOwnerHandle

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
    bind another process could take it. That race is why :meth:`RenderServer.launch`
    surfaces a bind failure as an early-exit :class:`RenderServerError` (with the
    log tail saying "address in use") instead of hanging on the readiness wait.
    """
    for offset in range(max(1, attempts)):
        port = start + offset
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


def _check_flag_tokens(flag: str, tokens: Sequence[str]) -> None:
    """Reject a token the plugin's generated vocabulary does not declare.

    The farm launcher spent a release emitting three flags the plugin had
    deleted (blocker 2) because nothing checked. Checking against ``_wire`` is
    cheap and turns that class of bug into a ``ValueError`` at the call site.
    """
    allowed = set(FLAG_TOKENS.get(flag, ()))
    unknown = [t for t in tokens if t not in allowed]
    if unknown:
        raise ValueError(
            f"-{flag}: unknown token(s) {unknown}; the wire schema declares "
            f"{sorted(allowed)}"
        )


def _check_extra_args(extra_args: Sequence[str]) -> None:
    """Refuse a command-line flag the plugin no longer parses.

    A deleted flag parses as nothing, so it produces a server that silently
    never serves -- exactly the failure this whole step exists to remove.
    """
    for arg in extra_args:
        name = arg.lstrip("-").split("=", 1)[0]
        if name in DELETED_FLAGS:
            raise ValueError(
                f"{arg!r} uses -{name}, which the plugin deleted: it parses as "
                "nothing, so the server would boot without it. Use "
                f"-{FLAG_URLABWORKFLOW} / -{FLAG_URLABCAPS} / -{FLAG_URLABNET}."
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
) -> List[str]:
    """Assemble one render-server command line.

    Every flag name comes from the generated wire vocabulary (``_wire``) rather
    than a literal, and both the workflow value and the capability tokens are
    checked against it before we spawn -- a typo becomes a ``ValueError`` here
    instead of a server that boots, binds nothing, and times out later.

    ``target="editor"`` prepends the ``.uproject`` and appends ``-game``. That
    is the editor's standalone-game route, kept as a documented fallback rather
    than the default.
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

    net = (f"index={int(index)},step={int(step_port)},grpc={int(grpc_port)},"
           "bind=127.0.0.1")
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
    _process: Optional[object] = field(default=None, repr=False)
    _connection: Optional[Connection] = field(default=None, repr=False)
    _client: Optional[RenderClient] = field(default=None, repr=False)
    _owner: Optional[RenderOwnerHandle] = field(default=None, repr=False)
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

        Raises :class:`RenderServerError` if the process dies or never answers
        within ``timeout_s``; the message carries the tail of its log.
        """
        launcher = _launcher()  # lazy: urlab_farm imports urlab_client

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
        if auto_port:
            want_step = free_port(want_step, host=host)
            want_grpc = free_port(want_grpc, host=host)
            if want_step == want_grpc:
                want_grpc = free_port(want_grpc + 1, host=host)
        elif _port_open(host, want_step) or _port_open(host, want_grpc):
            raise RenderServerError(
                f"one of {host}:{want_step}/{want_grpc} is already in use; pass other ports or "
                "auto_port=True"
            )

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
        )
        proc = launcher.spawn_detached(cmd, path, env=env)
        server = cls(
            host=host, step_port=want_step, grpc_port=want_grpc,
            command=command, data=data, pid=proc.pid, target=target,
            argv=tuple(cmd), log_path=path, owns_process=True,
            process_group=proc.pid if os.name != "nt" else 0,
            _process=proc,
        )
        _register(server)
        logger.info("render server pid=%d %s:%d log=%s",
                    proc.pid, host, server.command_port, path)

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
    def attach(
        cls,
        endpoint: str = "grpc://127.0.0.1:50051",
        *,
        data: str = "network",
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

        Each instance also gets a distinct ``-URLabNet=index=`` so their ZMQ
        ports do not collide with each other on one host.
        """
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        model = kwargs.pop("model", None)
        base_step = int(step_port if step_port is not None else 5559)
        base_grpc = int(grpc_port if grpc_port is not None else DEFAULT_GRPC_PORT)
        servers: List[RenderServer] = []
        try:
            for offset in range(count):
                servers.append(cls.launch(
                    step_port=base_step + offset * 10, grpc_port=base_grpc + offset,
                    index=index + offset,
                    _connect_session=False, **kwargs
                ))
        except BaseException:
            for started in servers:
                started.close()
            raise
        farm = RenderServerPool(servers)
        if model:
            pool = farm.pool()
            suffix = os.path.splitext(str(model))[1].lower()
            if suffix == ".mjb": pool.install_mjb(open(model, "rb").read())
            elif suffix == ".mjz": pool.install_mjz(open(model, "rb").read())
            else:
                from ._model_upload import flatten_model
                text, paths = flatten_model(model)
                pool.install_xml(text, assets={name: open(path, "rb").read() for name, path in paths.items()})
        return farm

    # -- readiness ---------------------------------------------------------
    def wait_ready(
        self,
        *,
        timeout_s: float = DEFAULT_READY_TIMEOUT_S,
        poll_interval_s: float = 0.25,
    ) -> "RenderServer":
        """Block until the server answers on its RPC port.

        Two things are watched, because they fail differently: the child process
        (a crash-on-boot must not be waited out for three minutes) and the port
        (the only signal that the bridge is actually listening). The registry
        entry is *not* the gate -- UE writes it with ``ComputerName()`` as the
        host and only advertises ``grpc`` when broadcasting, so it cannot
        confirm the endpoint we are about to dial.
        """
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            if _port_open(self.host, self.command_port):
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
                if "render" in connection.metadata.services:
                    self._connection = connection
                    self._client = RenderClient(connection, DataClient(connection))
                    break
                connection.close()
                if time.monotonic() >= deadline:
                    raise RenderServerError(
                        f"{self.endpoint} became reachable but did not advertise render"
                    )
                time.sleep(0.05)
        return self._client

    def attach_owner(self, ttl_s: float = 30.0) -> RenderOwnerHandle:
        if self._owner is not None:
            return self._owner
        claim = self.client.attach_owner(ttl_s)
        if isinstance(claim, PendingResult):
            claim = self.client.collect_attach(claim)
        if isinstance(claim, PendingResult):
            raise RenderServerError("render owner attach remained pending")
        self._owner = claim.owner
        return self._owner

    @property
    def client(self) -> RenderClient:
        """The connected render client (connecting on first access)."""
        return self.connect()

    @property
    def endpoint(self) -> str:
        """Exact selected command URI consumed by ``Connection`` and ``RenderPool``."""
        scheme = "tcp" if self.command == "zmq" else "grpc"
        return f"{scheme}://{self.host}:{self.command_port}"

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
            assets = {name: open(path, "rb").read() for name, path in paths.items()}
        return self._install("install_xml", text, assets=assets, **kwargs)

    def load_mjb(self, mjb, **kwargs) -> Mapping[str, object]:
        value = open(os.fspath(mjb), "rb").read() if isinstance(mjb, (str, os.PathLike)) else bytes(mjb)
        return self._install("install_mjb", value, **kwargs)

    def load_mjz(self, mjz, **kwargs) -> Mapping[str, object]:
        value = open(os.fspath(mjz), "rb").read() if isinstance(mjz, (str, os.PathLike)) else bytes(mjz)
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
        client, self._client = self._client, None
        if client is not None:
            try:
                if self._owner is not None:
                    client.release_owner(self._owner)
            except (OSError, RuntimeError) as exc:
                logger.debug("client close failed: %s", exc)
        self._owner = None
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()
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

    def __init__(self, servers: Sequence[RenderServer]) -> None:
        self._servers: List[RenderServer] = list(servers)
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
