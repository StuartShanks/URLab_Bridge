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

"""One reader of the instance registry, returning one type.

A URLab process -- an Unreal instance or a Python owner -- writes
``{registry_dir}/{instance_id}_{pid}.json`` on start and rewrites it on a
heartbeat. Everything that wants to find one reads that directory.

There used to be two readers here: a farm read that surfaced ports and busy
flags, and a joiner read that surfaced buses, scenes and roles. They took
different field subsets of the *same* file into different dataclasses, applied
two different liveness rules, and had drifted -- so the same directory answered
"what is running" differently depending on which one asked. The Unreal side has
since unified the entry shape and the liveness rule; this is the Python half of
that. One :class:`RegistryEntry` carries every field either caller wanted, and
:func:`discover` is the only loop that reads the directory.

See ``docs/plan_render_farm.md`` sections 3.3, 3.4 and 3.6.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import socket
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Default port layout (must match the UE side's -URLabNet=index= derivation):
# step = base + i * stride + 0, state = +1, cam_base = +2.
DEFAULT_PORT_BASE = 5559
DEFAULT_PORT_STRIDE = 10

# gRPC listen port a bare endpoint is assumed to name.
DEFAULT_GRPC_PORT = 50051

# A registry file whose mtime is older than this (seconds) is treated as dead
# even if the PID check is inconclusive. Writers refresh the mtime on a 10 s
# heartbeat, so a live instance never looks this stale.
DEFAULT_REGISTRY_TTL_S = 30.0

# The registry role/capability string that marks an entry as a joinable render
# owner (a producer a viewer/renderer can join). Matches the UE writer
# (InstanceRegistry.cpp) and the Python writer (render_owner.py).
OWNER_ROLE = "render_owner"


def default_registry_dir() -> str:
    """Return the registry directory: ``$URLAB_REGISTRY_DIR`` if set, else the
    platform cache location (``%LOCALAPPDATA%/URLab/registry`` on Windows,
    ``$XDG_CACHE_HOME`` or ``~/.cache`` ``/URLab/registry`` elsewhere).

    Mirrors the UE-side default so a client with no configuration finds the
    editors launched by ``urlab-farm up`` on the same machine.
    """
    override = os.environ.get("URLAB_REGISTRY_DIR")
    if override:
        return override
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache"
        )
    return os.path.join(base, "URLab", "registry")


def pid_alive(pid: int) -> bool:
    """Return True if a process with ``pid`` is currently running.

    Cross-platform and dependency-free: Windows opens a limited-information
    handle and checks the exit code; POSIX uses ``os.kill(pid, 0)``. A PID we
    lack permission to signal is treated as alive (it exists).
    """
    if pid is None or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                # Handle opened but status unreadable: assume alive.
                return True
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, just not ours to signal
        return True
    except OverflowError:  # pid too large to be a real pid_t -> not a process
        return False
    except OSError:
        return False
    return True


def is_owner_entry(data: Mapping[str, Any]) -> bool:
    """The one shared role/grant match for the role-filtered registry readers.

    An entry is an owner when its ``role`` is ``render_owner`` *or* its
    ``capabilities`` list contains ``render_owner``. This is the single rule
    used by every reader that filters by role (here and the UE
    ``DiscoverDrivers``) so they agree on what counts as an owner.

    ``capabilities`` is the *grants* array on both writers -- what a peer may ask
    of this instance. Build/protocol features live under ``features`` and are
    deliberately not consulted here, so a build feature can never satisfy a role
    filter.
    """
    role = str(data.get("role", ""))
    caps = [str(c) for c in (data.get("capabilities") or [])]
    return role == OWNER_ROLE or OWNER_ROLE in caps


def entry_is_live(
    data: Mapping[str, Any],
    mtime: Optional[float],
    *,
    now: Optional[float] = None,
    ttl_s: float = DEFAULT_REGISTRY_TTL_S,
    local_host: bool = True,
    check_ttl: bool = True,
    check_pid: bool = True,
) -> bool:
    """The one liveness rule, applied by every reader of this directory.

    An entry is live when BOTH hold:

    * its file's mtime is within ``ttl_s`` (the writers rewrite it on a 10 s
      heartbeat, so a live instance never looks this stale), and
    * the pid it recorded is a running process.

    Four reader loops used to implement three different definitions of this, so
    the same directory answered "what is running" three different ways depending
    on which code asked: a crashed owner still inside the TTL window was offered
    to the editor as joinable, and an owner that had stopped heartbeating but
    whose process lingered stayed listed forever.

    ``local_host=False`` says the pid was written on another machine and cannot
    be checked from here, so only the TTL applies. That is a property of the
    entry, not a different rule: a remote owner's heartbeat is still required.

    ``check_ttl`` / ``check_pid`` relax one half each for callers that want the
    full picture rather than the reachable one (``ps``-style diagnostics). They
    are the only sanctioned way to see a dead or stale entry, so a reader cannot
    quietly grow a fourth definition of live.
    """
    current = time.time() if now is None else now
    if check_ttl and mtime is not None and (current - mtime) > ttl_s:
        return False
    if not check_pid or not local_host:
        return True
    try:
        pid = int(data.get("pid", 0) or 0)
    except (TypeError, ValueError):
        return False
    return pid_alive(pid)


def parse_host_port(
    endpoint: str, default_port: Optional[int] = None
) -> Tuple[str, Optional[int]]:
    """Split ``host:port`` / ``scheme://host:port`` into ``(host, port)``.

    Single source of truth for endpoint/host parsing (this concept was
    duplicated five times, each stripping schemes differently -- one handled any
    ``scheme://`` via :func:`urllib.parse.urlparse`, the others only
    special-cased a literal ``"tcp://"`` prefix, so e.g. a ``"grpc://"`` endpoint
    leaked into the parsed host there). ``urlparse`` is scheme agnostic, so this
    handles ``tcp://``, ``grpc://`` and other syntactic schemes, as well as
    bare ``host:port`` / ``host``.

    A bare ``host`` (no port) returns ``default_port`` (``None`` if not given) as
    the port.
    """
    text = endpoint.strip()
    if "://" not in text:
        text = "tcp://" + text
    parsed = urlparse(text)
    host = parsed.hostname or "localhost"
    port = parsed.port if parsed.port is not None else default_port
    return host, port


def is_local_host(host: Optional[str]) -> bool:
    """True if ``host`` names this machine, so a recorded pid can be checked."""
    if not host:
        return True  # no host recorded -> assume it was written locally
    if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        return True
    try:
        return host in (socket.gethostname(), socket.getfqdn())
    except OSError:
        return False


def _normalize_time(v: Any) -> Optional[float]:
    """Normalize a registry ``registry_written_at`` value to epoch seconds.

    Both writers now stamp ISO-8601 UTC. The epoch-int branch stays because a
    reader can meet an entry written by an older owner still running in the same
    registry directory, and reading it as ``None`` would silently drop its
    timestamp.
    """
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _derive_ports(
    index: int,
    port_base: int = DEFAULT_PORT_BASE,
    port_stride: int = DEFAULT_PORT_STRIDE,
) -> Tuple[int, int, int]:
    """(step, state, cam_base) ports for an instance index, matching the UE
    ``PortBase + i*PortStride + {0,1,2}`` derivation."""
    root = port_base + index * port_stride
    return root, root + 1, root + 2


def _port(data: Mapping[str, Any], key: str, derived: int) -> int:
    """Read a port from an entry, falling back to the index-derived one only when
    the key is ABSENT.

    This used to be ``int(data.get(key, derived) or derived)``, whose ``or``
    treats an explicit ``0`` as absent. A Python owner writes ``0`` for
    ``state_port`` and ``cam_base_port`` because it has neither a full-state PUB
    nor a camera SHM block, and it writes no ``index``, so the fallback resolved
    to the instance-0 block: every Python owner was advertised as listening on
    5560 and 5561, which nothing is bound to. A deliberate "no such port" must
    survive the read as 0.
    """
    value = data.get(key)
    if value is None:
        return int(derived)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(derived)


@dataclass
class RegistryEntry:
    """One discoverable URLab instance, however it was found.

    Carries the union of what the farm read and the joiner read each used to
    take from the same file: ports and busy/lease state on one side, buses,
    scene and role on the other. ``source`` says where it came from --
    ``registry`` (a file) or ``endpoint`` (a bare endpoint the caller named, unverified).

    ``host`` is always a connectable host: for a probe it is the endpoint the
    client actually reached, never the advertised bind wildcard.
    """

    instance_id: str = ""
    index: int = 0
    pid: int = 0
    host: str = "localhost"
    step_port: int = DEFAULT_PORT_BASE
    state_port: int = DEFAULT_PORT_BASE + 1
    cam_base_port: int = DEFAULT_PORT_BASE + 2
    manager_present: bool = False
    busy: bool = False
    urlab_version: str = ""
    # Grants: what this instance permits a peer to ask of it (render_owner,
    # camera_rpc, accept_input).
    capabilities: Tuple[str, ...] = ()
    # Protocol/build features of the writer's binary (render_sync, model_upload, ...).
    # Separate from grants: the two carried disjoint vocabularies under the one
    # `capabilities` key, so a pool filtering on a grant could never match an
    # Unreal owner, whose array named only build features.
    features: Tuple[str, ...] = ()
    ngeom: int = 0
    # Joiner fields: what a viewer needs to attach to this instance.
    role: str = ""
    scene: str = ""
    transports: Tuple[str, ...] = ()
    bus: Optional[str] = None       # ZMQ viewer PUB (tcp://host:port)
    control: Optional[str] = None   # ZMQ control REP (tcp://host:port)
    grpc: Optional[str] = None      # host:port
    registry_written_at: Optional[float] = None
    source: str = "registry"
    registry_path: Optional[str] = None
    registry_mtime: Optional[float] = None

    @property
    def address(self) -> str:
        """A normalized TCP base address for registry consumers."""
        return f"tcp://{self.host}"

    def is_alive(self) -> bool:
        """True if the PID is running. One half of the liveness rule; readers
        apply the whole of it through :func:`entry_is_live`. Only meaningful for
        same-host entries; a probed instance reports ``pid`` as advertised and
        its liveness is really the successful probe."""
        return pid_alive(self.pid)

    def is_stale(
        self, ttl_s: float = DEFAULT_REGISTRY_TTL_S, now: Optional[float] = None
    ) -> bool:
        """True if the registry file's mtime is older than ``ttl_s``. Always
        False for entries with no file to age out."""
        if self.registry_mtime is None:
            return False
        current = time.time() if now is None else now
        return (current - self.registry_mtime) > ttl_s

    def has_caps(self, require_caps: Optional[Iterable[str]]) -> bool:
        """True if this instance's grants are a superset of ``require_caps`` (or
        ``require_caps`` is empty / None)."""
        if not require_caps:
            return True
        return set(require_caps).issubset(set(self.capabilities))

    def endpoint_for(self, transport: str) -> Optional[str]:
        """The endpoint a viewer dials for the given transport."""
        if transport == "grpc":
            return self.grpc
        if transport == "zmq":
            return self.control  # perturb RPC target; the bus is separate
        return None

    def default_transport(self) -> str:
        """Prefer gRPC when advertised, else ZMQ."""
        if "grpc" in self.transports or self.grpc:
            return "grpc"
        return "zmq"

    # -- constructors ------------------------------------------------------

    @classmethod
    def from_registry(
        cls,
        data: Mapping[str, Any],
        *,
        path: Optional[str] = None,
        mtime: Optional[float] = None,
    ) -> "RegistryEntry":
        """Build from a parsed registry-file dict."""
        index = int(data.get("index", 0) or 0)
        step, state, cam = _derive_ports(index)
        transports = data.get("transports")
        if not transports:
            transports = ["zmq"] + (["grpc"] if data.get("grpc") else [])
        host = str(
            data.get("host")
            or _host_of(data.get("bus") or data.get("control"))
            or "localhost"
        )
        return cls(
            instance_id=str(data.get("instance_id", "")),
            index=index,
            pid=int(data.get("pid", 0) or 0),
            host=host,
            step_port=_port(data, "step_port", step),
            state_port=_port(data, "state_port", state),
            cam_base_port=_port(data, "cam_base_port", cam),
            manager_present=bool(data.get("manager_present", False)),
            busy=bool(data.get("busy", False)),
            urlab_version=str(data.get("urlab_version", "") or ""),
            capabilities=tuple(str(c) for c in (data.get("capabilities") or [])),
            features=tuple(str(f) for f in (data.get("features") or [])),
            ngeom=int(data.get("ngeom", 0) or 0),
            # Both writers stamp `role` unconditionally now, so an empty one
            # means the entry really did not name a role rather than that the
            # writer only emits the key when broadcasting. Reported as read,
            # never invented.
            role=str(data.get("role", "")),
            scene=str(data.get("scene", "")),
            transports=tuple(str(t) for t in transports),
            bus=data.get("bus"),
            control=data.get("control"),
            grpc=data.get("grpc"),
            registry_written_at=_normalize_time(data.get("registry_written_at")),
            source="registry",
            registry_path=path,
            registry_mtime=mtime,
        )

    @classmethod
    def from_endpoint(cls, endpoint: str) -> "RegistryEntry":
        """An explicitly-given endpoint, assumed a gRPC ``host:port``.

        Nothing is verified: the caller named it, so it is reported as given.
        """
        host, port = parse_host_port(endpoint, default_port=DEFAULT_GRPC_PORT)
        host = host or "127.0.0.1"
        return cls(
            instance_id=f"{host}:{port}",
            host=host,
            scene="(explicit)",
            transports=("grpc",),
            grpc=f"{host}:{port}",
            source="endpoint",
        )


def _host_of(endpoint: Optional[str]) -> str:
    if not endpoint:
        return ""
    host, _ = parse_host_port(endpoint)
    return host


def discover(
    registry_dir: Optional[str] = None,
    *,
    endpoints: Optional[Iterable[str]] = None,
    role: Optional[str] = None,
    require_caps: Optional[Iterable[str]] = None,
    include_busy: bool = True,
    include_dead: bool = False,
    include_stale: bool = False,
    ttl_s: float = DEFAULT_REGISTRY_TTL_S,
    prune: bool = False,
) -> List[RegistryEntry]:
    """Every live instance in ``registry_dir``, plus any explicit ``endpoints``.

    The one reader of the registry directory. Filters, in order: ``role`` (use
    :data:`OWNER_ROLE` for joinable owners), liveness (:func:`entry_is_live` --
    fresh mtime AND a running pid, relaxed by ``include_dead`` / ``include_stale``
    for ``ps``-style diagnostics), ``busy``, then the grant and feature supersets.

    ``endpoints`` are ``["host:port", ...]`` assumed to be gRPC and appended
    unverified after the registry entries, so a caller can name a machine the
    local filesystem cannot see.

    A pid is only meaningful on the host that wrote it, so the pid half of the
    liveness rule applies to local entries only; the TTL half applies to every
    entry. With ``prune`` a *genuine ghost* -- a local entry whose process is
    gone -- has its file removed; a stale-but-alive entry is only skipped, never
    deleted, because the process still owns that file and may heartbeat again.
    Pruning is opt-in: deleting another process's file during what reads as a
    list is a surprise, and ``urlab-farm ps`` must be able to show ghosts.

    Unparseable files are skipped with a debug log rather than raising, so one
    corrupt file never breaks discovery.
    """
    directory = registry_dir or default_registry_dir()
    out: List[RegistryEntry] = []
    now = time.time()
    if os.path.isdir(directory):
        for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
            try:
                mtime = os.path.getmtime(path)
                with open(path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
            except (OSError, ValueError) as exc:
                logger.debug("skipping unreadable registry file %s: %s", path, exc)
                continue
            if not isinstance(data, Mapping):
                continue
            if role is not None and not _matches_role(data, role):
                continue
            entry = RegistryEntry.from_registry(data, path=path, mtime=mtime)
            local = is_local_host(entry.host)
            if not entry_is_live(
                data, mtime,
                now=now, ttl_s=ttl_s, local_host=local,
                check_ttl=not include_stale, check_pid=not include_dead,
            ):
                if prune and local and not entry_is_live(
                    data, mtime, now=now, ttl_s=ttl_s, check_ttl=False
                ):
                    try:
                        os.remove(path)
                    except OSError as exc:
                        logger.debug("could not prune ghost entry %s: %s", path, exc)
                continue
            if entry.busy and not include_busy:
                continue
            if not entry.has_caps(require_caps):
                continue
            out.append(entry)
    for endpoint in (endpoints or []):
        endpoint = str(endpoint).strip()
        if endpoint:
            out.append(RegistryEntry.from_endpoint(endpoint))
    return out


def _matches_role(data: Mapping[str, Any], role: str) -> bool:
    """Role filter. ``render_owner`` also matches the grants array, because
    both writers advertise the owner role either way (:func:`is_owner_entry`)."""
    if role == OWNER_ROLE:
        return is_owner_entry(data)
    return str(data.get("role", "")) == role



__all__ = [
    "DEFAULT_GRPC_PORT",
    "DEFAULT_PORT_BASE",
    "DEFAULT_PORT_STRIDE",
    "DEFAULT_REGISTRY_TTL_S",
    "OWNER_ROLE",
    "RegistryEntry",
    "default_registry_dir",
    "discover",
    "entry_is_live",
    "is_local_host",
    "is_owner_entry",
    "parse_host_port",
    "pid_alive",
]
