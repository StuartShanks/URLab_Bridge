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

"""Typed render fan-out plus the existing discovery/cooperative-lease helpers.

Construction is passive. ``connect()`` creates one ``Connection`` and
``DataClient`` on each endpoint's dedicated worker; every later command and close
runs on that same worker. ``attach_owners()`` is a separate authority action.
Sources are broadcast, while capture camera selections are distributed and kept
as exact endpoint/job associations until collection or explicit release.

Neutral scene descriptors are session scoped and therefore cannot be broadcast:
``install_neutral`` requires one prepared descriptor per exact endpoint URI.
Process launch remains the responsibility of ``RenderServer``; this pool never
activates or invents a partial render service.
"""

from __future__ import annotations

import concurrent.futures
import copy
import ipaddress
import json
import logging
import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, TypeVar, Union,
)

from .discovery import (
    DEFAULT_GRPC_PORT,
    DEFAULT_REGISTRY_TTL_S,
    RegistryEntry,
    default_registry_dir,
    discover,
    parse_host_port,
)
from .connection import Connection, PendingResult
from .connection_endpoint import CommandEndpoint
from .data_client import DataClient
from .render_client import (
	OwnerLease,
	RenderClient,
	RenderCaptureHandle,
	RenderOwnerHandle,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Env var naming a JSON pool-config file, used when from_config() gets no path.
ENV_POOL_CONFIG = "URLAB_RENDER_POOL"

# What a single endpoint may be given as: "host:port" / "host" / "scheme://..." /
# (host, port) / InstanceSpec / a discovered RegistryEntry.
EndpointLike = Union[str, "InstanceSpec", RegistryEntry, Sequence]


class RenderPoolError(RuntimeError):
    """One or more instances failed during a pool operation.

    ``failures`` maps the failed endpoint string to the exception it raised.
    A session does not survive a server restart (its boot identity changes), so
    a failed endpoint stays failed: rebuild the pool to replace it.
    """

    def __init__(self, message: str, failures: Dict[str, BaseException]):
        super().__init__(message)
        self.failures = dict(failures)


@dataclass
class InstanceSpec:
    """One pool endpoint: where it is, and which transport reaches it.

    Cameras are never pinned to an instance; the pool distributes them
    automatically, so an endpoint is all a spec carries. ``scheme`` defaults to
    gRPC because that is what a bare ``host:port`` has always meant here.
    """

    host: str = ""
    port: int = DEFAULT_GRPC_PORT
    scheme: str = "grpc"
    target: Optional[str] = None

    @classmethod
    def from_grpc_target(cls, target: str) -> "InstanceSpec":
        endpoint = CommandEndpoint.from_grpc_target(target)
        return cls(host="", port=0, scheme="grpc", target=endpoint.adapter_target)

    @property
    def endpoint(self) -> str:
        if self.target is not None:
            return self.target
        return f"{_host_literal(self.host)}:{self.port}"

    @property
    def uri(self) -> str:
        """The full endpoint URI, which is what picks the transport."""
        if self.target is not None:
            return CommandEndpoint.from_grpc_target(self.target).canonical_uri
        return f"{self.scheme}://{self.endpoint}"

    def command_uri(self) -> str:
        if self.target is not None:
            return CommandEndpoint.from_grpc_target(self.target).canonical_uri
        scheme = "tcp" if self.scheme == "zmq" else self.scheme
        if scheme not in {"tcp", "grpc"}:
            raise ValueError(f"pool endpoint {self.uri!r} has no supported command scheme")
        return CommandEndpoint.parse(f"{scheme}://{self.endpoint}").canonical_uri


def _host_literal(host: str) -> str:
    """``host`` as it appears in a URI authority: IPv6 literals are bracketed."""
    try:
        ipaddress.IPv6Address(host)
    except ValueError:
        return host
    return f"[{host}]"


def parse_endpoints(spec: Union[str, Sequence[EndpointLike]]) -> List[InstanceSpec]:
    """Normalise endpoints into ``List[InstanceSpec]``.

    Accepts a comma/space-separated string (``"h1:p1, h2:p2"`` -- what a
    ``--endpoints`` CLI flag passes), or a sequence mixing ``"host:port"`` /
    ``"scheme://host:port"`` strings, ``(host, port)`` tuples,
    :class:`InstanceSpec` objects, and discovered
    :class:`~urlab_client.RegistryEntry` values. A bare host defaults to
    :data:`~urlab_client.discovery.DEFAULT_GRPC_PORT`, and a scheme-less endpoint
    to gRPC.
    """
    if isinstance(spec, str):
        items: Sequence[EndpointLike] = [
            s for s in spec.replace(" ", ",").split(",") if s
        ]
    else:
        items = list(spec)

    out: List[InstanceSpec] = []
    for it in items:
        if isinstance(it, InstanceSpec):
            out.append(it)
        elif isinstance(it, RegistryEntry):
            out.append(_spec_from_entry(it))
        elif isinstance(it, (tuple, list)):
            host, port = it
            out.append(InstanceSpec(str(host), int(port)))
        else:
            text = str(it)
            if text[:5].lower() == "grpc+" or ":///" in text or (
                ":" in text
                and "://" not in text
                and text.split(":", 1)[0].lower() in {"dns", "ipv4", "ipv6", "unix", "unix-abstract", "vsock"}
            ):
                ep = CommandEndpoint.parse(text)
                out.append(InstanceSpec(host="", port=0, scheme="grpc", target=ep.adapter_target))
                continue
            scheme = text.split("://", 1)[0] if "://" in text else "grpc"
            host, port = parse_host_port(text, default_port=DEFAULT_GRPC_PORT)
            out.append(InstanceSpec(host, int(port), scheme))
    if not out:
        raise ValueError("no endpoints parsed")
    return out


def _spec_from_entry(entry: RegistryEntry) -> InstanceSpec:
    """A discovered instance's preferred render endpoint.

    gRPC when the entry advertises one -- it is the render server's own face --
    else the ZMQ step port, which every instance has.
    """
    if entry.grpc:
        host, port = parse_host_port(entry.grpc, default_port=DEFAULT_GRPC_PORT)
        return InstanceSpec(host, int(port or DEFAULT_GRPC_PORT), "grpc")
    return InstanceSpec(entry.host, int(entry.step_port), "tcp")


def _load_config(path: Optional[str]) -> List[InstanceSpec]:
    """Read a JSON pool config: ``{"instances": [{"host":..,"port":..}, ...]}``
    (a bare top-level list is also accepted). ``path`` falls back to
    ``$URLAB_RENDER_POOL``."""
    path = path or os.environ.get(ENV_POOL_CONFIG)
    if not path:
        raise ValueError(
            f"no pool-config path given and ${ENV_POOL_CONFIG} is unset")
    with open(path) as f:
        cfg = json.load(f)
    insts = cfg.get("instances") if isinstance(cfg, dict) else cfg
    if not insts:
        raise ValueError(f"pool config {path!r} has no 'instances'")
    out: List[InstanceSpec] = []
    for e in insts:
        if isinstance(e, dict):
            out.append(InstanceSpec(
                str(e["host"]),
                int(e.get("port", DEFAULT_GRPC_PORT)),
                str(e.get("scheme", "grpc")),
            ))
        else:
            out.extend(parse_endpoints([e]))
    return out


@dataclass(frozen=True, slots=True)
class PoolCapturePart:
    endpoint: str
    handle: RenderCaptureHandle
    camera_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PoolCapture:
    parts: tuple[PoolCapturePart, ...]
    frame_id: int


@dataclass(frozen=True, slots=True)
class PoolCameraResult:
    endpoint: str
    frame: Mapping[str, Any]
    metadata: Mapping[str, Any]
    data: bytes | memoryview


@dataclass(slots=True)
class _RenderEndpointState:
    spec: InstanceSpec
    executor: concurrent.futures.ThreadPoolExecutor
    connection: Connection | None = None
    client: RenderClient | None = None
    owner: RenderOwnerHandle | None = None
    lease: OwnerLease | None = None
    scene_revision: str = ""


class RenderPool:
    """N URLab instances addressed together.

    As a class it can discover endpoints. As an instance it holds N render
    endpoints and mirrors :class:`~urlab_client.RenderClient`'s typed surface
    (``install_*`` / ``submit_*`` / ``collect``), broadcasting installs to every
    endpoint concurrently and splitting each capture's cameras between them.

    Cooperative legacy instance leases are intentionally absent; each endpoint
    uses the typed render-owner authority carried by its ``RenderClient``.
    """

    # -- discovery (before you have a pool) --------------------------------

    @staticmethod
    def discover(
        registry_dir: Optional[str] = None,
        *,
        require_caps: Optional[Iterable[str]] = None,
        ttl_s: float = DEFAULT_REGISTRY_TTL_S,
        include_busy: bool = False,
    ) -> List[RegistryEntry]:
        """Discover free same-host instances from the file registry.

        Drops entries whose PID is dead or whose file mtime is older than
        ``ttl_s``, keeps only ``not busy`` (unless ``include_busy``), and filters
        to instances whose grants are a superset of ``require_caps``. Grants are
        their own wire array, separate from the build ``features`` an entry also
        carries: asking for the grant ``camera_rpc`` used to be
        unsatisfiable against an Unreal owner, whose one array named only build
        features. Manager presence is not required: an editor is discoverable
        pre-PIE.
        """
        return discover(
            registry_dir,
            require_caps=require_caps,
            ttl_s=ttl_s,
            include_busy=include_busy,
        )

    # -- typed render fan-out ---------------------------------------------

    def __init__(
        self,
        instances: Sequence[EndpointLike],
        *,
        recv_timeout_ms: int = 10_000,
        data: str = "auto",
    ) -> None:
        """Record endpoints without connecting or claiming render ownership.

        Every endpoint must name a distinct server: per-endpoint state, capture
        parts and results are keyed by the endpoint, so a duplicate would make
        one worker's job overwrite the other's and leak its server-side capture.
        """
        self._specs = parse_endpoints(list(instances))
        seen: Dict[str, str] = {}
        for spec in self._specs:
            key = spec.command_uri().lower()
            if key in seen:
                raise ValueError(
                    f"duplicate pool endpoint {spec.uri!r} (same server as {seen[key]!r})"
                )
            seen[key] = spec.uri
        self._recv_timeout_ms = recv_timeout_ms
        self._data_policy = data
        self._states = [
            _RenderEndpointState(
                spec,
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=f"RenderPool-{index}"
                ),
            )
            for index, spec in enumerate(self._specs)
        ]
        self._connected = False
        self._coherent_scene = False
        self._closed = False

    @classmethod
    def from_endpoints(cls, endpoints: Union[str, Sequence[EndpointLike]], **kw: Any) -> "RenderPool":
        return cls(parse_endpoints(endpoints), **kw)

    @classmethod
    def from_config(cls, path: Optional[str] = None, **kw: Any) -> "RenderPool":
        return cls(_load_config(path), **kw)

    @classmethod
    def from_registry(
        cls, registry_dir: Optional[str] = None, *,
        require_caps: Optional[Iterable[str]] = None, **kw: Any,
    ) -> "RenderPool":
        found = discover(registry_dir, require_caps=require_caps)
        if not found:
            raise RuntimeError(f"no live instances in {registry_dir or default_registry_dir()!r}")
        return cls(found, **kw)

    @property
    def endpoints(self) -> List[str]:
        return [state.spec.uri for state in self._states]

    @property
    def scene_revisions(self) -> Mapping[str, str]:
        return {state.spec.uri: state.scene_revision for state in self._states}

    def __len__(self) -> int:
        return len(self._states)

    def connect(self) -> None:
        if self._closed:
            raise RuntimeError("render pool is closed")
        if self._connected:
            return

        def open_endpoint(state: _RenderEndpointState) -> None:
            connection = Connection(
                state.spec.command_uri(), data=self._data_policy,
                timeout_ms=self._recv_timeout_ms,
            )
            try:
                connection.connect()
                if "render" not in connection.metadata.services:
                    raise RuntimeError(
                        f"{state.spec.uri} does not advertise the render service "
                        f"(services: {sorted(connection.metadata.services)})"
                    )
                state.connection = connection
                state.client = RenderClient(
                    connection, DataClient(connection, verify_shm_digest=False)
                )
            except BaseException:
                connection.close()
                raise

        failures = self._parallel(open_endpoint, "connect", require_connected=False)
        if failures:
            self._close_sessions()
            raise self._error("connect", failures)
        self._connected = True

    def attach_owners(self, ttl_s: float = 30.0) -> None:
        self._require_connected()

        def attach(state: _RenderEndpointState) -> None:
            assert state.client is not None
            state.owner = state.client.claim_owner(ttl_s)
            state.lease = OwnerLease(state.client, state.owner, ttl_s)

        failures = self._parallel(attach, "attach_owners")
        if failures:
            self._parallel(self._release_owner_if_any, "attach rollback")
            raise self._error("attach_owners", failures)

    def release_owners(self) -> None:
        self._require_connected()
        failures = self._parallel(self._release_owner_if_any, "release_owners")
        if failures:
            raise self._error("release_owners", failures)
        self._coherent_scene = False

    def install_mjb(self, data: bytes, **kwargs: Any) -> Mapping[str, str]:
        return self._install_bytes("install_mjb", data, kwargs)

    def install_mjz(self, data: bytes, **kwargs: Any) -> Mapping[str, str]:
        return self._install_bytes("install_mjz", data, kwargs)

    def install_xml(
        self, xml: bytes | str, *, assets: Mapping[str, bytes] | None = None,
        **kwargs: Any,
    ) -> Mapping[str, str]:
        return self._install_bytes("install_xml", xml, {"assets": assets, **kwargs})

    def _install_bytes(self, method: str, source: Any, kwargs: Mapping[str, Any]) -> Mapping[str, str]:
        self._require_owners()
        immutable_source = bytes(source) if isinstance(source, (bytes, bytearray)) else str(source)
        immutable_kwargs = copy.deepcopy(dict(kwargs))

        def install(state: _RenderEndpointState) -> None:
            assert state.client is not None and state.owner is not None
            result = getattr(state.client, method)(
                state.owner, state.scene_revision, immutable_source, **immutable_kwargs
            )
            state.scene_revision = str(result["scene_revision"])

        failures = self._parallel(install, method)
        self._coherent_scene = not failures
        if failures:
            raise self._error(method, failures)
        return self.scene_revisions

    def install_neutral(
        self, sources: Mapping[str, Mapping[str, Any]], **kwargs: Any
    ) -> Mapping[str, str]:
        """Install endpoint-local neutral descriptors.

        Neutral buffer references are session scoped. ``sources`` must therefore
        contain one separately prepared descriptor per exact endpoint URI.
        """
        self._require_owners()
        expected = {state.spec.uri for state in self._states}
        if set(sources) != expected:
            raise ValueError("neutral sources must contain one exact descriptor per endpoint")
        copied = {endpoint: copy.deepcopy(dict(source)) for endpoint, source in sources.items()}

        def install(state: _RenderEndpointState) -> None:
            assert state.client is not None and state.owner is not None
            result = state.client.install_neutral(
                state.owner, state.scene_revision, copied[state.spec.uri], **kwargs
            )
            if isinstance(result, PendingResult):
                raise RuntimeError("neutral install is pending; retain endpoint descriptor and retry explicitly")
            state.scene_revision = str(result["scene_revision"])

        failures = self._parallel(install, "install_neutral")
        self._coherent_scene = not failures
        if failures:
            raise self._error("install_neutral", failures)
        return self.scene_revisions

    def describe_scenes(self) -> Mapping[str, Mapping[str, Any]]:
        self._require_scene()
        results, failures = self._parallel_results(
            lambda state: self._wait_reply(
                state, state.client.describe_scene(state.owner, state.scene_revision)),
            "describe_scenes",
        )
        if failures:
            raise self._error("describe_scenes", failures)
        return results

    def submit_qpos(
        self, qpos: Iterable[float], *, cameras: Sequence[Mapping[str, Any]],
        frame_id: int, **kwargs: Any,
    ) -> PoolCapture:
        snapshot = tuple(float(value) for value in qpos)
        return self._submit("submit_qpos", snapshot, cameras, frame_id, kwargs)

    def submit_cartesian(
        self, poses: Iterable[Iterable[float]], *, cameras: Sequence[Mapping[str, Any]],
        frame_id: int, **kwargs: Any,
    ) -> PoolCapture:
        snapshot = tuple(tuple(float(value) for value in pose) for pose in poses)
        return self._submit("submit_cartesian", snapshot, cameras, frame_id, kwargs)

    def _submit(
        self, method: str, pose: Any, cameras: Sequence[Mapping[str, Any]],
        frame_id: int, kwargs: Mapping[str, Any],
    ) -> PoolCapture:
        self._require_scene()
        selections = tuple(copy.deepcopy(dict(selection)) for selection in cameras)
        buckets: list[list[dict[str, Any]]] = [[] for _ in self._states]
        for index, selection in enumerate(selections):
            if "name" not in selection:
                raise ValueError("each camera selection requires a name")
            buckets[index % len(buckets)].append(selection)
        immutable_kwargs = copy.deepcopy(dict(kwargs))

        def submit(index: int, state: _RenderEndpointState) -> PoolCapturePart | None:
            if not buckets[index]:
                return None
            assert state.client is not None and state.owner is not None
            handle = getattr(state.client, method)(
                state.owner, state.scene_revision, pose,
                cameras=buckets[index], frame_id=frame_id, **immutable_kwargs,
            )
            return PoolCapturePart(
                state.spec.uri, handle,
                tuple(str(camera["name"]) for camera in buckets[index]),
            )

        results, failures = self._parallel_indexed_results(submit, method)
        parts = [part for part in results.values() if part is not None]
        if failures:
            self._cleanup_parts(parts)
            raise self._error(method, failures)
        return PoolCapture(tuple(parts), frame_id)

    def poll(self, capture: PoolCapture) -> Mapping[str, Mapping[str, Any]]:
        return self._capture_operation(capture, "poll_capture", "poll")

    def cancel(self, capture: PoolCapture) -> Mapping[str, Mapping[str, Any]]:
        return self._capture_operation(capture, "cancel_capture", "cancel")

    def release(self, capture: PoolCapture) -> Mapping[str, Mapping[str, Any]]:
        return self._capture_operation(capture, "release_capture", "release")

    def collect(self, capture: PoolCapture, *, wait_timeout_s: float = 30.0) -> Mapping[str, PoolCameraResult]:
        associations = self._parts_by_state(capture)

        def collect_one(state: _RenderEndpointState) -> list[PoolCameraResult]:
            part = associations[state.spec.uri][1]
            assert state.client is not None
            terminal: Mapping[str, Any] | None = None
            try:
                terminal = state.client.wait_capture(part.handle, wait_timeout_s=wait_timeout_s)
                if terminal.get("state") != "succeeded":
                    raise RuntimeError(f"capture ended in {terminal.get('state')}: {terminal.get('message', '')}")
                blob = memoryview(
                    state.client.read_capture_payload(terminal, wait_timeout_s=wait_timeout_s)
                )
                materialization = terminal["materialization"]
                returned = tuple(str(metadata["name"]) for metadata in materialization["cameras"])
                if sorted(returned) != sorted(part.camera_names):
                    raise RuntimeError(
                        f"capture returned cameras {list(returned)}, expected "
                        f"{list(part.camera_names)}"
                    )
                values = []
                for metadata in materialization["cameras"]:
                    start = int(metadata["byte_offset"])
                    length = int(metadata["byte_length"])
                    values.append(PoolCameraResult(
                        state.spec.uri,
                        MappingProxyType(dict(terminal["frame"])),
                        MappingProxyType(dict(metadata)),
                        blob[start:start + length],  # zero-copy view
                    ))
                return values
            finally:
                # render_capture_release frees the capture payload on the server too,
                # so no separate payload_release round trip is needed; the release
                # itself runs on a background worker, off this frame's critical path.
                if terminal is not None:
                    state.client.forget_capture_payload(terminal)
                try: state.client.release_capture_async(part.handle)
                except BaseException: pass

        results, failures = self._parallel_results(
            collect_one, "collect", states=[value[0] for value in associations.values()]
        )
        if failures:
            raise self._error("collect", failures)
        merged: dict[str, PoolCameraResult] = {}
        for values in results.values():
            for value in values:
                name = str(value.metadata["name"])
                if name in merged:
                    raise RuntimeError(f"duplicate camera result {name!r}")
                merged[name] = value
        return merged

    def _capture_operation(self, capture: PoolCapture, method: str, opname: str) -> Mapping[str, Mapping[str, Any]]:
        associations = self._parts_by_state(capture)
        results, failures = self._parallel_results(
            lambda state: self._wait_reply(
                state, getattr(state.client, method)(associations[state.spec.uri][1].handle)),
            opname, states=[value[0] for value in associations.values()],
        )
        if failures:
            raise self._error(opname, failures)
        return results

    def _parts_by_state(self, capture: PoolCapture) -> dict[str, tuple[_RenderEndpointState, PoolCapturePart]]:
        if not isinstance(capture, PoolCapture):
            raise TypeError("capture must be PoolCapture")
        states = {state.spec.uri: state for state in self._states}
        if any(part.endpoint not in states for part in capture.parts):
            raise ValueError("capture belongs to another pool")
        return {part.endpoint: (states[part.endpoint], part) for part in capture.parts}

    def _cleanup_parts(self, parts: Sequence[PoolCapturePart]) -> None:
        by_endpoint = {part.endpoint: part for part in parts}
        states = [state for state in self._states if state.spec.uri in by_endpoint]
        def cleanup(state: _RenderEndpointState) -> None:
            assert state.client is not None
            part = by_endpoint[state.spec.uri]
            terminal = None
            try:
                state.client.cancel_capture(part.handle)
                terminal = state.client.wait_capture(part.handle)
                materialization = terminal.get("materialization") if isinstance(terminal, Mapping) else None
                if isinstance(materialization, Mapping) and materialization.get("state") == "succeeded":
                    state.client.release_capture_payload(terminal)
            finally:
                try: state.client.release_capture(part.handle)
                except BaseException: pass
        self._parallel(cleanup, "submit rollback", states=states)

    def _release_owner_if_any(self, state: _RenderEndpointState) -> None:
        lease, state.lease = state.lease, None
        if lease is not None: lease.stop()
        if state.client is not None and state.owner is not None:
            try: self._wait_reply(state, state.client.release_owner(state.owner))
            finally: state.owner = None; state.scene_revision = ""

    @staticmethod
    def _wait_reply(state: _RenderEndpointState, result: Any, timeout_s: float = 30.0) -> Any:
        assert state.client is not None
        return state.client.wait(result, wait_timeout_s=timeout_s)

    def _parallel(self, fn: Callable[[_RenderEndpointState], Any], opname: str, *, states=None, require_connected=True) -> Dict[str, BaseException]:
        _, failures = self._parallel_results(fn, opname, states=states, require_connected=require_connected)
        return failures

    def _parallel_results(self, fn, opname: str, *, states=None, require_connected=True):
        if require_connected: self._require_connected()
        selected = list(self._states if states is None else states)
        futures = {state.executor.submit(fn, state): state for state in selected}
        results, failures = {}, {}
        for future, state in futures.items():
            try: results[state.spec.uri] = future.result()
            except BaseException as exc: failures[state.spec.uri] = exc
        return results, failures

    def _parallel_indexed_results(self, fn, opname: str):
        self._require_connected()
        futures = {state.executor.submit(fn, index, state): state for index, state in enumerate(self._states)}
        results, failures = {}, {}
        for future, state in futures.items():
            try: results[state.spec.uri] = future.result()
            except BaseException as exc: failures[state.spec.uri] = exc
        return results, failures

    def _error(self, opname: str, failures: Mapping[str, BaseException]) -> RenderPoolError:
        details = "; ".join(f"{endpoint}: {error}" for endpoint, error in failures.items())
        return RenderPoolError(
            f"{opname} failed on {len(failures)}/{len(self._states)} endpoint(s): {details}",
            dict(failures),
        )

    def _require_connected(self) -> None:
        if self._closed: raise RuntimeError("render pool is closed")
        if not self._connected: raise RuntimeError("call connect() before using the render pool")

    def _require_owners(self) -> None:
        self._require_connected()
        if any(state.owner is None for state in self._states): raise RuntimeError("call attach_owners() first")

    def _require_scene(self) -> None:
        self._require_owners()
        if not self._coherent_scene or any(not state.scene_revision for state in self._states):
            raise RuntimeError("pool has no coherent installed scene")

    def _close_sessions(self) -> None:
        def close_one(state: _RenderEndpointState) -> None:
            try: self._release_owner_if_any(state)
            finally:
                if state.connection is not None: state.connection.close()
                state.connection = None; state.client = None
        self._parallel(close_one, "close", require_connected=False)
        self._connected = False

    def close(self) -> None:
        if self._closed: return
        self._close_sessions()
        self._closed = True
        for state in self._states: state.executor.shutdown(wait=True)

    def __enter__(self) -> "RenderPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


__all__ = [
    "ENV_POOL_CONFIG",
    "InstanceSpec",
    "RenderPool",
    "RenderPoolError",
	"PoolCapture",
	"PoolCapturePart",
	"PoolCameraResult",
    "parse_endpoints",
]
