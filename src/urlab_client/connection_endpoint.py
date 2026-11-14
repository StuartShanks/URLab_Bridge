"""Strict command-endpoint parsing for the explicit Connection API."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit


_DNS_HOST = re.compile(
    r"(?=.{1,253}\Z)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\Z"
)
_RESOLVER_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*\Z")
_GRPC_RESOLVER_SCHEMES = frozenset({"dns", "ipv4", "ipv6", "unix", "unix-abstract", "vsock"})
_NON_GRPC_SCHEMES = frozenset({"tcp", "grpc", "shm", "zmq", "http", "https", "ws", "wss"})


@dataclass(frozen=True)
class CommandEndpoint:
    """A dialable URLab command endpoint with no implicit transport choice."""

    scheme: str
    host: str
    port: int
    target: str | None = None

    @classmethod
    def from_grpc_target(cls, target: str) -> "CommandEndpoint":
        """Wrap an explicit gRPC name-resolver target URI for ``grpc.insecure_channel``."""
        if not isinstance(target, str) or not target.strip():
            raise ValueError("gRPC target must be a non-empty resolver URI")
        if any(character.isspace() or ord(character) < 32 for character in target):
            raise ValueError("gRPC target must not contain whitespace or control characters")
        if "?" in target or "#" in target:
            raise ValueError("gRPC target must not contain a query or fragment")
        if ":" not in target:
            raise ValueError("gRPC target requires a resolver scheme")
        resolver_scheme, rest = target.split(":", 1)
        if not _RESOLVER_SCHEME.fullmatch(resolver_scheme) or not rest or rest in {"//", "///"}:
            raise ValueError(f"invalid gRPC target {target!r}")
        if resolver_scheme.lower() in {"tcp", "shm", "zmq"}:
            raise ValueError(f"{resolver_scheme}:// is not a gRPC resolver target")
        if resolver_scheme.lower() == "grpc":
            return cls.parse(target)
        return cls(scheme="grpc", host="", port=0, target=target)

    @classmethod
    def parse(cls, uri: str) -> "CommandEndpoint":
        if not isinstance(uri, str) or not uri.strip():
            raise ValueError("command endpoint must be a non-empty tcp:// or grpc:// URI")
        if any(character.isspace() or ord(character) < 32 for character in uri):
            raise ValueError("command endpoint must not contain whitespace or control characters")
        if "?" in uri or "#" in uri:
            raise ValueError("command endpoint must not contain a query or fragment")
        if uri[:5].lower() == "grpc+":
            return cls.from_grpc_target(uri[5:])
        try:
            parsed = urlsplit(uri)
        except ValueError as exc:
            raise ValueError(f"invalid command endpoint {uri!r}: {exc}") from exc
        if not parsed.scheme:
            raise ValueError("command endpoint requires an explicit tcp:// or grpc:// scheme")
        scheme = parsed.scheme.lower()
        if scheme == "shm":
            raise ValueError("shm:// is a data path, not a command endpoint; use tcp://")
        if scheme not in _NON_GRPC_SCHEMES and (
            scheme in _GRPC_RESOLVER_SCHEMES or uri[len(parsed.scheme):].startswith(":///")
        ):
            return cls.from_grpc_target(uri)
        if scheme not in {"tcp", "grpc"}:
            raise ValueError("command endpoint scheme must be tcp:// or grpc://")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("command endpoint must not contain userinfo")
        if parsed.path:
            raise ValueError("command endpoint must not contain a path or trailing slash")
        if parsed.query:
            raise ValueError("command endpoint must not contain a query")
        if parsed.fragment:
            raise ValueError("command endpoint must not contain a fragment")
        if not parsed.netloc or parsed.hostname is None:
            raise ValueError("command endpoint requires a host and port")
        host = parsed.hostname
        if not host or host == "*":
            raise ValueError("command endpoint host must be a concrete dialable host")
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("command endpoint port must be an integer from 1 through 65535") from exc
        if port is None:
            raise ValueError("command endpoint requires an explicit port")
        if not 1 <= port <= 65535:
            raise ValueError("command endpoint port must be from 1 through 65535")
        cls._validate_host(host)
        return cls(scheme=scheme, host=host, port=port)

    @staticmethod
    def _validate_host(host: str) -> None:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if re.fullmatch(r"[0-9.]+", host):
                raise ValueError("command endpoint host is not a valid IPv4 address")
            if not _DNS_HOST.fullmatch(host):
                raise ValueError("command endpoint host must be a valid DNS name, IPv4, or bracketed IPv6 address")
            return
        if address.is_unspecified:
            raise ValueError("command endpoint must not dial wildcard host 0.0.0.0 or ::")

    @property
    def adapter_target(self) -> str:
        """Target string consumed by a command adapter."""
        if self.target is not None:
            return self.target
        try:
            ipaddress.IPv6Address(self.host)
        except ValueError:
            return f"{self.host}:{self.port}"
        return f"[{self.host}]:{self.port}"

    @property
    def canonical_uri(self) -> str:
        if self.target is not None:
            return self.target
        return f"{self.scheme}://{self.adapter_target}"
