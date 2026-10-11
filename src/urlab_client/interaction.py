"""Typed immutable values for scoped viewer-to-simulation interactions."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Protocol


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value: raise ValueError(f"{name} must be non-empty")
    return value


def _integer(value: Any, name: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} integer")
    return value


def _finite(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number): raise ValueError(f"{name} must be finite")
    return number


def _vec3(value: Any, name: str) -> tuple[float, float, float]:
    try: result = tuple(_finite(item, name) for item in value)
    except TypeError as exc: raise ValueError(f"{name} must be a finite vec3") from exc
    if len(result) != 3: raise ValueError(f"{name} must be a finite vec3")
    return result  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class InteractionSourceIdentity:
    producer_boot_id: str; stream_id: str; stream_generation: int; source_revision: str

    def __post_init__(self) -> None:
        _text(self.producer_boot_id,"producer_boot_id"); _text(self.stream_id,"stream_id")
        _integer(self.stream_generation,"stream_generation",positive=True); _text(self.source_revision,"source_revision")

    def to_wire(self) -> dict[str, object]:
        return {"producer_boot_id":self.producer_boot_id,"stream_id":self.stream_id,
                "stream_generation":self.stream_generation,"source_revision":self.source_revision}

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "InteractionSourceIdentity":
        return cls(value.get("producer_boot_id"), value.get("stream_id"),
                   value.get("stream_generation"), value.get("source_revision"))


@dataclass(frozen=True, slots=True)
class InteractionGrant:
    grant_token: str; source: InteractionSourceIdentity; viewer_boot_id: str; clock_epoch: int; expires_in_s: float

    def __post_init__(self) -> None:
        _text(self.grant_token,"grant_token"); _text(self.viewer_boot_id,"viewer_boot_id")
        _integer(self.clock_epoch,"clock_epoch"); value=_finite(self.expires_in_s,"expires_in_s")
        if value <= 0: raise ValueError("expires_in_s must be positive")

    def to_wire(self) -> dict[str, object]:
        return {"grant_token":self.grant_token,"source":self.source.to_wire(),
                "viewer_boot_id":self.viewer_boot_id,"clock_epoch":self.clock_epoch,
                "expires_in_s":self.expires_in_s}

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "InteractionGrant":
        source=value.get("source")
        if not isinstance(source,Mapping): raise ValueError("grant.source must be a mapping")
        return cls(value.get("grant_token"),InteractionSourceIdentity.from_wire(source),
                   value.get("viewer_boot_id"),value.get("clock_epoch"),value.get("expires_in_s"))


@dataclass(frozen=True, slots=True)
class InteractionWrench:
    body_index: int; force_n: tuple[float,float,float]; torque_nm: tuple[float,float,float]

    def __post_init__(self) -> None:
        _integer(self.body_index,"body_index")
        object.__setattr__(self,"force_n",_vec3(self.force_n,"force_n"))
        object.__setattr__(self,"torque_nm",_vec3(self.torque_nm,"torque_nm"))

    def to_wire(self) -> dict[str, object]:
        return {"body_index":self.body_index,"force_n":list(self.force_n),"torque_nm":list(self.torque_nm)}


@dataclass(frozen=True, slots=True)
class InteractionAppliedFrame:
    frame_id: int; clock_epoch: int; source_time: float

    def __post_init__(self) -> None:
        _integer(self.frame_id,"frame_id",positive=True); _integer(self.clock_epoch,"clock_epoch")
        _finite(self.source_time,"source_time")

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> "InteractionAppliedFrame":
        if value.get("status") != "applied" or value.get("has_source_time") is not True:
            raise ValueError("interaction result is not an applied source frame")
        return cls(value.get("frame_id"), value.get("clock_epoch"), value.get("source_time"))


class InteractionAuthority(Protocol):
    def current_control_identity(self) -> object | None: ...


class InteractionOwnerHandler(Protocol):
    def validate_target(self, body_index: int) -> bool: ...
    def begin_next_step(self, applications: tuple[tuple[str, InteractionWrench], ...]) -> object: ...
    def finish_next_step(self, cleanup_token: object) -> None: ...
