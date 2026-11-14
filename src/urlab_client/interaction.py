"""Typed immutable values for scoped viewer-to-simulation interactions.

Frames and units
----------------
Every interaction value is in MuJoCo coordinates: right-handed, Z up, SI units
(metres, newtons, newton-metres, seconds). Nothing here is in Unreal units; the
UE viewer converts its own centimetre, left-handed (Y-flipped) coordinates before
it builds a wrench. A wrench is world-frame unless ``body_frame`` is true, in
which case force, torque and ``point_m`` are expressed in the body frame
(``xpos``/``xmat``) and are re-rotated every step the wrench is held. The force
acts at the body centre of mass (``xipos``) unless ``point_m`` is given, in which
case the owner adds ``(point - xipos) x force`` to the torque.

Timing
------
``duration_s == 0`` applies the wrench to exactly one authoritative step, an
impulse of ``force * timestep``. A positive ``duration_s`` holds it on every step
whose start time is before ``first_step_time + duration_s``, so the impulse is
``force * duration_s`` rounded up to whole steps, independent of how often the
client submits. A submission on a ``channel`` replaces the previous hold on the
same grant and channel, so a drag is a stream of short holds on one channel that
lapses by itself if the client stops; a zero-duration, zero-force submission on
the channel releases it. Holds end early on grant revoke or expiry and on any
source, control or clock epoch change.

Idempotency
-----------
Each :class:`InteractionWrench` carries an ``interaction_id``. Resubmitting the
same value (for example after ``outcome_unknown``) never applies it twice; build a
new value, or use :meth:`InteractionWrench.renewed`, for a new interaction.
"""
from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

MAX_DURATION_S = 30.0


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


def _new_interaction_id() -> str:
    return uuid.uuid4().hex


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
    def from_wire(cls, value: Mapping[str, Any]) -> InteractionSourceIdentity:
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
    def from_wire(cls, value: Mapping[str, Any]) -> InteractionGrant:
        source=value.get("source")
        if not isinstance(source,Mapping): raise ValueError("grant.source must be a mapping")
        return cls(value.get("grant_token"),InteractionSourceIdentity.from_wire(source),
                   value.get("viewer_boot_id"),value.get("clock_epoch"),value.get("expires_in_s"))


@dataclass(frozen=True, slots=True)
class InteractionWrench:
    """One SI wrench on one body; see the module docstring for frames and timing."""

    body_index: int; force_n: tuple[float,float,float]; torque_nm: tuple[float,float,float]
    body_frame: bool = False
    point_m: tuple[float,float,float] | None = None
    duration_s: float = 0.0
    channel: str | None = None
    interaction_id: str | None = field(default_factory=_new_interaction_id)

    def __post_init__(self) -> None:
        _integer(self.body_index,"body_index")
        object.__setattr__(self,"force_n",_vec3(self.force_n,"force_n"))
        object.__setattr__(self,"torque_nm",_vec3(self.torque_nm,"torque_nm"))
        if type(self.body_frame) is not bool: raise ValueError("body_frame must be bool")
        if self.point_m is not None: object.__setattr__(self,"point_m",_vec3(self.point_m,"point_m"))
        duration=_finite(self.duration_s,"duration_s")
        if duration < 0 or duration > MAX_DURATION_S: raise ValueError("duration_s must be in [0, 30]")
        object.__setattr__(self,"duration_s",duration)
        if self.channel is not None: _text(self.channel,"channel")
        if self.interaction_id is not None: _text(self.interaction_id,"interaction_id")

    def renewed(self, **changes: Any) -> InteractionWrench:
        """Copy with a fresh interaction_id (and any field changes) for a new submission."""
        changes.setdefault("interaction_id", _new_interaction_id())
        return replace(self, **changes)

    @classmethod
    def hold(cls, body_index: int, force_n: Any, torque_nm: Any = (0.0, 0.0, 0.0), *,
             duration_s: float, channel: str | None = None, body_frame: bool = False,
             point_m: Any = None) -> InteractionWrench:
        """A wrench held for ``duration_s`` of simulation time."""
        return cls(body_index, force_n, torque_nm, body_frame=body_frame, point_m=point_m,
                   duration_s=duration_s, channel=channel)

    @classmethod
    def release(cls, body_index: int, channel: str) -> InteractionWrench:
        """Ends the hold on ``channel`` with a zero, one-step contribution."""
        return cls(body_index, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), channel=_text(channel, "channel"))

    def to_wire(self) -> dict[str, object]:
        value: dict[str, object] = {"body_index":self.body_index,"force_n":list(self.force_n),
                                    "torque_nm":list(self.torque_nm)}
        if self.body_frame: value["body_frame"]=True
        if self.point_m is not None: value["point_m"]=list(self.point_m)
        if self.duration_s > 0: value["duration_s"]=self.duration_s
        if self.channel is not None: value["channel"]=self.channel
        if self.interaction_id is not None: value["interaction_id"]=self.interaction_id
        return value

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> InteractionWrench:
        point=value.get("point_m")
        return cls(value.get("body_index"),tuple(value.get("force_n") or ()),tuple(value.get("torque_nm") or ()),
                   body_frame=bool(value.get("body_frame",False)),
                   point_m=None if point is None else tuple(point),
                   duration_s=value.get("duration_s",0.0),channel=value.get("channel"),
                   interaction_id=value.get("interaction_id"))


@dataclass(frozen=True, slots=True)
class InteractionAppliedFrame:
    frame_id: int; clock_epoch: int; source_time: float

    def __post_init__(self) -> None:
        _integer(self.frame_id,"frame_id",positive=True); _integer(self.clock_epoch,"clock_epoch")
        _finite(self.source_time,"source_time")

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> InteractionAppliedFrame:
        if value.get("status") != "applied" or value.get("has_source_time") is not True:
            raise ValueError("interaction result is not an applied source frame")
        return cls(value.get("frame_id"), value.get("clock_epoch"), value.get("source_time"))


class InteractionDrag:
    """Drives a sustained drag as a stream of short holds on one channel.

    ``submit`` sends one wrench, for example
    ``functools.partial(viewer.submit_interaction, owner, revision, grant)``.
    Call :meth:`update` at least once per ``lease_s``; each update replaces the
    previous hold, and if updates stop the force lapses after ``lease_s`` of
    simulation time. :meth:`release` ends it immediately.
    """

    def __init__(self, submit: Callable[[InteractionWrench], Any], body_index: int, *,
                 channel: str = "drag", lease_s: float = 0.25, body_frame: bool = False) -> None:
        if not callable(submit): raise TypeError("submit must be callable")
        _integer(body_index, "body_index"); _text(channel, "channel")
        lease = _finite(lease_s, "lease_s")
        if lease <= 0 or lease > MAX_DURATION_S: raise ValueError("lease_s must be in (0, 30]")
        self._submit, self.body_index, self.channel = submit, body_index, channel
        self.lease_s, self.body_frame = lease, body_frame

    def update(self, force_n: Any, torque_nm: Any = (0.0, 0.0, 0.0), *, point_m: Any = None) -> Any:
        return self._submit(InteractionWrench.hold(self.body_index, force_n, torque_nm,
            duration_s=self.lease_s, channel=self.channel, body_frame=self.body_frame, point_m=point_m))

    def release(self) -> Any:
        return self._submit(InteractionWrench.release(self.body_index, self.channel))


class InteractionAuthority(Protocol):
    def current_control_identity(self) -> object | None: ...


class InteractionOwnerHandler(Protocol):
    """Applies wrenches for one step. Every method runs on the owner (stepping) thread.

    ``begin_next_step`` receives every contribution for the coming step, including
    each held wrench again, and returns a token that ``finish_next_step`` uses to
    undo them after the step.
    """
    def validate_target(self, body_index: int) -> bool: ...
    def begin_next_step(self, applications: tuple[tuple[str, InteractionWrench], ...]) -> object: ...
    def finish_next_step(self, cleanup_token: object) -> None: ...


class MujocoInteractionHandler:
    """Owner handler that adds interaction wrenches to a MuJoCo ``xfrc_applied``.

    Contributions are added on top of whatever the owner already put in
    ``xfrc_applied`` and the previous values are restored after the step.
    """

    def __init__(self, model: Any, data: Any) -> None:
        self._model, self._data = model, data

    def validate_target(self, body_index: int) -> bool:
        return type(body_index) is int and 0 <= body_index < int(self._model.nbody)

    def begin_next_step(self, applications: tuple[tuple[str, InteractionWrench], ...]) -> object:
        import numpy as np
        saved: dict[int, Any] = {}; refreshed = False
        try:
            for _, wrench in applications:
                body = wrench.body_index
                if body not in saved: saved[body] = np.array(self._data.xfrc_applied[body], copy=True)
                if (wrench.body_frame or wrench.point_m is not None) and not refreshed:
                    self._refresh_kinematics(); refreshed = True
                force, torque = self.world_wrench(wrench)
                self._data.xfrc_applied[body, :3] += force
                self._data.xfrc_applied[body, 3:] += torque
        except BaseException:
            self.finish_next_step(saved); raise
        return saved

    def finish_next_step(self, cleanup_token: object) -> None:
        for body, values in dict(cleanup_token or {}).items(): self._data.xfrc_applied[body] = values

    def world_wrench(self, wrench: InteractionWrench) -> tuple[Any, Any]:
        """World-frame force and COM torque of ``wrench`` at the current pose."""
        import numpy as np
        force = np.asarray(wrench.force_n, dtype=float); torque = np.asarray(wrench.torque_nm, dtype=float)
        body = wrench.body_index
        rotation = np.asarray(self._data.xmat[body], dtype=float).reshape(3, 3)
        if wrench.body_frame: force, torque = rotation @ force, rotation @ torque
        if wrench.point_m is not None:
            point = np.asarray(wrench.point_m, dtype=float)
            if wrench.body_frame: point = np.asarray(self._data.xpos[body], dtype=float) + rotation @ point
            torque = torque + np.cross(point - np.asarray(self._data.xipos[body], dtype=float), force)
        return force, torque

    def _refresh_kinematics(self) -> None:
        try:
            import mujoco
        except ImportError:
            return
        if isinstance(self._model, mujoco.MjModel) and isinstance(self._data, mujoco.MjData):
            mujoco.mj_kinematics(self._model, self._data); mujoco.mj_comPos(self._model, self._data)
