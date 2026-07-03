"""Live end-effector inverse kinematics (URLabMink) namespace: ``client.ik``."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, TYPE_CHECKING

from .base import _RpcNamespace

if TYPE_CHECKING:
    from ..client import URLabClient


class _IkNamespace(_RpcNamespace):
    """Command an articulation's end-effector to a Cartesian target via the
    URLabMink differential-IK solver running on the editor's physics thread."""

    def __init__(self, client: "URLabClient"):
        super().__init__(client, "ik")

    def set_target(
        self,
        pos: Sequence[float],
        *,
        quat: Optional[Sequence[float]] = None,
        frame: str = "hand",
        target: Optional[str] = None,
        active: bool = True,
    ) -> Dict[str, Any]:
        """Drive ``frame`` toward a target in MuJoCo world coordinates.

        Args:
            pos: (x, y, z) target position in MuJoCo world metres.
            quat: optional (w, x, y, z) target orientation; position-only if omitted.
            frame: body frame to drive (default ``"hand"``).
            target: articulation name/id; omit when there is a single articulation.
            active: enable (True) or freeze (False) the IK solve.

        Returns the ``set_ik_target_ok`` reply (resolved actor/frame + echoed target).
        """
        p = [float(x) for x in pos]
        if len(p) != 3:
            raise ValueError("pos must have length 3")
        payload: Dict[str, Any] = {"pos": p, "frame": str(frame), "active": bool(active)}
        if quat is not None:
            q = [float(x) for x in quat]
            if len(q) != 4:
                raise ValueError("quat must have length 4 (w, x, y, z)")
            payload["quat"] = q
        if target is not None:
            payload["target"] = str(target)
        return self._client._rpc("set_ik_target", payload, expected_op="set_ik_target_ok")
