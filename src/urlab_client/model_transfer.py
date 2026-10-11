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

"""Get an **in-memory** ``MjModel`` onto a render server, honestly.

:class:`urlab_client.Renderer` is handed an already-compiled ``MjModel``, but
the wire carries model *source*: MJCF (which the server compiles with its own
libmujoco) or a compiled MJB (which it loads verbatim). Neither is free:

* **MJB is version-locked.** A compiled model is a memory image of one MuJoCo
  build. This venv is 3.11.0; the plugin vendors 3.11.1
  (``mjVERSION_HEADER 3011001``). Nothing on the wire reports the server's
  version, so this module refuses the MJB route on a version it cannot vouch
  for and says which two versions disagree, instead of shipping bytes that
  deserialise into a plausible-looking wrong scene.

* **XML cannot always be recovered.** ``MjModel`` keeps no reference to the
  MJCF it came from. MuJoCo's ``mj_saveLastXML`` serialises *the last model
  parsed in this process* -- hand it a different model and it silently writes
  the other one's XML (verified: it does not even warn). So a recovered XML is
  only used when recompiling it reproduces the same model fingerprint, and only
  when it references no external asset files (whose directory is likewise
  unrecoverable).

Order of preference, therefore: caller-supplied XML → validated recovered XML →
version-gated MJB. Pass ``model_xml=`` and none of this is guesswork.
"""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "ModelTransferError",
    "ModelVersionMismatch",
    "compiled_model_bytes",
    "local_mujoco_version",
    "model_fingerprint",
    "recover_xml",
    "send_model",
    "server_mujoco_version",
]

logger = logging.getLogger(__name__)

# The MuJoCo the plugin vendors (UnrealRoboticsLab/third_party/MuJoCo:
# mjVERSION_HEADER 3011001 == 3.11.1). There is no field on the wire that
# reports it -- see the note in send_model -- so it is a constant here,
# overridable per-deployment.
SERVER_MUJOCO_VERSION = "3.11.1"
ENV_SERVER_MUJOCO_VERSION = "URLAB_SERVER_MUJOCO_VERSION"


class ModelTransferError(RuntimeError):
    """An in-memory model could not be put on the wire safely."""


class ModelVersionMismatch(ModelTransferError):
    """The compiled (MJB) route was needed but the two MuJoCos differ.

    ``client_version`` / ``server_version`` are the two builds, so the message
    names both rather than leaving the caller to guess which end is wrong.
    """

    def __init__(self, client_version: str, server_version: str, reason: str) -> None:
        super().__init__(
            f"cannot ship this model as a compiled MJB: this process runs "
            f"MuJoCo {client_version} but the render server runs "
            f"{server_version}. An MJB is a memory image of one build, so the "
            f"server would load a corrupt scene. {reason} Fixes, in order: "
            f"pass model_xml=<path to the MJCF> (the server compiles it with "
            f"its own libmujoco and version skew stops mattering); or set "
            f"${ENV_SERVER_MUJOCO_VERSION} if you know the server matches; or "
            f"allow_version_skew=True to send it anyway."
        )
        self.client_version = client_version
        self.server_version = server_version


def local_mujoco_version() -> str:
    """MuJoCo version of *this* process."""
    import mujoco  # lazy: the client core does not require mujoco

    return str(mujoco.__version__)


def server_mujoco_version() -> str:
    """MuJoCo version the render server is believed to run.

    ``$URLAB_SERVER_MUJOCO_VERSION`` wins when set. This is a *belief*, not a
    handshake value: neither ``render_hello`` nor ``meta`` carries the
    server's MuJoCo version today (see the note in :func:`send_model`).
    """
    return os.environ.get(ENV_SERVER_MUJOCO_VERSION) or SERVER_MUJOCO_VERSION


def model_fingerprint(model: Any) -> Dict[str, Any]:
    """A cheap structural identity for an ``MjModel``.

    Counts plus body and camera names: enough to catch ``mj_saveLastXML``
    handing back a *different* model's XML, which is the failure this guards.
    """
    import mujoco  # lazy

    def names(objtype, count: int) -> Tuple[str, ...]:
        out = []
        for i in range(int(count)):
            name = mujoco.mj_id2name(model, objtype, i)
            out.append(name or "")
        return tuple(out)

    return {
        "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
        "nbody": int(model.nbody), "ngeom": int(model.ngeom),
        "ncam": int(model.ncam), "njnt": int(model.njnt),
        "nmesh": int(model.nmesh), "nlight": int(model.nlight),
        "body_names": names(mujoco.mjtObj.mjOBJ_BODY, model.nbody),
        "camera_names": names(mujoco.mjtObj.mjOBJ_CAMERA, model.ncam),
    }


def _references_files(xml_text: str) -> bool:
    """True if the MJCF points at asset files on disk.

    A recovered XML's ``file=`` paths resolve against a ``meshdir`` we cannot
    reconstruct, so such a model is not shippable from memory alone.
    """
    return "file=" in xml_text


def recover_xml(model: Any) -> Optional[str]:
    """MJCF text for ``model``, or ``None`` when it cannot be recovered safely.

    Uses ``mj_saveLastXML``, which serialises the last XML *parsed in this
    process* -- so the result is recompiled and its fingerprint compared with
    ``model``'s. A mismatch (another model was parsed after this one, or this
    one was built from MJB / an ``MjSpec``) returns ``None`` rather than a
    convincing wrong scene.
    """
    import mujoco  # lazy

    with tempfile.TemporaryDirectory(prefix="urlab_xml_") as tmp:
        path = os.path.join(tmp, "recovered.xml")
        try:
            mujoco.mj_saveLastXML(path, model)
        except (ValueError, RuntimeError, mujoco.FatalError) as exc:
            logger.debug("mj_saveLastXML failed: %s", exc)
            return None
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        if _references_files(text):
            logger.debug("recovered XML references asset files; not usable "
                         "without their directory")
            return None
        try:
            round_trip = mujoco.MjModel.from_xml_string(text)
        except (ValueError, mujoco.FatalError) as exc:
            logger.debug("recovered XML did not recompile: %s", exc)
            return None
    if model_fingerprint(round_trip) != model_fingerprint(model):
        # mj_saveLastXML wrote some *other* model. This is the whole reason the
        # check exists; it is reachable any time two models are loaded.
        logger.debug("recovered XML is a different model; discarding")
        return None
    return text


def compiled_model_bytes(model: Any, *, allow_version_skew: bool = False) -> bytes:
    """Serialise ``model`` to MJB bytes, refusing an unvouched version skew.

    Raises :class:`ModelVersionMismatch` when this process's MuJoCo differs from
    :func:`server_mujoco_version` unless ``allow_version_skew`` is set.
    """
    import mujoco  # lazy
    import numpy as np

    client_version = local_mujoco_version()
    server_version = server_mujoco_version()
    if not allow_version_skew and client_version != server_version:
        raise ModelVersionMismatch(
            client_version, server_version,
            "The model could not be sent as MJCF either (no model_xml= was "
            "given and its XML could not be recovered from memory).",
        )
    size = int(mujoco.mj_sizeModel(model))
    buffer = np.empty(size, dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return buffer.tobytes()


def send_model(
    client: Any,
    model: Any,
    *,
    model_xml: Optional[Any] = None,
    asset_root: Optional[str] = None,
    allow_version_skew: bool = False,
    timeout_ms: int = 120_000,
) -> str:
    """Put ``model`` on ``client``'s server and return the route taken.

    Routes, in preference order (the returned string is one of these):

    ``"xml"``
        ``model_xml`` was supplied -- a path, XML text, or bytes. The server
        compiles it with its own libmujoco, so version skew cannot bite.
    ``"xml_recovered"``
        ``model``'s MJCF was recovered from MuJoCo and *verified* to recompile
        into the same model (see :func:`recover_xml`).
    ``"mjb"``
        Last resort: a compiled model, gated by :func:`compiled_model_bytes`.

    Nothing on the wire reports the server's MuJoCo version today, which is why
    the MJB gate compares against a constant. A ``mujoco_version`` field on
    ``render_hello`` would turn this belief into a fact -- worth adding when
    the handshake is unified (plan step 05).
    """
    if model_xml is not None:
        client.load_xml(model_xml, asset_root=asset_root, timeout_ms=timeout_ms)
        return "xml"

    recovered = recover_xml(model)
    if recovered is not None:
        client.load_xml(recovered, asset_root=asset_root, timeout_ms=timeout_ms)
        return "xml_recovered"

    mjb = compiled_model_bytes(model, allow_version_skew=allow_version_skew)
    client.load_mjb(mjb, timeout_ms=timeout_ms)
    return "mjb"
