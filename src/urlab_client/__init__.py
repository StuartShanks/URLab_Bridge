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

"""Typed URLab clients and transport composition primitives.

Callers create one passive :class:`Connection`, connect it explicitly, then
compose the service client they need: ``SimulationClient``, ``RenderClient``,
``ViewerClient``, or ``EditorClient``. ``RenderPool`` fans typed render clients
across endpoints. ``PoseStreamPublisher`` and ``OutputReader`` own the separate
live Cartesian stream path.
"""

from . import viewer_sync
from .connection import Connection, PendingResult, RequestTicket
from .data_client import (
    DataClient,
    NetworkPayloadDescriptor,
    NetworkPayloadUpload,
    PayloadLimits,
    PayloadReply,
    ShmPayloadDescriptor,
    ShmPayloadUpload,
)
from .discovery import RegistryEntry, discover
from .editor_client import EditorClient, EditorReply
from .errors import (
    RenderError,
    URLabOutcomeUnknownError,
    URLabRPCError,
    URLabSessionLostError,
    URLabTimeoutError,
)
from .interaction import (
    InteractionAppliedFrame,
    InteractionDrag,
    InteractionGrant,
    InteractionSourceIdentity,
    InteractionWrench,
    MujocoInteractionHandler,
)
from .model_transfer import (
    ModelTransferError,
    ModelVersionMismatch,
    export_compiled_model_bundle,
)
from .output_reader import (
    CameraStreamFrame,
    OutputReader,
    OutputReaderError,
    PoseStreamFrame,
    StreamReopenRequired,
)
from .pool import RenderPool, RenderPoolError
from .pose_producer_service import PoseStreamPublisher
from .render_client import (
    USER_CAMERA,
    CameraFrame,
    OwnerLease,
    RenderCaptureHandle,
    RenderClient,
    RenderOwnerClaim,
    RenderOwnerHandle,
    UserPose,
)
from .render_server import RenderServer, RenderServerError, RenderServerPool
from .renderer import Renderer, patch_mujoco, unpatch_mujoco, use_urlab_renderer
from .simulation_client import (
    ControlClaimResult,
    SimulationClient,
    SimulationControlHandle,
    SimulationReply,
)
from .viewer_client import ViewerClient

__all__ = [
    # the session client
    "Connection",
    "RequestTicket",
    "PendingResult",
    "DataClient",
    "NetworkPayloadDescriptor",
    "NetworkPayloadUpload",
    "ShmPayloadDescriptor",
    "ShmPayloadUpload",
    "PayloadLimits",
    "PayloadReply",
    "SimulationClient",
    "SimulationControlHandle",
    "ControlClaimResult",
    "RenderOwnerHandle",
    "RenderOwnerClaim",
    "RenderCaptureHandle",
    "SimulationReply",
    # the push-regime render client
    "RenderClient",
    "OwnerLease",
    "CameraFrame",
    "UserPose",
    "USER_CAMERA",
    # N typed render instances at once
    "RenderPool",
    # serving a simulation you own
    "PoseStreamPublisher",
    "InteractionSourceIdentity", "InteractionGrant", "InteractionWrench", "InteractionAppliedFrame",
    "InteractionDrag", "MujocoInteractionHandler",
    "OutputReader",
    "OutputReaderError",
    "CameraStreamFrame",
    "PoseStreamFrame",
    "StreamReopenRequired",
    "viewer_sync",
    # managed render-server processes + the drop-in mujoco.Renderer
    "RenderServer",
    "RenderServerPool",
    "ViewerClient",
    "EditorClient",
    "EditorReply",
    "Renderer",
    "patch_mujoco",
    "unpatch_mujoco",
    "use_urlab_renderer",
    # discovery
    "discover",
    "RegistryEntry",
    # values that appear in the signatures above
    # runtime appearance + lights
    # errors
    "URLabRPCError",
    "URLabOutcomeUnknownError",
    "URLabSessionLostError",
    "URLabTimeoutError",
    "RenderError",
    "RenderPoolError",
    "RenderServerError",
    "ModelTransferError",
    "ModelVersionMismatch",
    "export_compiled_model_bundle",
]
