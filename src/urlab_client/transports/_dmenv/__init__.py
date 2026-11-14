"""Generated dm_env_rpc + UrlabPacket stubs (vendored).

Regenerate from UnrealRoboticsLab/Source/URLabDmEnvRpc/Private/Proto via:
    python -m grpc_tools.protoc -I<ProtoDir> --python_out=. --grpc_python_out=. \
        dm_env_rpc.proto urlab_dm_env_rpc.proto
"""

from __future__ import annotations

from types import ModuleType


def load_stubs() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Return ``(dm_env_rpc_pb2, dm_env_rpc_pb2_grpc, urlab_dm_env_rpc_pb2)``.

    An installed ``dm_env_rpc`` package wins over the vendored copy, so the
    ``dm_env_rpc.v1`` messages are registered in the descriptor pool once.
    """
    try:
        from dm_env_rpc.v1 import dm_env_rpc_pb2, dm_env_rpc_pb2_grpc
    except ImportError:
        from . import dm_env_rpc_pb2, dm_env_rpc_pb2_grpc
    from . import urlab_dm_env_rpc_pb2

    return dm_env_rpc_pb2, dm_env_rpc_pb2_grpc, urlab_dm_env_rpc_pb2
