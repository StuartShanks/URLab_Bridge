"""Pending typed input-service replacement.

The old demo mixed source serving, pose publication, and remote perturbations in
one legacy owner. Typed source installation is now explicit through
``ViewerClient`` and Cartesian publication through ``PoseStreamPublisher``.
Remote perturbations remain pending, so this example is disabled rather than
routing through the retired hybrid RPC API.
"""


def main() -> None:
    raise SystemExit(
        "owner_viewer_franka requires the pending typed perturbation input "
        "service; the retired RenderOwner RPC surface is not a fallback"
    )


if __name__ == "__main__":
    main()
