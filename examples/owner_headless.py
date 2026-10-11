"""Pending typed input-service replacement.

The former example exposed the retired hybrid ``RenderOwner`` command surface,
including perturbation mutation. Pose publication now uses
``PoseStreamPublisher`` and viewers install sources explicitly with
``ViewerClient``; perturbation input is not yet available on the typed service.
This example is intentionally disabled until that core input operation lands.
"""


def main() -> None:
    raise SystemExit(
        "owner_headless requires the pending typed perturbation input service; "
        "the retired RenderOwner RPC surface is not used as a fallback"
    )


if __name__ == "__main__":
    main()
