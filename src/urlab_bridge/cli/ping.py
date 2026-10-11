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

"""Establish one passive URLab session and print its advertised contract."""

from __future__ import annotations

import argparse
import logging
import sys

from .common import add_common_args, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="urlab-ping",
        description="Connect passively and print the URLab session capabilities.",
    )
    add_common_args(parser)
    args = parser.parse_args()
    setup_logging()

    from urlab_client import Connection

    endpoint = f"{args.address.rstrip('/')}:{args.step_port}"
    logger.info("Connecting passively to %s", endpoint)
    client = Connection(endpoint)
    try:
        client.connect()
    except Exception as exc:
        logger.error("Handshake failed: %s", exc)
        sys.exit(1)
    try:
        logger.info(
            "Session: %s (instance=%s boot=%s urlab=%s data=%s)",
            client.metadata.session_id, client.metadata.instance_id,
            client.metadata.boot_id, client.metadata.urlab_version,
            client.selected_data,
        )
        logger.info("Services: %s", ", ".join(client.metadata.services) or "-")
        logger.info("Permissions: %s", ", ".join(client.metadata.permissions) or "-")
    finally:
        client.close()


if __name__ == "__main__":
    main()
