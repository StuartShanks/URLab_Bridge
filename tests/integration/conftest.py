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

"""Skip gate for the live integration tests.

Every test under tests/integration/ drives a real URLab process and is
skipped unless URLAB_LIVE=1. The render tests also need URLAB_RENDER_SERVER
(a packaged launcher or editor binary); each module checks the variables it
uses and launches its own server, so no editor state is assumed.
"""

from __future__ import annotations

import os

import pytest

LIVE = os.environ.get("URLAB_LIVE") == "1"


def pytest_collection_modifyitems(config, items):
    if LIVE:
        return
    skip = pytest.mark.skip(reason="URLAB_LIVE=1 not set; live-UE tests skipped")
    for item in items:
        if "tests/integration" in item.nodeid.replace("\\", "/"):
            item.add_marker(skip)
