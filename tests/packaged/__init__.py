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

"""Integration tests against a COOKED, PACKAGED render server.

Separate from `tests/integration/` (the editor/PIE track) because the shapes
have nothing in common: there, a scene is authored through editor ops and
play-in-editor is driven; here, a staged binary is launched with flags and
everything crosses the wire. See `conftest.py` for the gate and the matrix.
"""
