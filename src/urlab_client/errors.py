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

"""Exception types raised by URLab clients.

`URLabRPCError`        -- generic RPC failure carrying a stable error code.
`URLabSessionLostError` -- the server no longer holds this session; reconnect.
`RenderError`          -- the render server/owner refused a render op.

Protocol-2 ``Connection`` failures come from strict correlated reply envelopes;
transport failures may instead report an unknown logical outcome and retain the
immutable request ticket for an explicit recovery attempt.
"""

from __future__ import annotations

from typing import Optional

ERR_BAD_REQUEST = "bad_request"


class URLabRPCError(RuntimeError):
    def __init__(self, code: str, message: str, *, op: Optional[str] = None):
        super().__init__(f"[{code}] {message} (op={op!r})")
        self.code = code
        self.message = message
        self.op = op


class URLabOutcomeUnknownError(URLabRPCError):
    """A sent logical request received no trustworthy correlated outcome."""

    def __init__(self, message: str, *, op: str, ticket: object):
        super().__init__("outcome_unknown", message, op=op)
        self.ticket = ticket
        self.request_sent = True
        self.outcome_unknown = True


SESSION_LOST_CODES = frozenset({"session_expired", "boot_mismatch"})


class URLabSessionLostError(URLabRPCError):
    """The server no longer holds this Connection's session.

    ``session_expired`` means the session idled past ``session_idle_timeout_s``
    or is unknown to the server; ``boot_mismatch`` means the server process
    restarted. The Connection cannot recover: close it, open a new
    ``Connection``, ``connect()`` and attach owners again. When
    ``outcome_unknown`` is true the failed request may already have run, so
    re-send it only if it is safe to repeat.
    """


class URLabTimeoutError(URLabRPCError, TimeoutError):
    """Raised by the client-side await/readiness layer when a wait exceeds its
    deadline. Also a ``TimeoutError`` so ``except TimeoutError`` works.

    ``server_alive`` reflects whether the state stream looked fresh at timeout:
    ``True`` -> server alive but the op is slow; ``False`` -> server appears
    silent/hung; ``None`` -> no liveness signal available (e.g. not in PIE).

    Protocol-2 Connection timeouts also carry ``request_sent`` for the current
    attempt and ``outcome_unknown`` for the logical ticket across all attempts.
    A recovery attempt can therefore expire before sending while the outcome of
    an earlier accepted attempt remains unknown.
    """

    def __init__(
        self,
        description: str,
        *,
        waited_s: float,
        server_alive: Optional[bool] = None,
        op: Optional[str] = None,
    ):
        if server_alive is True:
            tail = " (server alive but slow)"
        elif server_alive is False:
            tail = " (server appears silent/hung)"
        else:
            tail = ""
        super().__init__(
            "timeout", f"{description}: not ready after {waited_s:.1f}s{tail}", op=op
        )
        self.description = description
        self.waited_s = waited_s
        self.server_alive = server_alive


class RenderError(URLabRPCError):
    """A render process or typed capture operation returned a coded error."""

    def __init__(self, message: str, *, code: str = ERR_BAD_REQUEST,
                 op: Optional[str] = None) -> None:
        super().__init__(code, message, op=op)
