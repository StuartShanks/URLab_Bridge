# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""The client's filename guard must agree with the server's, exactly.

The client validates asset filenames before upload so a bad name fails without
paying a round trip. That only works if the two rules are the same rule. They
were not: the client accepted five classes of name the server refused, so for
those the check did nothing except delay the rejection -- and one of them let a
NUL byte cross the wire.

The server's rule lives in `RpcHandlers_ModelUpload.cpp::IsBareFilename`. This
transcribes it and asserts the client matches, case by case.
"""
from __future__ import annotations

import pytest

from urlab_client._model_upload import is_bare_filename

# Transcribed from RpcHandlers_ModelUpload.cpp::IsBareFilename. If the server
# changes, change this first and watch it go red.
ACCEPTED = [
    "mesh.obj",
    "texture.png",
    "base..lod.obj",   # no separator, so nothing to traverse with
    "..hidden.png",    # likewise: a real filename, not a parent reference
    "a.b.c.stl",
    "-leading-dash.obj",
]

REFUSED = [
    "",                # empty
    ".",               # this directory
    "..",              # the parent
    "sub/dir.obj",     # forward separator
    "sub\\dir.obj",    # back separator
    "/rooted.obj",     # rooted
    "\\rooted.obj",
    "C:x.png",         # drive-qualified
    "ab:c.png",        # embedded colon: a Windows alternate data stream
    "tex:1.png",
    "a\0b",            # NUL
]


@pytest.mark.parametrize("name", ACCEPTED)
def test_names_the_server_accepts_pass_the_client(name: str) -> None:
    assert is_bare_filename(name), (
        f"the client refuses {name!r}, which the server accepts, so a legal "
        "asset can never be uploaded"
    )


@pytest.mark.parametrize("name", REFUSED)
def test_names_the_server_refuses_fail_the_client(name: str) -> None:
    assert not is_bare_filename(name), (
        f"the client accepts {name!r}, which the server refuses. The upload is "
        "sent and rejected after the round trip the client check exists to "
        "avoid -- and for the NUL case, a null byte crosses the wire first."
    )
