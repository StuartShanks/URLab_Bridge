# Copyright (c) 2026 Jonathan Embley-Riches. All rights reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""The client's filename guard must never accept a name the server refuses.

The client validates asset filenames before upload so a bad name fails without
paying a round trip. That only works if every name the client accepts is one
the server accepts too; the client may be stricter (it only emits bare
flattened names), never looser.

The server's rule lives in `MjModelSource.cpp::IsContainedRelativePath`. This
transcribes it and asserts the client is a subset of it, case by case.
"""
from __future__ import annotations

import re

import pytest

from urlab_client._model_upload import is_bare_filename


def server_accepts(name: str) -> bool:
    """Transcribed from MjModelSource.cpp::IsContainedRelativePath (files)."""
    if not name or "\0" in name or ":" in name:
        return False
    segments = re.split(r"[/\\]", name)
    if any(segment in ("", "..") for segment in segments):
        return False
    return segments[-1] != "."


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
    "/rooted.obj",     # rooted
    "\\rooted.obj",
    "\\\\server\\share.obj",  # UNC
    "../up.obj",       # traversal
    "sub/../up.obj",
    "C:x.png",         # drive-qualified
    "ab:c.png",        # embedded colon: a Windows alternate data stream
    "tex:1.png",
    "a\0b",            # NUL
]

CLIENT_ONLY_REFUSED = [
    "sub/dir.obj",     # the server accepts contained subpaths; flattening never emits them
    "sub\\dir.obj",
]


def test_transcription_matches_the_rule() -> None:
    assert all(server_accepts(name) for name in ACCEPTED + CLIENT_ONLY_REFUSED)
    assert not any(server_accepts(name) for name in REFUSED)


@pytest.mark.parametrize("name", CLIENT_ONLY_REFUSED)
def test_client_is_stricter_for_subpaths(name: str) -> None:
    assert not is_bare_filename(name)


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
