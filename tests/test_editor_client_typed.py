from types import SimpleNamespace

import pytest

from urlab_client import EditorClient, PendingResult
from urlab_client._wire.operation_schema import validate_request_body


class FakeConnection:
    def __init__(self, services=("editor",)):
        self.closed = False
        self.metadata = SimpleNamespace(boot_id="boot", session_id="session", services=services,
                                        permissions=("accept_editor_commands",))
        self.calls = []

    def rpc(self, op, body):
        validate_request_body(op, body)
        self.calls.append((op, dict(body)))
        return {"completed": op}

    def execute(self, ticket):
        self.calls.append(("collect", ticket))
        return {"completed": ticket.op}


def test_editor_client_is_passive_and_uses_only_typed_editor_operations():
    connection = FakeConnection()
    editor = EditorClient(connection)
    assert connection.calls == []

    editor.scene.create_level("Scratch", force_overwrite=True)
    editor.scene.import_xml("/tmp/model.xml")
    editor.scene.spawn_actor("/Game/BP", "robot", rotation_quat=(1, 0, 0, 0))
    editor.scene.spawn_grid("/Game/BP", "grid", 2, 3, spacing=(1, 1, 0))
    editor.scene.spawn_light("point", "key")
    editor.scene.set_actor_transform("robot", location=(1, 2, 3))
    editor.pie.begin(level_path="/Game/Scratch", timeout_s=4)
    editor.pie.status()
    editor.pie.stop()
    editor.outliner.find_actors(tag="robot", in_pie=True)
    editor.outliner.get_actor_bounds("robot")
    editor.outliner.add_quick_convert("robot")

    assert all(op.startswith("editor_") for op, _ in connection.calls)
    assert connection.calls[0] == (
        "editor_create_level", {"name": "Scratch", "force_overwrite": True}
    )
    assert connection.calls[6] == (
        "editor_begin_pie", {"timeout_s": 4, "level_path": "/Game/Scratch"}
    )


def test_editor_client_rejects_wrong_service_identity_and_ambiguous_rotation():
    with pytest.raises(RuntimeError, match="does not advertise"):
        EditorClient(FakeConnection(("render",)))
    denied = FakeConnection()
    denied.metadata.permissions = ()
    with pytest.raises(PermissionError, match="accept_editor_commands"):
        EditorClient(denied)

    connection = FakeConnection()
    editor = EditorClient(connection)
    with pytest.raises(ValueError, match="mutually exclusive"):
        editor.scene.spawn_actor(
            "/Game/BP", "robot", rotation_quat=(1, 0, 0, 0), rotation_euler=(0, 0, 0)
        )
    connection.metadata = SimpleNamespace(
        boot_id="new-boot", session_id="session", services=("editor",),
        permissions=("accept_editor_commands",)
    )
    with pytest.raises(RuntimeError, match="identity changed"):
        editor.scene.snapshot()


def test_editor_pending_collection_reuses_the_exact_ticket():
    connection = FakeConnection()
    editor = EditorClient(connection)
    ticket = SimpleNamespace(op="editor_import_xml")
    pending = PendingResult(ticket)  # type: ignore[arg-type]
    assert editor.collect(pending) == {"completed": "editor_import_xml"}
    assert connection.calls == [("collect", ticket)]
