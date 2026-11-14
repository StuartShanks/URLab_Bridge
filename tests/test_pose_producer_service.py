from __future__ import annotations

import struct
import time

import pytest

from urlab_client.connection import Connection
from urlab_client.locked_latest_frame import LockedLatestFrameReader
from urlab_client.pose_producer_service import PoseStreamPublisher
from urlab_client.pose_stream_codec import decode_pose_frame
from urlab_client.connection import PendingResult
from urlab_client.interaction import InteractionAppliedFrame, InteractionWrench


class _Authority:
    identity = (1, "control")
    def current_control_identity(self): return self.identity


class _Handler:
    def __init__(self): self.batches=[]; self.finished=[]
    def validate_target(self, body_index): return body_index < 4
    def begin_next_step(self, applications): self.batches.append(applications); return "cleanup"
    def finish_next_step(self, cleanup_token): self.finished.append(cleanup_token)


def _interaction_publisher(tmp_path):
    publisher=PoseStreamPublisher(max_payload_bytes=4096,shm_base=str(tmp_path))
    publisher.commit_source("scene"); authority=_Authority(); handler=_Handler()
    publisher.set_interaction_handler(handler,authority); publisher.bind_interaction_source()
    publisher.publish(struct.pack("<7d",1,2,3,1,0,0,0),frame_id=1,clock_epoch=7,source_time=.1)
    return publisher,authority,handler


def _interaction_body(grant, body_index=1):
    return {"grant":grant.to_wire(),"wrench":InteractionWrench(body_index,(1,2,3),(4,5,6)).to_wire()}


def _describe(connection: Connection):
    return connection.execute(connection.prepare("pose_stream_describe", {}))


def test_high_level_dynamic_publication_and_rejected_frame_does_not_advance_sequence(tmp_path):
    publisher = PoseStreamPublisher(max_payload_bytes=2048, shm_base=str(tmp_path))
    payload = struct.pack("<7d", 0, 0, 0, 1, 0, 0, 0)
    try:
        publisher.commit_source("scene")
        publisher.publish(payload, frame_id=1,
            deformables=[{"name": "cloth", "positions_cm": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}],
            debug_meshes=[{"name": "contact", "rgba": [1, 0, 0, 1],
                "positions_cm": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "triangles": [[0, 1, 2]]}])
        assert publisher.sequence == 1
        with pytest.raises(ValueError, match="budget"):
            publisher.publish(payload, frame_id=2, deformables=[{"name": "huge",
                "positions_cm": [[0, 0, 0]] * 200}])
        assert publisher.sequence == 1
        with pytest.raises(ValueError, match="packed visualization or dynamic arrays"):
            publisher.publish(payload, frame_id=2, visualization={}, deformables=[])
    finally:
        publisher.close()


def test_network_describe_publish_and_reconnect_identity(tmp_path):
    zmq = pytest.importorskip("zmq")
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    try:
        first_identity = publisher.commit_source("scene-a")
        assert first_identity["schema_version"] == 2
        connection = Connection(publisher.service.command_uri, data="network")
        connection.connect(); ticket = connection.prepare("pose_stream_describe", {})
        described = connection.execute(ticket)
        assert connection.execute(ticket) == described
        assert described["stream"] == first_identity
        delivery = next(item for item in described["deliveries"] if item["kind"] == "zmq")
        context = zmq.Context(); subscriber = context.socket(zmq.SUB)
        subscriber.setsockopt(zmq.LINGER, 0); subscriber.setsockopt(zmq.SUBSCRIBE, delivery["topic"])
        subscriber.connect(delivery["endpoint"]); time.sleep(0.05)
        publisher.publish(struct.pack("<7d", 1,2,3,1,0,0,0), frame_id=7)
        topic, encoded = subscriber.recv_multipart(flags=0)
        assert topic == delivery["topic"] and decode_pose_frame(encoded)["frame_id"] == 7
        connection.close(); subscriber.close(); context.term()

        successor = Connection(publisher.service.command_uri, data="network")
        successor.connect(); assert _describe(successor)["stream"] == first_identity
        assert publisher.commit_source("scene-a") == first_identity
        replaced = publisher.commit_source("scene-b")
        assert replaced["stream_id"] == first_identity["stream_id"]
        assert replaced["stream_generation"] == first_identity["stream_generation"] + 1
        successor.close()
    finally: publisher.close()


def test_independently_proven_shm_describe_and_read(tmp_path):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    try:
        publisher.commit_source("scene")
        connection = Connection(publisher.service.command_uri, data="shm")
        connection.connect(); assert connection.selected_data == "shm"
        described = _describe(connection)
        delivery = next(item for item in described["deliveries"] if item["kind"] == "shm_latest")
        descriptor = dict(delivery); descriptor.pop("kind"); descriptor.pop("layout_version")
        capacity = descriptor.pop("max_payload_bytes"); descriptor["byte_length"] = 48 + capacity
        live = connection._selected_shm_access().open_live_object(descriptor)
        reader = LockedLatestFrameReader(live, capacity)
        publisher.publish(struct.pack("<7d", 4,5,6,1,0,0,0), frame_id=9, source_time=0.5)
        deadline = time.monotonic() + 2; encoded = None
        while encoded is None and time.monotonic() < deadline:
            encoded = reader.read_latest(); time.sleep(0.001)
        assert decode_pose_frame(encoded, expected_payload_bytes=56)["source_time"] == 0.5
        reader.close(); live.close(); connection.close()
    finally: publisher.close()


def test_describe_requires_local_source_commit(tmp_path):
    publisher = PoseStreamPublisher(max_payload_bytes=4096, shm_base=str(tmp_path))
    try:
        connection = Connection(publisher.service.command_uri, data="network")
        connection.connect()
        with pytest.raises(Exception, match="not committed"):
            _describe(connection)
        connection.close()
    finally: publisher.close()


def test_interaction_pending_exact_retry_and_post_step_receipt(tmp_path):
    publisher,_,handler=_interaction_publisher(tmp_path)
    try:
        grant=publisher.issue_interaction_grant("viewer-a")
        connection=Connection(publisher.service.command_uri,data="network"); connection.connect()
        ticket=connection.prepare("interaction_submit",_interaction_body(grant))
        assert isinstance(connection.execute(ticket),PendingResult)
        assert isinstance(connection.execute(ticket),PendingResult)
        assert publisher.before_authoritative_step()==1 and len(handler.batches)==1
        publisher.after_authoritative_step(InteractionAppliedFrame(9,7,1.25))
        deadline=time.monotonic()+2; result=connection.execute(ticket)
        while isinstance(result,PendingResult) and time.monotonic()<deadline:
            time.sleep(.01); result=connection.execute(ticket)
        assert result == {"status":"applied","frame_id":9,"clock_epoch":7,
                          "has_source_time":True,"source_time":1.25}
        assert len(handler.batches)==1 and handler.finished==["cleanup"]
        connection.close()
    finally: publisher.close()


def test_concurrent_grants_revoke_independently_and_retire_on_epoch(tmp_path):
    publisher,_,_=_interaction_publisher(tmp_path)
    try:
        first=publisher.issue_interaction_grant("viewer-a"); second=publisher.issue_interaction_grant("viewer-b")
        assert publisher.revoke_interaction_grant(first.grant_token) is True
        publisher._queue_interaction(_interaction_body(second),("session",2))
        with pytest.raises(RuntimeError,match="invalid"):
            publisher._queue_interaction(_interaction_body(first),("session",1))
        publisher.publish(struct.pack("<7d",1,2,3,1,0,0,0),frame_id=2,clock_epoch=8,source_time=.2)
        assert publisher.before_authoritative_step() == 0
        with pytest.raises(RuntimeError,match="epoch"):
            publisher._queue_interaction(_interaction_body(second),("session",3))
    finally: publisher.close()


def test_interaction_missing_handler_expiry_target_and_bounds(tmp_path, monkeypatch):
    publisher,_,_=_interaction_publisher(tmp_path)
    try:
        grants=[publisher.issue_interaction_grant(f"viewer-{index}") for index in range(32)]
        with pytest.raises(RuntimeError,match="capacity"): publisher.issue_interaction_grant("overflow")
        for index in range(32): publisher._queue_interaction(_interaction_body(grants[index]),("s",index))
        with pytest.raises(RuntimeError,match="capacity"): publisher._queue_interaction(_interaction_body(grants[0]),("s",99))
        publisher.revoke_interaction_source()
        publisher.set_interaction_handler(None,None)
        with pytest.raises(RuntimeError,match="unsupported"):
            publisher._queue_interaction(_interaction_body(grants[0]),("s",100))
    finally: publisher.close()


def test_grant_ttl_is_bounded_and_target_validation_is_enforced(tmp_path):
    publisher,_,_=_interaction_publisher(tmp_path)
    try:
        with pytest.raises(ValueError,match="30"): publisher.issue_interaction_grant("viewer",31)
        grant=publisher.issue_interaction_grant("viewer",.001); time.sleep(.003)
        with pytest.raises(RuntimeError,match="expired"): publisher._queue_interaction(_interaction_body(grant),("s",1))
        grant=publisher.issue_interaction_grant("viewer")
        assert publisher._queue_interaction(_interaction_body(grant,9),("s",2)) is None
        completions=[]; publisher.service.complete_interaction=lambda *args: completions.append(args)
        assert publisher.before_authoritative_step() == 0
        assert completions == [(("s",2),None,"target_invalid")]
    finally: publisher.close()


def _completions(publisher):
    completions=[]; publisher.service.complete_interaction=lambda *args: completions.append(args)
    return completions


def _wait_terminal(connection, ticket):
    deadline=time.monotonic()+2; result=connection.execute(ticket)
    while isinstance(result,PendingResult) and time.monotonic()<deadline:
        time.sleep(.005); result=connection.execute(ticket)
    return result


def test_long_lived_session_ledger_is_bounded(tmp_path):
    publisher,_,handler=_interaction_publisher(tmp_path)
    try:
        connection=Connection(publisher.service.command_uri,data="network"); connection.connect()
        for _ in range(1100): _describe(connection)
        grant=publisher.issue_interaction_grant("viewer-a")
        for index in range(300):
            ticket=connection.prepare("interaction_submit",_interaction_body(grant))
            assert isinstance(connection.execute(ticket),PendingResult)
            publisher.before_authoritative_step(source_time=index*.01)
            publisher.after_authoritative_step(InteractionAppliedFrame(index+1,7,index*.01))
            assert _wait_terminal(connection,ticket)["frame_id"] == index+1
        ledger=publisher.service._ledgers[connection.metadata.session_id]
        assert len(ledger.entries) <= 256 and len(publisher._interaction_records) <= 256
        assert len(handler.batches) == 300
        connection.close()
    finally: publisher.close()


def test_expired_grants_do_not_hold_capacity(tmp_path):
    publisher,_,_=_interaction_publisher(tmp_path)
    try:
        for index in range(32): publisher.issue_interaction_grant(f"viewer-{index}",.001)
        time.sleep(.005)
        publisher.issue_interaction_grant("fresh")
        assert publisher.interaction_grant_count == 1
    finally: publisher.close()


def test_interaction_id_retry_applies_once(tmp_path):
    publisher,_,handler=_interaction_publisher(tmp_path)
    try:
        grant=publisher.issue_interaction_grant("viewer-a")
        connection=Connection(publisher.service.command_uri,data="network"); connection.connect()
        body=_interaction_body(grant)
        first=connection.prepare("interaction_submit",body); retry=connection.prepare("interaction_submit",body)
        assert isinstance(connection.execute(first),PendingResult)
        assert isinstance(connection.execute(retry),PendingResult)
        assert publisher.before_authoritative_step(source_time=.5)==1
        publisher.after_authoritative_step(InteractionAppliedFrame(3,7,.51))
        assert _wait_terminal(connection,first) == _wait_terminal(connection,retry)
        late=connection.prepare("interaction_submit",body)
        assert connection.execute(late)["frame_id"] == 3
        assert publisher.before_authoritative_step(source_time=.6)==0 and len(handler.batches)==1
        changed=dict(body); changed["wrench"]=dict(body["wrench"],force_n=[9.0,9.0,9.0])
        with pytest.raises(Exception,match="interaction_id"):
            connection.execute(connection.prepare("interaction_submit",changed))
        connection.close()
    finally: publisher.close()


def test_held_wrench_duration_channel_and_revoke(tmp_path):
    publisher,_,handler=_interaction_publisher(tmp_path)
    try:
        grant=publisher.issue_interaction_grant("viewer-a")
        held=InteractionWrench.hold(1,(1,0,0),duration_s=.05)
        publisher._queue_interaction({"grant":grant.to_wire(),"wrench":held.to_wire()},("s",1))
        counts=[]
        for index in range(10):
            counts.append(publisher.before_authoritative_step(source_time=1+index*.01))
            publisher.after_authoritative_step(InteractionAppliedFrame(index+1,7,1+index*.01))
        assert counts == [1,1,1,1,1,0,0,0,0,0] and publisher.interaction_hold_count == 0
        handler.batches.clear()
        drag=InteractionWrench.hold(1,(10,0,0),duration_s=5,channel="drag")
        publisher._queue_interaction({"grant":grant.to_wire(),"wrench":drag.to_wire()},("s",2))
        publisher.before_authoritative_step(source_time=2); publisher.after_authoritative_step(InteractionAppliedFrame(20,7,2))
        update=drag.renewed(force_n=(20,0,0))
        publisher._queue_interaction({"grant":grant.to_wire(),"wrench":update.to_wire()},("s",3))
        publisher.before_authoritative_step(source_time=2.01); publisher.after_authoritative_step(InteractionAppliedFrame(21,7,2.01))
        assert [[w.force_n[0] for _,w in batch] for batch in handler.batches] == [[10.0],[20.0]]
        assert publisher.interaction_hold_count == 1
        assert publisher.revoke_interaction_grant(grant.grant_token) is True
        assert publisher.interaction_hold_count == 0
        assert publisher.before_authoritative_step(source_time=2.02) == 0
    finally: publisher.close()


def test_release_ends_hold_and_abort_does_not_wedge(tmp_path):
    publisher,_,handler=_interaction_publisher(tmp_path)
    try:
        grant=publisher.issue_interaction_grant("viewer-a"); completions=_completions(publisher)
        drag=InteractionWrench.hold(1,(10,0,0),duration_s=5,channel="drag")
        publisher._queue_interaction({"grant":grant.to_wire(),"wrench":drag.to_wire()},("s",1))
        assert publisher.before_authoritative_step(source_time=0) == 1
        publisher.abort_authoritative_step()
        assert completions[-1] == (("s",1),None,"apply_failed")
        assert publisher.before_authoritative_step(source_time=.01) == 1
        publisher.after_authoritative_step(InteractionAppliedFrame(2,7,.01))
        release=InteractionWrench.release(1,"drag")
        publisher._queue_interaction({"grant":grant.to_wire(),"wrench":release.to_wire()},("s",2))
        assert publisher.before_authoritative_step(source_time=.02) == 1
        publisher.after_authoritative_step(InteractionAppliedFrame(3,7,.02))
        assert publisher.interaction_hold_count == 0
        assert publisher.before_authoritative_step(source_time=.03) == 0
        assert handler.finished == ["cleanup"]*3
    finally: publisher.close()


def test_session_retire_drops_unsettled_interactions(tmp_path):
    publisher,_,handler=_interaction_publisher(tmp_path)
    try:
        grant=publisher.issue_interaction_grant("viewer-a")
        publisher._queue_interaction(_interaction_body(grant),("gone",1))
        publisher._retire_interaction_session("gone")
        assert publisher.before_authoritative_step() == 0 and handler.batches == []
    finally: publisher.close()
