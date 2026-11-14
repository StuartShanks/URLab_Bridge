from __future__ import annotations

import threading

from urlab_client.errors import URLabRPCError
from urlab_client.render_client import OwnerLease


class _LeaseClient:
    def __init__(self, fail_after: int | None = None):
        self.renewals = 0
        self.fail_after = fail_after
        self.renewed = threading.Event()

    def renew_owner(self, owner, ttl_s=30.0):
        self.renewals += 1
        self.renewed.set()
        if self.fail_after is not None and self.renewals > self.fail_after:
            raise URLabRPCError("owner_invalid", "lease expired", op="render_owner_renew")
        return {"changed": True}

    def wait(self, value, *, wait_timeout_s=30.0):
        return value


def test_lease_renews_until_stopped():
    client = _LeaseClient()
    lease = OwnerLease(client, owner=object(), ttl_s=0.03)
    assert client.renewed.wait(1.0)
    lease.stop()
    count = client.renewals
    assert not lease.active
    assert lease.error is None
    assert client.renewals == count


def test_lease_ends_when_the_owner_is_no_longer_valid():
    client = _LeaseClient(fail_after=1)
    lease = OwnerLease(client, owner=object(), ttl_s=0.03)
    lease._thread.join(2.0)
    assert not lease.active
    assert isinstance(lease.error, URLabRPCError)
    assert client.renewals == 2
    lease.stop()
