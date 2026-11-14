import pytest

from urlab_client.connection_endpoint import CommandEndpoint


@pytest.mark.parametrize(
    "uri, scheme, host, port, canonical, target",
    [
        ("tcp://render.example:5559", "tcp", "render.example", 5559,
         "tcp://render.example:5559", "render.example:5559"),
        ("grpc://127.0.0.1:50051", "grpc", "127.0.0.1", 50051,
         "grpc://127.0.0.1:50051", "127.0.0.1:50051"),
        ("tcp://[2001:db8::1]:5559", "tcp", "2001:db8::1", 5559,
         "tcp://[2001:db8::1]:5559", "[2001:db8::1]:5559"),
    ],
)
def test_parse_explicit_command_endpoints(uri, scheme, host, port, canonical, target):
    endpoint = CommandEndpoint.parse(uri)
    assert (endpoint.scheme, endpoint.host, endpoint.port) == (scheme, host, port)
    assert endpoint.canonical_uri == canonical
    assert endpoint.adapter_target == target


@pytest.mark.parametrize(
    "uri",
    [
        "render.example:5559", "grpc://render.example", "tcp://:5559",
        "tcp://render.example/", "tcp://render.example:5559/path",
        "tcp://render.example:5559?data=shm", "tcp://render.example:5559#x",
        "tcp://user@render.example:5559", "tcp://render.example:0",
        "tcp://render.example:65536", "tcp://0.0.0.0:5559", "grpc://[::]:50051",
        "tcp://*:5559", "shm://local:5559", "tcp://[::1]", "tcp://999.1.1.1:5",
        "tcp://host:1?", "tcp://host:1#", "tcp://ho st:1", "tcp://host\n:1",
    ],
)
def test_rejects_ambiguous_or_undialable_endpoints(uri):
    with pytest.raises(ValueError):
        CommandEndpoint.parse(uri)


@pytest.mark.parametrize(
    "uri, target",
    [
        ("dns:///127.0.0.1:50051", "dns:///127.0.0.1:50051"),
        ("ipv4:127.0.0.1:50051", "ipv4:127.0.0.1:50051"),
        ("unix:/tmp/urlab.sock", "unix:/tmp/urlab.sock"),
        ("grpc+dns:///render.example:50051", "dns:///render.example:50051"),
        ("grpc+unix:/tmp/urlab.sock", "unix:/tmp/urlab.sock"),
        ("xds:///render-service", "xds:///render-service"),
    ],
)
def test_parse_opaque_grpc_resolver_targets(uri, target):
    endpoint = CommandEndpoint.parse(uri)
    assert endpoint.scheme == "grpc"
    assert endpoint.adapter_target == target
    assert endpoint.canonical_uri == target
