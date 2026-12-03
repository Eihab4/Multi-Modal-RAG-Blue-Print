import socket

import pytest


def test_socket_connections_fail_in_tests() -> None:
    with pytest.raises(RuntimeError, match="network access in a test"):
        socket.create_connection(("127.0.0.1", 9))
