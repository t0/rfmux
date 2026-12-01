"""get_multicast_socket: the packets each kind of caller receives.

A mock CRS (a loopback hostname), a board (its hostname: source-specific),
and an interface alone (any source) each join differently. Every test uses
a free port, so a live stream on the real ports is left alone, and sends
with TTL 0, so nothing leaves this host.
"""

import socket
import sys

import psutil
import pytest

from rfmux.streamer import (MULTICAST_GROUP, check_multicast_loopback,
                            get_multicast_socket, loopback_multicast_sender)

pytestmark = pytest.mark.portable

GROUP, OTHER_GROUP = "239.192.0.4", "239.192.0.3"


@pytest.fixture
def port():
    if not check_multicast_loopback().ok:
        pytest.skip("multicast does not loop back on this host")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture
def sender():
    sock = loopback_multicast_sender()
    yield sock
    sock.close()


def received(sock, timeout=0.5):
    sock.settimeout(timeout)
    try:
        return sock.recv(64)
    except socket.timeout:
        return None


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "127.0.0.1:8080"])
def test_a_mock_hostname_receives_the_stream_group_on_loopback(port, sender, host):
    with get_multicast_socket(host, port=port) as sock:
        sender.sendto(b"mock", (MULTICAST_GROUP, port))
        assert received(sock) == b"mock"


def test_an_interface_alone_receives_from_any_source(port, sender):
    with get_multicast_socket(None, port=port, interface="127.0.0.1") as sock:
        sender.sendto(b"any", (MULTICAST_GROUP, port))
        assert received(sock) == b"any"


def test_a_board_hostname_receives_the_board(port):
    """The board stands in as an address of this host: the socket joins
    source-specific on the interface that reaches it."""
    board = next((a.address for addrs in psutil.net_if_addrs().values()
                  for a in addrs if a.family == socket.AF_INET
                  and not a.address.startswith("127.")), None)
    if board is None:
        pytest.skip("no non-loopback IPv4 address to stand in for a board")
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        tx.bind((board, 0))
        tx.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(board))
        tx.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0)
        tx.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        with get_multicast_socket(board, port=port) as sock:
            try:
                tx.sendto(b"board", (MULTICAST_GROUP, port))
            except OSError as error:
                pytest.skip(f"cannot multicast from {board}: {error}")
            assert received(sock) == b"board"
    finally:
        tx.close()


def test_a_socket_receives_the_group_it_is_given(port, sender):
    with get_multicast_socket("127.0.0.1", port=port, group=GROUP) as sock:
        sender.sendto(b"cic1", (GROUP, port))
        assert received(sock) == b"cic1"


@pytest.mark.skipif(sys.platform != "linux", reason="IP_MULTICAST_ALL is Linux's")
def test_a_group_joined_by_another_socket_on_the_port_stays_out(port, sender):
    """The 100 GbE channel stream shares the readout stream's port."""
    with get_multicast_socket("127.0.0.1", port=port, group=GROUP) as mine, \
         get_multicast_socket("127.0.0.1", port=port, group=OTHER_GROUP) as theirs:
        sender.sendto(b"channel", (OTHER_GROUP, port))
        assert received(theirs) == b"channel"
        assert received(mine, 0.2) is None


@pytest.mark.skipif(sys.platform != "linux", reason="IP_MULTICAST_ALL is Linux's")
def test_a_stream_on_another_interface_stays_out(port, sender):
    """Every board streams to one group: a receiver joined on one
    interface must not get the stream another receiver on this host
    joined on another interface (here, a mock's on loopback)."""
    nic = next((a.address for addrs in psutil.net_if_addrs().values()
                for a in addrs if a.family == socket.AF_INET
                and not a.address.startswith("127.")), None)
    if nic is None:
        pytest.skip("no non-loopback IPv4 address for a second interface")
    with get_multicast_socket(None, port=port, interface=nic) as mine, \
         get_multicast_socket("127.0.0.1", port=port) as mocks:
        sender.sendto(b"mock", (MULTICAST_GROUP, port))
        assert received(mocks) == b"mock"
        assert received(mine, 0.2) is None
