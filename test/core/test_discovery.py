"""The board watcher, against a service advertised on loopback."""

import socket
import time
import uuid

import pytest
from zeroconf import ServiceInfo, Zeroconf

from rfmux.core import discovery

LOOPBACK = ["127.0.0.1"]
TTL_S = 2
BOARD = discovery.Board("0042", "rfmux0042.local", "127.0.0.1")


def _until(condition, timeout=15.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


@pytest.fixture
def service_type():
    """One per test: not the boards' own, as real ones may be near this
    machine, nor that of a test run going on beside this one."""
    return f"_rfmux-{uuid.uuid4().hex[:8]}._tcp.local."


@pytest.fixture
def board(service_type):
    """(zeroconf, service) advertising board 0042."""
    zc = Zeroconf(interfaces=LOOPBACK)
    info = ServiceInfo(service_type, f"crs-rfmux-0042.{service_type}", port=80,
                       addresses=[socket.inet_aton("127.0.0.1")],
                       server="rfmux0042.local.", host_ttl=TTL_S,
                       properties={"serial": "0042", "revision": "1"})
    zc.register_service(info)
    yield zc, info
    zc.close()


@pytest.fixture
def watcher(monkeypatch, service_type):
    monkeypatch.setattr(discovery, "RECHECK_S", 0.2)
    monkeypatch.setattr(discovery, "ANSWER_MS", 1000)
    w = discovery.Watcher(service_type, LOOPBACK)
    yield w
    w.close()


def test_a_board_is_listed_until_it_says_goodbye(board, watcher):
    zc, info = board
    assert _until(lambda: watcher.boards() == [BOARD])
    zc.unregister_service(info)
    assert _until(lambda: watcher.boards() == [])


def test_a_silent_board_is_dropped_and_an_answering_one_kept(board, watcher):
    zc, info = board
    assert _until(lambda: watcher.boards() == [BOARD])
    # Past the expiry of its records, a board that answers stays listed
    for _ in range(20 * (TTL_S + 1)):
        assert watcher.boards() == [BOARD]
        time.sleep(0.05)
    # Power loss: no goodbye, and no more answers
    zc.registry.async_remove(info)
    assert _until(lambda: watcher.boards() == [])


def test_no_network_is_an_empty_list(service_type):
    # Not an address of this machine
    w = discovery.Watcher(service_type, ["203.0.113.9"])
    try:
        assert w.boards(wait=0.3) == []
    finally:
        w.close()
