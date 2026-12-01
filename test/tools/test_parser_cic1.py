"""The parser's --cic1: the 100 GbE CIC1 stream's group and port."""

import _thread
import signal
import socket
import threading

import pytest

from rfmux.streamer import (CIC1_MULTICAST_GROUP, check_multicast_loopback,
                            loopback_multicast_sender)
from rfmux.tools import parser
from test.packet_helpers import readout_packet

pytestmark = pytest.mark.portable


def test_cic1_refuses_a_hostname(capsys):
    """Its packets come from the board's 100 GbE address, so a
    hostname's source filter would pass none of them."""
    with pytest.raises(SystemExit) as exit:
        parser.main("-H", "rfmux0033.local", "--cic1", "-t")
    assert exit.value.code == 2
    assert "--interface-ip" in capsys.readouterr().err


def test_cic1_reads_readout_packets_from_the_cic1_group(monkeypatch, capsys):
    if not check_multicast_loopback().ok:
        pytest.skip("multicast does not loop back on this host")
    # A free port rather than CIC1_STREAMER_PORT: a live stream is left alone
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(parser, "CIC1_STREAMER_PORT", port)

    done = threading.Event()

    def send():
        sender = loopback_multicast_sender()
        for seq in range(200):
            if done.wait(0.02):
                break
            sender.sendto(bytes(readout_packet(seq, fir_stage=0)),
                          (CIC1_MULTICAST_GROUP, port))
        sender.close()
        if not done.is_set():
            # Nothing ended the parser: end it, and the asserts say why
            _thread.interrupt_main(signal.SIGINT)

    previous = signal.getsignal(signal.SIGINT)
    thread = threading.Thread(target=send)
    thread.start()
    try:
        with pytest.raises(SystemExit):
            parser.main("--interface-ip", "127.0.0.1", "--cic1", "-t",
                        "-n", "1", "-c", "1", "--reorder-window", "1")
    finally:
        done.set()
        thread.join()
        signal.signal(signal.SIGINT, previous)

    out = capsys.readouterr().out
    assert "fir_stage=0 module=0" in out
