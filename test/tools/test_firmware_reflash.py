"""rfmux firmware's netconsole, and reflash-mmc's transcript against a
U-Boot stand-in on a loopback UDP pair: the image the board writes is the
one given, and a write the board reports wrongly fails."""

import gzip
import random
import re
import socket
import threading
import types
import zlib

import pytest
import xmodem

from rfmux.tools import firmware

pytestmark = pytest.mark.portable

IMAGE = random.Random(0).randbytes(50_000)  # ~50 xmodem blocks
PROMPT = firmware.PROMPT + " "


@pytest.fixture
def pair():
    """(host, board): two UDP sockets connected to each other."""
    host, board = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                   for _ in range(2))
    with host, board:
        host.bind(("127.0.0.1", 0))
        board.bind(("127.0.0.1", 0))
        host.connect(board.getsockname())
        board.connect(host.getsockname())
        yield host, board


def test_expect_returns_the_earliest_match(pair):
    host, board = pair
    console = firmware.Netconsole(host)
    board.send(b"1/2\n2 bytes, crc 0x0\n")
    assert console.expect([r"bytes, crc", r"(\d+)/\d+"]) == 1
    assert (console.before, console.match.group(1)) == ("", "1")
    assert console.expect(r"bytes, crc") == 0
    assert console.before == "\n2 "


def test_expect_times_out_with_what_arrived(pair):
    host, board = pair
    console = firmware.Netconsole(host)
    board.send(b"Erased: FAIL")
    with pytest.raises(firmware.Timeout, match="Erased: FAIL"):
        console.expect("Erased: OK", timeout=0.2)


class Winsock:
    """A socket whose recv() fails on a datagram longer than it asks for,
    as Windows' does (WSAEMSGSIZE); Linux's truncates it."""

    def __init__(self, sock):
        self.sock = sock

    def recv(self, size):
        data = self.sock.recv(65536)
        if len(data) > size:
            raise OSError(10040, "a message sent on a datagram socket was "
                                 "larger than the buffer")
        return data

    def __getattr__(self, name):
        return getattr(self.sock, name)


class Board:
    """Enough of U-Boot for reflash_mmc: mmc dev, loadx, gzwrite."""

    def __init__(self, sock, crc_offset=0):
        self.sock, self.crc_offset = sock, crc_offset
        self.pending = b""
        self.written = None

    def getc(self, size, timeout=1):
        # xmodem reads a byte stream; the console arrives as datagrams
        self.sock.settimeout(timeout)
        while len(self.pending) < size:
            try:
                self.pending += self.sock.recv(firmware.BUF_SIZE)
            except socket.timeout:
                return None
        data, self.pending = self.pending[:size], self.pending[size:]
        return data

    def say(self, text):
        self.sock.send(text.encode())

    def run(self):
        loaded = b""
        while (line := self.readline()) is not None:
            if line == "":
                self.say(PROMPT)
            elif line == "mmc dev 0":
                self.say("mmc0(part 0) is current device\n" + PROMPT)
            elif line == "loadx":
                # loadx announces itself in a datagram of console text
                self.say("## Ready for binary (xmodem) download to "
                         "0x10000000 at 115200 bps...\n")
                received = []
                modem = xmodem.XMODEM(self.getc,
                                      lambda data, timeout=1: self.sock.send(data))
                modem.recv(types.SimpleNamespace(write=received.append),
                           crc_mode=True)
                loaded = b"".join(received)
                self.say(f"## Total Size      = {len(loaded):#x}\n" + PROMPT)
            elif m := re.fullmatch(r"gzwrite mmc 0 \$loadaddr (0x[0-9a-f]+)",
                                   line):
                gz = loaded[:int(m.group(1), 16)]
                self.written = zlib.decompressobj(wbits=31).decompress(gz)
                n = len(self.written)
                crc = zlib.crc32(self.written) + self.crc_offset
                self.say(f"{n // 2}/{n}\r{n}/{n}\n"
                         f"{n} bytes, crc {crc:#010x}\n" + PROMPT)
            elif line == "exit":
                return

    def readline(self):
        while b"\n" not in self.pending:
            self.sock.settimeout(10)
            try:
                self.pending += self.sock.recv(firmware.BUF_SIZE)
            except socket.timeout:
                return None
        line, self.pending = self.pending.split(b"\n", 1)
        return line.decode().strip()


@pytest.mark.parametrize("crc_offset, ok", [(0, True), (1, False)])
def test_reflash_mmc_writes_the_image(pair, tmp_path, crc_offset, ok):
    path = tmp_path / "rootfs.wic.gz"
    path.write_bytes(gzip.compress(IMAGE))
    host, board_sock = pair
    board = Board(board_sock, crc_offset)
    thread = threading.Thread(target=board.run, daemon=True)
    thread.start()

    host = Winsock(host)
    child = firmware.Netconsole(host)
    child.sendline("")
    child.expect(firmware.PROMPT)
    result = firmware.reflash_mmc(
        types.SimpleNamespace(s=host), child, "0001", 0, str(path),
        size=len(IMAGE), crc=zlib.crc32(IMAGE))
    child.sendline("exit")
    thread.join(10)

    assert (result, board.written) == (ok, IMAGE)


def test_a_line_ends_in_newline_alone(pair):
    """U-Boot takes the "\\n" of a "\\r\\n" as an empty line, which
    repeats the last command if it is repeatable."""
    host, board = pair
    firmware.Netconsole(host).sendline("mmc dev 0")
    assert board.recv(firmware.BUF_SIZE) == b"mmc dev 0\n"
