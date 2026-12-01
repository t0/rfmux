#!/usr/bin/env python3
"""
Firmware maintenance via netconsole

During boot, CRS boards broadcast FWREQ beacons. Ordinary (flash card) boot can
be interrupted by responding to these with FWRESP packets that redirect the
board's console to the network.  We can then drive U-Boot over that connection.

Subcommands:

  list [REF]           the firmware releases on GitHub (on branch, tag or
                       commit REF; default main), and what is fetched
  fetch RELEASE        download a firmware release's files (needs no --serial
                       or board)
  reflash-spi FILE|RELEASE
                       write a boot.bin to QSPI flash (sf erase / sf write)
  reflash-mmc IMAGE|RELEASE
                       write a disk image (raw, gzip or bzip2) to MMC (whole
                       card, including /home)

A RELEASE is [REF:]NAME, such as r1.7.0 or some_branch:r1.8.0, and is
taken from main when REF is omitted. It is fetched as by "fetch", which
keeps what it already downloaded if the sha256 still matches (offline, that
copy is used unchecked); an existing file of that name takes precedence.
reflash-spi refuses a release before r1.7.0, whose boot.bin bricks the
board.
  repl [COMMAND]       run one U-Boot command, or open an interactive console
  write-backplane-eeprom
                       program the crate backplane EEPROM behind each board's
                       slot with an IPMI FRU descriptor (a "--slot SERIAL=N"
                       mapping programs a whole crate in one run)
  read-backplane-eeprom
                       read back and decode the backplane FRU descriptor,
                       optionally verifying slot numbers against a mapping

The target board(s) are selected with --serial on the group (repeatable, or
"any"). --crate (repeatable) further restricts to boards that are within
a particular crate and can be paired with --serial any to target an entire
crate at once. Multiple boards are handled concurrently: each beaconing
board that matches gets its own worker thread. A targeted run exits once
every named serial is done; otherwise it listens until --timeout (default: never).

Every board ends up in the state named by --then (default: reset, i.e. the
board reboots). Subcommands may be chained in a single invocation; boards
reboot between stages, so each stage starts from a fresh U-Boot environment
and a fresh beacon:

    rfmux firmware --serial 0110 reflash-spi r1.7.0 reflash-mmc r1.7.0
"""

import bz2
import click
import codecs
import datetime
import fru
import functools
import gzip
import hashlib
import http.client
import json
import logging
import mimetypes
import os
import pathlib
import posixpath
import re
import select
import socket
import sys
import tempfile
import threading
import tqdm
import time
import urllib.error
import urllib.parse
import urllib.request
import xmodem
import zlib

from rfmux.paths import get_rfmux_data_dir


log = logging.getLogger(__name__)

DEFAULT_DISCOVERY_PORT = 9875
BUF_SIZE = 4096
PROMPT = "ZynqMP>"

# Firmware releases live in this repository under firmware/, the large files
# in Git LFS. For a public repository GitHub serves each file's LFS pointer
# (its sha256 and size) from raw.githubusercontent.com and its content from
# media.githubusercontent.com, so a release downloads and verifies with
# neither git nor git-lfs. GitHub's trees API lists the releases and their
# files in one request; raw.githubusercontent.com, which is not rate
# limited, gives each symlink's target and each LFS pointer. Each takes a
# branch, tag or commit as {ref}.
RAW_URL = "https://raw.githubusercontent.com/t0/rfmux/{ref}/firmware/{path}"
MEDIA_URL = "https://media.githubusercontent.com/media/t0/rfmux/{ref}/firmware/{path}"
TREE_URL = "https://api.github.com/repos/t0/rfmux/git/trees/{ref}:firmware?recursive=1"
DEFAULT_REF = "main"


def parse_release(arg: str) -> tuple[str, str]:
    """(ref, release) from [REF:]RELEASE; git forbids ':' in a ref name."""
    ref, _, release = arg.rpartition(":")
    return ref or DEFAULT_REF, release


def release_name(ref: str, release: str) -> str:
    """The [REF:]RELEASE that names release on ref."""
    return release if ref == DEFAULT_REF else f"{ref}:{release}"


def release_dir(ref: str, release: str) -> pathlib.Path:
    """Where a release is cached: under its [REF:]RELEASE name, so another
    ref's release never shares a directory with main's of the same name.
    A '/' in the ref is stored as '~', which git forbids in a ref name."""
    return (get_rfmux_data_dir() / "firmware"
            / release_name(ref, release).replace("/", "~"))


def fetched_releases() -> dict[tuple[str, str], set[str]]:
    """{(ref, release): its fetched files}, for every ref in the cache."""
    root = release_dir(DEFAULT_REF, "")
    if not root.is_dir():
        return {}
    return {parse_release(d.name.replace("~", "/")):
            {f.name for f in d.iterdir()
             if f.is_file() and not f.name.endswith(".part")}
            for d in root.iterdir() if d.is_dir()}


def _url(template: str, ref: str, path: str = "") -> str:
    return template.format(ref=urllib.parse.quote(ref, safe="/"), path=path)


class GitHubUnavailable(click.ClickException):
    """GitHub could not be asked: no connection, a timeout, a rate limit
    or a server error, as opposed to answering that a thing is not there."""


# What a request to GitHub raises when the network or GitHub fails it
NETWORK_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError,
                  http.client.HTTPException)


def firmware_tree(ref: str = DEFAULT_REF) -> dict:
    """{release: {name: (mode, path under firmware/)}} on ref, from one
    GitHub API request; GITHUB_TOKEN, when set, raises its rate limit."""

    request = urllib.request.Request(
        _url(TREE_URL, ref),
        headers={"Accept": "application/vnd.github+json"})
    if token := os.environ.get("GITHUB_TOKEN"):
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            tree = json.load(response)["tree"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise click.ClickException(
                f"GitHub has no {ref}:firmware/ (no such branch, tag or "
                "commit, or no firmware/ on it)") from error
        hint = (" (GITHUB_TOKEN raises the rate limit)"
                if error.code == 403 else "")
        raise GitHubUnavailable(
            f"GitHub: {error.code} {error.reason}{hint}") from error
    except NETWORK_ERRORS as error:
        raise GitHubUnavailable(
            f"cannot reach GitHub: {getattr(error, 'reason', error)}"
        ) from error
    releases: dict = {}
    for entry in tree:
        release, _, name = entry["path"].partition("/")
        if name and "/" not in name and entry["type"] == "blob":
            releases.setdefault(release, {})[name] = (entry["mode"],
                                                     entry["path"])
    return releases


def _resolve(path: str, mode: str, tree: dict, ref: str) -> str:
    """The path at the end of a chain of symlinks, read from raw URLs."""
    while mode == "120000": # symlink
        with urllib.request.urlopen(
                _url(RAW_URL, ref, path),
                timeout=60) as response:
            target = response.read().decode().strip()
        path = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
        release, _, name = path.partition("/")
        mode = tree.get(release, {}).get(name, ("100644", path))[0]

    return path


def _download(url: str, target: pathlib.Path, sha256: str, size: int) -> None:
    """Stream url to target, which appears only once its size and sha256
    match."""
    part = target.with_name(target.name + ".part")
    digest = hashlib.sha256()

    with urllib.request.urlopen(url, timeout=60) as response, \
            open(part, "wb") as f, \
            tqdm.tqdm(total=size, unit="B", unit_scale=True,
                      desc=target.name, file=sys.stderr, disable=None,
                      leave=False) as bar:
        for block in iter(lambda: response.read(1 << 20), b""):
            digest.update(block)
            f.write(block)
            bar.update(len(block))
    got = part.stat().st_size
    if got != size or digest.hexdigest() != sha256:
        part.unlink()
        raise click.ClickException(
            f"{url}: got {got} bytes with sha256 {digest.hexdigest()}, "
            f"expected {size} bytes with sha256 {sha256}")
    os.replace(part, target)


def fetch_release(release: str, dest: pathlib.Path, files=(),
                  tree: dict | None = None,
                  ref: str = DEFAULT_REF) -> list[pathlib.Path]:
    """Download a release's files on ref (all of them, or those named in
    files) into dest, each checked against its LFS pointer's sha256 and
    size. A file already there with that checksum is kept. Returns their
    paths."""

    LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\n"

    if tree is None:
        tree = firmware_tree(ref)
    if release not in tree:
        raise click.ClickException(
            f"no firmware release {release!r} on {ref}; known: "
            + ", ".join(sorted(tree)))
    available = tree[release]
    unknown = sorted(set(files) - set(available))
    if unknown:
        raise click.ClickException(
            f"{release} has no {', '.join(unknown)}; it has "
            + ", ".join(sorted(available)))
    dest.mkdir(parents=True, exist_ok=True)
    shown = release_name(ref, release)
    paths = []
    for name in files or sorted(available):
        path = _resolve(available[name][1], available[name][0], tree, ref)
        target = dest / name
        with urllib.request.urlopen(
                _url(RAW_URL, ref, path), timeout=60) as response:
            pointer = response.read()
        if not pointer.startswith(LFS_POINTER):
            target.write_bytes(pointer)         # a small file kept in git
            click.echo(f"{shown}/{name}: written ({len(pointer)} bytes)",
                       err=True)
        else:
            fields = dict(line.split(" ", 1)
                          for line in pointer.decode().splitlines())
            sha256 = fields["oid"].removeprefix("sha256:")
            size = int(fields["size"])
            have = False
            if target.is_file() and target.stat().st_size == size:
                with open(target, "rb") as f:
                    have = (hashlib.file_digest(f, "sha256").hexdigest()
                            == sha256)
            if have:
                click.echo(f"{shown}/{name}: already downloaded", err=True)
            else:
                click.echo(f"{shown}/{name}: downloading "
                           f"{size / 1e6:.1f} MB", err=True)
                _download(_url(MEDIA_URL, ref, path),
                          target, sha256, size)
        paths.append(target)
    click.echo(f"{shown}: {len(paths)} files in {dest}", err=True)
    return paths


def resolve_image(arg: str, names: tuple[str, ...]
                  ) -> tuple[pathlib.Path, str | None]:
    """The file to flash, and the release it came from: arg itself if it
    is a file; else the first of `names` that release [REF:]arg has,
    fetched into rfmux's data directory unless the copy there matches
    the sha256 upstream. If GitHub cannot be asked (see
    GitHubUnavailable), the cached copy is used unchecked."""
    if (path := pathlib.Path(arg)).is_file():
        return path, None
    ref, release = parse_release(arg)
    cache = release_dir(ref, release)
    try:
        tree = firmware_tree(ref)
        name = next((n for n in names if n in tree.get(release, {})),
                    names[0])
        (fetched,) = fetch_release(release, cache, files=[name], tree=tree,
                                   ref=ref)
    except (GitHubUnavailable, *NETWORK_ERRORS) as error:
        cached = next((cache / n for n in names if (cache / n).is_file()),
                      None)
        if cached is None:
            raise click.ClickException(
                f"cannot fetch {arg}: {error}") from error
        log.warning("%s; using %s, not checked against %s",
                    error, cached, ref)
        return cached, arg
    return fetched, arg


class UDPStream:
    """The UDP socket a board's netconsole is redirected to."""

    def __init__(self, crs_ip):
        # Discover which local address routes to the board (sends nothing).
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((crs_ip, 1))
            self.ourip = probe.getsockname()[0]

        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.s.bind((self.ourip, 0))

        self.ncport = self.s.getsockname()[1]

    def close(self):
        self.s.close()


class Timeout(Exception):
    """What a netconsole expect() waited for did not arrive in time."""


class Netconsole:
    """Expect on a board's netconsole: U-Boot's console as text over a
    connected UDP socket. Each read takes a whole datagram (a shorter one
    would truncate it), and a line ends in "\n" on every platform: U-Boot
    would take a "\r\n" as a second, empty line, which repeats some
    commands."""

    def __init__(self, sock: socket.socket, timeout: float = 10):
        self.sock = sock
        self.timeout = timeout
        self.logfile_read = None    # a file that is sent what is read
        self.before = ""            # the text ahead of the last match
        self.match = None           # the last match
        self._buffer = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def sendline(self, line: str = "") -> None:
        self.sock.send(f"{line}\n".encode())

    def expect(self, patterns, timeout: float | None = None) -> int:
        """The index of the pattern (a regex, or a list of them) whose
        match starts earliest in what the board sent; the match and the
        text ahead of it are consumed."""
        regexes = [re.compile(p) for p in
                   ([patterns] if isinstance(patterns, str) else patterns)]
        deadline = time.monotonic() + (self.timeout if timeout is None
                                       else timeout)
        while True:
            found = [(m.start(), i, m) for i, r in enumerate(regexes)
                     if (m := r.search(self._buffer))]
            if found:
                _, index, self.match = min(found, key=lambda f: f[:2])
                self.before = self._buffer[:self.match.start()]
                self._buffer = self._buffer[self.match.end():]
                return index
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Timeout(f"no {patterns!r} after "
                              f"{self._buffer[-200:]!r}")
            self.sock.settimeout(remaining)
            try:
                data = self.sock.recv(BUF_SIZE)
            except socket.timeout:
                continue
            text = self._decoder.decode(data)
            if self.logfile_read is not None:
                self.logfile_read.write(text)
            self._buffer += text

class TqdmLogHandler(logging.Handler):
    """Route log records through tqdm.write so they don't corrupt progress bars."""

    def emit(self, record):
        try:
            tqdm.tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)

class TqdmStdoutRedirect:
    """Redirects verbose output to tqdm write to not interrupt progress bars."""
    def __init__(self):
        self.buf = ""

    def write(self, data):
        self.buf += data
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            tqdm.tqdm.write(line.rstrip("\r"))

    def flush(self):
        pass

def send_xmodem(stream, child, serial, position, path):
    """Transfer a file to U-Boot's 'loadx' over xmodem on the raw socket."""

    child.sendline("loadx")

    def getc(size, timeout=1):
        # xmodem's control bytes each come in a datagram of their own; a
        # longer one is console text (loadx's banner), whose first bytes
        # xmodem counts as one bad read. Receiving the whole datagram is
        # what Windows needs: there a recv() shorter than it fails.
        stream.s.settimeout(timeout)
        try:
            return stream.s.recv(BUF_SIZE)[:size] or None
        except socket.timeout:
            return None

    def putc(data, timeout=1):
        return stream.s.send(data)

    modem = xmodem.XMODEM(getc, putc, mode="xmodem1k")  # 1024-byte packets

    # Transfers are long; show progress so users don't conclude the flash has
    # hung and power-cycle the board mid-write. In bytes, as the other bars
    # are; a packet is 1024 of them, the last padded.
    size = os.path.getsize(path)
    with open(path, "rb") as fh, \
            tqdm.tqdm(total=size, unit="B", unit_scale=True,
                      desc=f"[{serial}] xmodem",
                      position=position, leave=False) as bar:
        def progress(total, success, errors):
            bar.update(min(success * 1024, size) - bar.n)
        if not modem.send(fh, callback=progress):
            return False

    # Consume loadx's post-transfer banner. Its size (and the $filesize env
    # variable) reflect the transfer padded to a whole 1024-byte block, not
    # the true file size, so it isn't worth validating; the transcripts check
    # content instead, and splice in the exact size where it matters.
    child.expect(r"## Total Size")
    child.expect(PROMPT)
    return True


# ---------------------------------------------------------------------------
# Flash transcripts
#
# These are deliberately written out in full rather than factored through a
# shared script runner: there are only a couple of transcripts that matter,
# and keeping them distinct makes each independently editable without
# regressing the other.
# ---------------------------------------------------------------------------

def reflash_qspi(stream, child, serial, position, path, md5):
    """Write a boot.bin to QSPI flash, then reset. Returns True on success."""
    filesize = os.path.getsize(path)
    # Round the erase region up to a whole number of 128 KiB erase blocks.
    erase_size = hex(-(-filesize // 0x20000) * 0x20000)

    log.info("[%s] transferring %s (%d bytes) over xmodem", serial, path, filesize)
    if not send_xmodem(stream, child, serial, position, path):
        log.error("[%s] xmodem transfer failed", serial)
        return False

    # Use the exact size, not $filesize: loadx sets $filesize to the transfer
    # padded to a whole xmodem block, which would break the md5 comparison.
    child.sendline(f"md5sum $loadaddr {filesize:#x}")
    child.expect(md5, timeout=5)
    child.expect(PROMPT)
    log.info("[%s] md5 verified: %s", serial, md5)

    child.sendline("sf probe 0:0")
    child.expect("erase size 128 KiB")
    child.expect(PROMPT)

    child.sendline(f"sf erase 0x0 {erase_size}")
    child.expect("Erased: OK", timeout=30)
    child.expect(PROMPT)
    log.info("[%s] flash erased", serial)

    child.sendline(f"sf write $loadaddr 0x0 {filesize:#x}")
    child.expect("Written: OK", timeout=30)
    child.expect(PROMPT)
    log.info("[%s] flash written", serial)
    return True


def reflash_mmc(stream, child, serial, position, path, size, crc):
    """Write a compressed WIC image to MMC. Returns True on success.

    "size" and "crc" are the image's uncompressed byte count and CRC32,
    computed locally; gzwrite reports both on completion and we require them
    to match.

    The whole card is overwritten, including /home. (Preserving /home would
    mean divining the image's partition geometry somewhere; deliberately
    punted for now.)
    """
    filesize = os.path.getsize(path)

    # Probe the card before the (long) transfer; "mmc dev" re-initializes it
    # and only prints "is current device" on success. A missing or dead card
    # produces an error message and a bare prompt instead.
    child.sendline("mmc dev 0")
    if child.expect(["is current device", PROMPT], timeout=10) != 0:
        log.error("[%s] no usable MMC card detected: %s",
                  serial, child.before.strip())
        return False
    child.expect(PROMPT)
    log.info("[%s] MMC card detected", serial)

    log.info("[%s] transferring %s (%d bytes) over xmodem", serial, path, filesize)
    if not send_xmodem(stream, child, serial, position, path):
        log.error("[%s] xmodem transfer failed", serial)
        return False

    child.sendline(f"gzwrite mmc 0 $loadaddr {filesize:#x}")

    # gzwrite reports progress as "written/total" lines, which we relay to a
    # progress bar, and finishes with e.g. "1158281216 bytes, crc 0xa24d3d10",
    # which must match the local decompression pass so a short or corrupt
    # write can't pass silently. A failed gzwrite skips the completion line
    # and lands straight on the prompt. The timeout only needs to cover the
    # gap between progress reports, so a stalled write fails quickly.
    with tqdm.tqdm(total=size, unit="B", unit_scale=True,
                   desc=f"[{serial}] gzwrite",
                   position=position, leave=False) as bar:
        while True:
            matched = child.expect([r"(\d+)/\d+",
                                    r"(\d+) bytes, crc 0x([0-9a-fA-F]+)",
                                    PROMPT], timeout=60)
            if matched == 0:
                bar.update(max(0, int(child.match.group(1)) - bar.n))
            elif matched == 1:
                written = int(child.match.group(1))
                written_crc = int(child.match.group(2), 16)
                break
            else:
                log.error("[%s] gzwrite failed: %s",
                          serial, child.before.strip())
                return False
    child.expect(PROMPT)
    if (written, written_crc) != (size, crc):
        log.error("[%s] gzwrite mismatch: board reports %d bytes (crc %#010x), "
                  "expected %d bytes (crc %#010x)",
                  serial, written, written_crc, size, crc)
        return False
    log.info("[%s] image written to MMC: %d bytes, crc %#010x",
             serial, size, crc)
    return True


def repl(stream, child, serial, position, cmd=None):
    """Drive U-Boot over netconsole.

    With a command, run it once and return. Without one, relay
    stdin<->netconsole raw until the user presses Ctrl-]: the terminal is put
    in raw mode so keystrokes (including Ctrl-C, which U-Boot needs to
    interrupt autoboot) pass straight through to the board. Ctrl-] is the sole
    local escape (as in telnet); it is caught here before forwarding, so it
    exits even if the board is unresponsive.
    """

    # Ctrl-]
    ESCAPE = 0x1D

    # A bare LF (not already part of a CRLF) needing CRLF fixup on a raw terminal.
    CRLF = re.compile(rb"(?<!\r)\n")

    if cmd is not None:
        log.info("[%s] executing: %s", serial, cmd)
        child.sendline(cmd)
        child.expect(PROMPT, timeout=30)
        log.info("[%s] output:\n%s", serial, child.before.strip())
        return True

    if not sys.stdin.isatty():
        raise click.ClickException("interactive repl needs an interactive terminal")

    sys.stdout.write(f"\r\nInteractive netconsole to CRS {serial}: Ctrl-] exits\r\n")
    sys.stdout.flush()

    import termios
    import tty

    sock = stream.s
    sock.setblocking(False)
    stdin_fd = sys.stdin.fileno()
    old = termios.tcgetattr(stdin_fd)
    try:
        tty.setraw(stdin_fd)
        # Nudge U-Boot to reprint its prompt on the now-raw terminal.
        sock.send(b"\n")
        while True:
            readable, _, _ = select.select([stdin_fd, sock], [], [])
            if stdin_fd in readable:
                keys = os.read(stdin_fd, BUF_SIZE)
                if ESCAPE in keys:
                    keys = keys[:keys.index(ESCAPE)]
                    if keys:
                        sock.send(keys)
                    break
                sock.send(keys)
            if sock in readable:
                try:
                    data = sock.recv(BUF_SIZE)
                except BlockingIOError:
                    continue
                if not data:
                    break
                # Raw terminal: no ONLCR, and U-Boot emits bare LFs. Map LF to
                # CRLF (leaving any existing CR alone) so lines don't staircase.
                os.write(sys.stdout.fileno(), CRLF.sub(b"\r\n", data))
    finally:
        termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old)
        sys.stdout.write("\r\n--- netconsole closed ---\r\n")
        sys.stdout.flush()
    return True


# ---------------------------------------------------------------------------
# Backplane EEPROM
#
# Each crate slot carries its own EEPROM on the backplane, wired to the i2c0
# bus of whatever CRS board occupies it (the rest of the board's I2C tree
# hangs off i2c1). The EEPROM holds an IPMI FRU descriptor for the crate; the
# slot number is stored as a chassis-area custom field ("slot=N"), which is
# the only way a board can discover which slot it occupies.
# ---------------------------------------------------------------------------

# Minutes since this epoch is the FRU board-area manufacturing-date encoding.
FRU_EPOCH = datetime.datetime(1996, 1, 1, tzinfo=datetime.timezone.utc)

# Known backplane designs, selected with "--backplane".
BACKPLANES = {
    "4sbp": {
        "eeprom": {"address": 0x51, "size": 256}, # 24lc025t (2kbit)
        "chassis": {"type": 0x17}, # rack-mount chassis
        "board": {
            "manufacturer": "t0.technology",
            "product_name": "4-slot backplane",
            "part_number": "4SBP",
            "custom_fields": ["revision=2"],
        },
    },
}

# Known crate models, selected with "--crate-model".
CRATES = {
    "crc4": {
        "chassis": {"part_number": "CRC4"},
        "product": {
            "manufacturer": "t0.technology",
            "product_name": "CRS Crate",
            "part_number": "CRC4",
            "product_version": "1\0",
        },
    },
}

SLOT_FIELD = re.compile(r"slot=(\d+)$")
REVISION_FIELD = re.compile(r"revision=(.+)$")

def fru_text(ctx, param, value):
    """Append a nul byte to 1-character FRU strings.

    A 1-byte ASCII field encodes as type/length 0xc1, which is also the
    end-of-fields marker. U-boot will handle the trailing nul byte(s)
    in the field data.
    """
    if len(value) == 1:
        value = value + "\0"
    return value

# One line of "i2c md" output: a 16-bit offset, then hex byte pairs (the
# trailing ASCII column can't false-match: it is set off by two or more
# consecutive spaces, which the single-space byte separator won't cross).
HEXDUMP_LINE = re.compile(r"^([0-9A-Fa-f]{4}):((?: [0-9A-Fa-f]{2})+)", re.M)


def select_backplane_eeprom(child, serial, bus, chip):
    """Select the backplane I2C bus and confirm the EEPROM answers a probe."""

    child.sendline(f"i2c dev {bus}")
    child.expect(PROMPT)
    if "Failure" in child.before:
        log.error("[%s] cannot select I2C bus %d: %s",
                  serial, bus, child.before.strip())
        return False

    child.sendline("i2c probe")
    child.expect(PROMPT, timeout=30)
    found = re.search(r"Valid chip addresses:((?: [0-9A-Fa-f]{2})*)", child.before)
    chips = [int(c, 16) for c in found.group(1).split()] if found else []
    if chip not in chips:
        log.error("[%s] no EEPROM at %#04x on I2C bus %d (probe found: %s). "
                  "Is the board seated in a crate?",
                  serial, chip, bus,
                  ", ".join(f"{c:#04x}" for c in chips) or "nothing")
        return False
    return True


def write_backplane_eeprom(stream, child, serial, position, images, size,
                           bus, chip, alen):
    """Write a FRU image to the backplane EEPROM and verify it by readback.

    "images" maps each targeted board serial to its (path, md5, slot): the
    boards in a crate are programmed concurrently, each with its own slot.
    """
    path, md5, slot = images[serial]

    if not select_backplane_eeprom(child, serial, bus, chip):
        return False

    log.info("[%s] transferring slot-%d FRU image (%d bytes) over xmodem",
             serial, slot, size)
    if not send_xmodem(stream, child, serial, position, path):
        log.error("[%s] xmodem transfer failed", serial)
        return False

    # Use the exact size, not $filesize: loadx sets $filesize to the transfer
    # padded to a whole xmodem block.
    child.sendline(f"md5sum $loadaddr {size:#x}")
    child.expect(md5, timeout=5)
    child.expect(PROMPT)

    log.info("[%s] writing EEPROM at %#04x on I2C bus %d", serial, chip, bus)
    child.sendline(f"i2c write $loadaddr {chip:#x} 0.{alen} {size:#x}")
    child.expect(PROMPT, timeout=5)
    if "Error" in child.before:
        log.error("[%s] EEPROM write failed: %s", serial, child.before.strip())
        return False

    # Read back through the EEPROM (into scratch memory well past the image)
    # and require the md5 to match, so a write-protected or flaky part can't
    # pass silently.
    child.sendline(f"setexpr bpaddr $loadaddr + {2*size:#x}")
    child.expect(PROMPT)
    child.sendline(f"i2c read {chip:#x} 0.{alen} {size:#x} $bpaddr")
    child.expect(PROMPT, timeout=5)
    child.sendline(f"md5sum $bpaddr {size:#x}")
    if child.expect([md5, PROMPT], timeout=5) != 0:
        log.error("[%s] EEPROM readback mismatch: %s",
                  serial, child.before.strip())
        return False
    child.expect(PROMPT)
    log.info("[%s] EEPROM readback verified (md5 %s)", serial, md5)
    return True


def read_backplane_eeprom(stream, child, serial, position, size, bus, chip,
                          alen, expected):
    """Read the backplane EEPROM and decode its FRU descriptor.

    "expected" maps board serials to the slot number each EEPROM should
    claim; a board present in the map fails unless its EEPROM agrees.
    """
    if not select_backplane_eeprom(child, serial, bus, chip):
        return False

    child.sendline(f"i2c md {chip:#x} 0.{alen} {size:#x}")
    child.expect(PROMPT, timeout=5)
    blob = b"".join(bytes.fromhex(m.group(2).replace(" ", ""))
                    for m in HEXDUMP_LINE.finditer(child.before))
    if len(blob) != size:
        log.error("[%s] short EEPROM dump: expected %d bytes, parsed %d",
                  serial, size, len(blob))
        return False

    try:
        data = fru.load(blob=blob)
    except ValueError as e:
        log.error("[%s] EEPROM contents are not a valid FRU descriptor (%s)",
                  serial, e)
        return False

    slot = next((int(m.group(1))
                 for f in data.get("chassis", {}).get("custom_fields", [])
                 if (m := SLOT_FIELD.match(f))), None)
    if slot is None:
        log.warning('[%s] FRU descriptor has no "slot=N" chassis custom field',
                    serial)

    # Render the decoded FRU as indented text for the log.
    lines = []
    for area in ("chassis", "board", "product"):
        if area not in data:
            continue
        lines.append(f"  {area}:")
        for key, value in data[area].items():
            if key == "format_version" or value in ("", [], 0):
                continue
            if key == "mfg_date_time":
                value = (FRU_EPOCH + datetime.timedelta(minutes=value)
                         ).strftime("%Y-%m-%d %H:%M UTC")
            elif key == "custom_fields":
                value = ", ".join(value)
            lines.append(f"    {key}: {value}")
    log.info("[%s] backplane FRU (slot %s):\n%s",
             serial, slot if slot is not None else "unknown", "\n".join(lines))

    expect = expected.get(serial)
    if expect is not None:
        if slot != expect:
            log.error("[%s] slot mismatch: EEPROM says %s, expected %d",
                      serial, slot if slot is not None else "nothing", expect)
            return False
        log.info("[%s] slot %d verified", serial, slot)
    return True


def validate_boot_bin(data, path):
    """Sanity-check that data looks like a complete ZynqMP boot.bin."""

    def word(offset):
        if offset + 4 > len(data):
            raise click.ClickException(
                f"{path}: truncated (header read past EOF at {offset:#x})")
        return int.from_bytes(data[offset:offset + 4], "little")

    if word(0x20) != (ZYNQMP_WIDTH_DETECTION := 0xaa995566):
        raise click.ClickException(
            f"{path}: bad width detection word at 0x20: "
            f"{word(0x20):#010x} (expected {ZYNQMP_WIDTH_DETECTION:#010x})")

    if word(0x24) != (ZYNQMP_XLNX_ID := 0x584c4e58):
        raise click.ClickException(
            f"{path}: bad identification word at 0x24: "
            f"{word(0x24):#010x} (expected {ZYNQMP_XLNX_ID:#010x})")

    # There is no total-size field, but the boot header (0x98, bytes) points
    # at an image header table, which points at a chain of partition headers
    # whose payloads must all lie within the file - walk them to catch
    # truncation. Layout per U-Boot tools/zynqmpimage.h; offsets and lengths
    # are in 32-bit words.
    iht = word(0x98)
    part = word(iht + 0x08) * 4
    seen = set()
    while part and part not in seen:
        seen.add(part)
        end = (word(part + 0x20) + word(part + 0x08)) * 4
        if end > len(data):
            raise click.ClickException(
                f"{path}: truncated: partition (header at {part:#x}) ends at "
                f"{end:#x} but the file is only {len(data):#x} bytes")
        part = word(part + 0x0c) * 4


def parse_fwreq(data):
    """Parse an FWREQ datagram into (version, headers). Raise ValueError if bad."""
    text = data.decode("utf-8")
    head, _, _ = text.partition("\n\n")
    lines = head.split("\n")

    status = lines[0]
    if not status.startswith("FWREQ/"):
        raise ValueError(f"not an FWREQ message: {status!r}")
    version = int(status.split("/", 1)[1])

    headers = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        key, _, value = line.partition(":")
        headers[key.strip()] = value.strip().strip('"')

    return version, headers


def handle_board(crs_ip, crs_port, beacon_version, serial, action, position,
                 verbose, then, on_done):
    """Ack one board, run the requested action over netconsole, and log it.

    "action" is a callable taking (stream, child, serial, position) and
    returning bool. After a successful action, "then" names the board's
    terminal state: "reset" reboots it, "prompt" leaves it at U-Boot. Runs
    in its own thread, so it reports its outcome through "on_done" rather
    than raising.
    """
    try:
        stream = UDPStream(crs_ip)
        try:
            # Redirect the board's netconsole to our socket. The FWRESP goes
            # to the board's beacon source port; the console conversation then
            # flows over the connected socket.
            fwresp = (
                f"FWRESP/{beacon_version}\n"
                f"ncip:{stream.ourip}\n"
                f"ncinport:{stream.ncport}\n"
                f"ncoutport:{stream.ncport}\n\n"
            ).encode("utf-8")
            # Sent before connecting: BSD refuses sendto() to another
            # address on a connected UDP socket
            stream.s.sendto(fwresp, (crs_ip, crs_port))
            stream.s.connect((crs_ip, stream.ncport))

            child = Netconsole(stream.s)
            if verbose:
                # Everything the board sends (which echoes our input back)
                # lands on stdout. xmodem traffic bypasses the console and
                # stays out of the log.
                child.logfile_read = TqdmStdoutRedirect()

            # Wake U-Boot and land on a fresh prompt before the transcript.
            stream.s.settimeout(0.5)
            while True:
                try:
                    if not stream.s.recv(BUF_SIZE):
                        break
                except socket.timeout:
                    break
            child.sendline("")
            child.expect(PROMPT)

            ok = action(stream, child, serial, position)
            if ok and then == "reset":
                child.sendline("reset")
                child.expect("resetting", timeout=5)
        finally:
            stream.close()
    except Timeout as e:
        log.error("[%s] netconsole conversation failed: %s", serial, e)
        ok = False
    except Exception:
        log.exception("[%s] worker crashed", serial)
        ok = False

    on_done(serial, ok)
    log.info("[%s] %s", serial, "complete" if ok else "fwdiscover operation FAILED")


@click.group(chain=True)
@click.option("--serial", "serials", type=str, multiple=True,
              help='Board serial to act on (repeatable, or "any"); needed '
                   'by every subcommand but fetch.')
@click.option("--discovery-port", "-p", type=int, default=DEFAULT_DISCOVERY_PORT,
              help=f"UDP beacon port (default: {DEFAULT_DISCOVERY_PORT}).")
@click.option("--bind", "-b", type=str, default="0.0.0.0",
              help="Address to bind the beacon listener to.")
@click.option("--verbose", "-v", is_flag=True,
              help="Echo netconsole traffic to stdout.")
@click.option("--then", type=click.Choice(["reset", "prompt"]),
              default="reset", show_default=True,
              help="Board state after the final command: reboot, or sitting "
                   "at the U-Boot prompt. Chained commands always reboot in "
                   "between.")
@click.option("--crate", "crates", type=str, multiple=True, required=False,
              help='Crate serial number to restrict to (repeatable),')
@click.pass_context
def cli(ctx, serials, discovery_port, bind, verbose, then, crates):
    """Firmware maintenance for CRS boards over netconsole + xmodem.

    Commands may be chained in one invocation; each board reboots between
    commands and every command starts from a fresh beacon.

    \b
    Examples:
        rfmux firmware list
        rfmux firmware list some_branch
        rfmux firmware fetch r1.7.0
        rfmux firmware fetch some_branch:r1.8.0
        rfmux firmware --serial 0110 reflash-spi r1.7.0 reflash-mmc r1.7.0
        rfmux firmware --serial 0110 repl
        rfmux firmware --serial 0110 reflash-spi boot.bin
        rfmux firmware --serial 0110 reflash-spi boot.bin reflash-mmc t0-crs-image.wic.gz
        rfmux firmware --serial any  --crate 0123 reflash-spi boot.bin
        rfmux firmware --serial 0110 write-backplane-eeprom --backplane 4sbp --crate-model crc4 --chassis-serial-number 011 --board-serial-number 027 --slot 3
        rfmux firmware --serial any  write-backplane-eeprom --backplane 4sbp --crate-model crc4 --chassis-serial-number 011 --board-serial-number 027 --slot 0110=1 --slot 0111=2
        rfmux firmware --serial any  read-backplane-eeprom --backplane 4sbp --slot 0110=1 --slot 0111=2
        rfmux firmware discover
    """
    logging.basicConfig(
        format="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        level=logging.INFO,
        handlers=[TqdmLogHandler()]
    )
    # xmodem logs each board-echoed byte as an ERROR while waiting for the
    # handshake; those are benign retries (a real failure returns False and is
    # reported by our own logging).
    logging.getLogger("xmodem.XMODEM").setLevel(logging.CRITICAL)

    ctx.obj = dict(serials=serials, discovery_port=discovery_port,
                   bind=bind, verbose=verbose, then=then, crate=crates)


def board_serials(ctx) -> tuple:
    """The --serial values, which every board subcommand needs."""
    if not ctx.obj["serials"]:
        raise click.UsageError("--serial is required for board commands")
    return ctx.obj["serials"]


@cli.result_callback()
@click.pass_context
def run_actions(ctx, actions, **_):
    """Run the board actions collected from the chained subcommands (fetch
    adds none)."""
    actions = [a for a in actions if a is not None]
    if not actions:
        return
    board_serials(ctx)
    run(ctx.obj, actions)

@cli.command(name="discover")
@click.pass_context
def discover(ctx):
    import curses

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((ctx.obj["bind"], ctx.obj["discovery_port"]))
    with sock:
        try:
            curses.wrapper(_discover_loop, sock)
        except KeyboardInterrupt:
            pass

def _discover_loop(stdscr, sock):
    import curses

    curses.curs_set(0)
    stdscr.nodelay(True)
    boards = {}
    # How long a key waits to be seen when no beacon arrives
    sock.settimeout(0.1)
    while stdscr.getch() not in (ord("q"), 27):
        try:
            data, (ip, _) = sock.recvfrom(BUF_SIZE)
        except socket.timeout:
            continue
        try:
            _, headers = parse_fwreq(data)
            key = headers.get("Serial", ip)
            boards[key] = (ip, headers, boards.get(key, (0, 0, time.time()))[2], time.time())
        except (ValueError, UnicodeDecodeError):
            pass
        now = time.time()
        h, w = stdscr.getmaxyx()
        stdscr.erase()
        stdscr.addnstr(0, 0, f"CRS Discovery", w-1, curses.A_NORMAL)
        stdscr.addnstr(1, 0,
            f"{'serial':<8} {'bootloader':<10} {'ip':<15} {'first seen':<17} {'last seen':<17} "
            f"{'revision':<8} {'crate':<7} {'slot':<7} bootloader date".ljust(w-1),
            w-1, curses.A_REVERSE
        )
        seen = lambda x: f"{time.strftime('%H:%M:%S', time.localtime(x))} ({now-x:.0f}s)"
        for y, (s, (ip, hd, f, t)) in enumerate(sorted(boards.items())[:h-2], 2):
            stdscr.addnstr(y, 0,
                f"{s:<8} {hd.get('Bootloader', '-'):<10} {ip:<15} {seen(f):<17} {seen(t):<17} "
                f"{hd.get('Revision', '-'):<8} {hd.get('Crate Serial', '-'):<7} "
                f"{hd.get('Crate Slot', hd.get('Backplane Slot', '-')):<7} {hd.get('Bootloader Date', '-')}",
                w-1, curses.A_DIM if now-t > 10 else 0
            )
        stdscr.refresh()

# In a chain, list goes last: an argument after it is taken as its REF.
@cli.command(name="list")
@click.argument("ref", default=DEFAULT_REF)
def list_cmd(ref):
    """List the firmware releases on GitHub and which are fetched.

    REF is the branch, tag or commit whose firmware/ is listed (default:
    main). Another ref's releases are named REF:RELEASE, which is how fetch
    and the reflash commands take them.

    "fetched" means its files are in rfmux's data directory ("partly
    fetched" when only some are); fetch and the reflash commands check a
    file's sha256 before using it. Every release fetched earlier is listed
    too, from whichever ref, and so is what is local when GitHub cannot be
    reached.
    """
    try:
        remote = firmware_tree(ref)
    except click.ClickException as error:
        click.echo(f"Listing local releases only: {error.message}", err=True)
        remote = {}
    local = fetched_releases()
    releases = sorted({(ref, r) for r in remote} | local.keys(),
                      key=lambda k: (k[0] != ref, k[0],
                                     [int(n) for n in re.findall(r"\d+", k[1])]))
    for key in releases:
        have = local.get(key, set())
        where = release_dir(*key)
        if not have:
            status = "-"
        elif key[1] in remote and key[0] == ref \
                and not set(remote[key[1]]) <= have:
            status = f"partly fetched  ({where})"
        else:
            status = f"fetched  ({where})"
        # Only the listed ref was asked of GitHub.
        gone = ("  (not on GitHub)"
                if remote and key[0] == ref and key[1] not in remote else "")
        click.echo(f"{release_name(*key)}{gone}  {status}")
    if not releases:
        click.echo("No firmware releases found.", err=True)


# In a chained group a subcommand's options precede its arguments:
# rfmux firmware fetch --file boot.bin r1.7.0
@cli.command(name="fetch")
@click.argument("release")
@click.option("--file", "files", multiple=True, metavar="NAME",
              help="Fetch only this file (repeatable).")
@click.option("--dest", type=click.Path(file_okay=False,
                                        path_type=pathlib.Path),
              help="Directory to write to (default: firmware/RELEASE in "
                   "rfmux's data directory, or firmware/REF:RELEASE).")
def fetch_cmd(release, files, dest):
    """Download a firmware release's files and print their paths ("list"
    shows the releases).

    RELEASE is [REF:]NAME: r1.7.0 is main's, some_branch:r1.8.0 is that
    branch's (a tag or commit serves as REF too).

    Each is checked against the sha256 in its Git LFS pointer, and one
    already downloaded is not fetched again. Needs neither git, git-lfs nor
    --serial.
    """
    ref, release = parse_release(release)
    dest = dest or release_dir(ref, release)
    for path in fetch_release(release, dest, files, ref=ref):
        click.echo(path)


@cli.command(name="reflash-spi")
@click.argument("file", metavar="FILE|RELEASE")
@click.pass_context
def reflash_spi_cmd(ctx, file):
    """Write a boot.bin to QSPI flash.

    FILE|RELEASE is a boot.bin, or a release ([REF:]r1.7.0 or later) whose
    boot.bin is fetched, or taken from what fetch already downloaded if
    its sha256 still matches the release's.
    """
    # A release before r1.7.0 has the older layout's boot.bin.
    # A release candidate (r1.6.2rc2) is gated as its release.
    match = re.match(r"r(\d+)\.(\d+)\.(\d+)", parse_release(file)[1])
    if (match and not pathlib.Path(file).is_file()
            and tuple(map(int, match.groups())) < (1, 7, 0)):
        raise click.ClickException(
            f"{file}'s boot.bin predates r1.7.0's firmware layout: writing "
            "it with reflash-spi will require hardware recovery")
    path, release = resolve_image(file, ("boot.bin",))
    data = path.read_bytes()
    validate_boot_bin(data, path)
    file_md5 = hashlib.md5(data).hexdigest()   # checked against the board's
    log.info("QSPI reflash: %s%s (%d bytes, MD5 %s)",
             f"release {release} " if release else "", path, len(data),
             file_md5)
    return functools.partial(reflash_qspi, path=str(path), md5=file_md5)


@cli.command(name="reflash-mmc")
@click.argument("image", metavar="IMAGE|RELEASE")
@click.pass_context
def reflash_mmc_cmd(ctx, image):
    """Write a disk image to MMC (whole card, including /home).

    IMAGE|RELEASE is a disk image, or a [REF:]release whose rootfs.wic.gz (before
    r1.7.0, rootfs.ext4.bz2) is fetched, or taken from what fetch already
    downloaded if its sha256 still matches the release's. An image may be
    gzip-compressed (*.wic.gz), bzip2-compressed (*.ext4.bz2) or raw; any
    but gzip is recompressed into a temporary gzip file first, since the
    board-side write is U-Boot's gzwrite (and the transfer is far slower
    per byte than gzip is).
    """
    path, release = resolve_image(image,
                                  ("rootfs.wic.gz", "rootfs.ext4.bz2"))

    # The compression, from the file name: gzip, bzip2, or None for raw.
    encoding = mimetypes.guess_type(path)[1]
    if encoding not in ("gzip", "bzip2", None):
        raise click.ClickException(
            f"{path}: {encoding} is not supported (gzip, bzip2 or raw)")

    # Both branches read the whole image once, ending with a known-good gzip
    # plus the uncompressed size and CRC32 that the transcript checks against
    # gzwrite's completion report.
    size, crc = 0, 0
    tmp = None
    if encoding == "gzip":
        # Decompressing verifies the trailing CRC32/length record, which a
        # truncated download would fail.
        try:
            with gzip.open(path, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    size += len(chunk)
                    crc = zlib.crc32(chunk, crc)
        except (OSError, EOFError, zlib.error):
            raise click.ClickException(
                f"{path}: corrupt or truncated gzip file.")
    else:
        # xmodem needs the compressed size up front, so compress into a
        # temporary file (honouring TMPDIR) rather than streaming.
        tmp = tempfile.NamedTemporaryFile(
            prefix=f"{path.stem}-", suffix=".gz", delete=False)
        try:
            # The bar follows the file as stored, compressed or not.
            with open(path, "rb") as raw, \
                    (bz2.open(raw) if encoding == "bzip2" else raw) as src, \
                    gzip.open(tmp, "wb", compresslevel=6) as dst, \
                    tqdm.tqdm(total=path.stat().st_size, unit="B",
                              unit_scale=True, desc=f"gzip {path.name}") as bar:
                while chunk := src.read(1 << 20):
                    size += len(chunk)
                    crc = zlib.crc32(chunk, crc)
                    dst.write(chunk)
                    bar.update(raw.tell() - bar.n)
            tmp.close()
        except BaseException:
            os.unlink(tmp.name)
            raise
        path = pathlib.Path(tmp.name)
        log.info("Compressed to %s (%d -> %d bytes)",
                 path, size, path.stat().st_size)

    log.info("MMC reflash: %s%s (%d bytes uncompressed, crc %#010x)",
             f"release {release} " if release else "", path, size, crc)
    if tmp is not None:
        # The action runs from the group's result callback, so tie the
        # temporary file's lifetime to the root context, not this callback.
        ctx.find_root().call_on_close(functools.partial(os.unlink, tmp.name))
    return functools.partial(reflash_mmc, path=str(path), size=size, crc=crc)


@cli.command(name="repl")
@click.argument("command", required=False, default=None)
@click.pass_context
def repl_cmd(ctx, command):
    """Drive U-Boot over netconsole.

    With COMMAND, run it once. Without one, drop into an interactive console
    (press Ctrl-] to exit); this requires exactly one specific --serial, and
    always ends at the U-Boot prompt regardless of --then - the session is
    setup for a human, who can reset the board themselves.
    """
    serials = board_serials(ctx)
    if command is None and sys.platform == "win32":
        raise click.UsageError(
            "the interactive repl needs a POSIX terminal; on Windows, give "
            "repl a COMMAND to run")
    if command is None and (serials == ("any",) or len(set(serials)) != 1):
        raise click.UsageError(
            "interactive repl needs exactly one specific --serial")
    action = functools.partial(repl, cmd=command)
    if command is None:
        action.then = "prompt"
    return action


def parse_slot_map(slots, serials):
    """Parse --slot occurrences into a {serial: slot} mapping.

    Two forms: a single bare "N" (which needs exactly one specific --serial
    to attach to) or repeated "SERIAL=N" mappings for programming a whole
    crate in one run.
    """
    def slot_number(text):
        try:
            return int(text)
        except ValueError:
            raise click.UsageError(f"slot number {text!r} is not an integer")

    bare = [s for s in slots if "=" not in s]
    if bare and len(bare) != len(slots):
        raise click.UsageError(
            '--slot forms cannot be mixed: use a single bare "N" or '
            'repeated "SERIAL=N"')

    if bare:
        if len(bare) != 1:
            raise click.UsageError(
                "only one bare --slot N is meaningful; use --slot SERIAL=N "
                "to address several boards")
        if serials == ("any",) or len(set(serials)) != 1:
            raise click.UsageError(
                'a bare "--slot N" needs exactly one specific --serial; use '
                '"--slot SERIAL=N" to address a full crate')
        return {serials[0]: slot_number(bare[0])}

    mapping = {}
    for item in slots:
        serial, _, slot = item.partition("=")
        if not serial or serial == "any":
            raise click.UsageError(f"--slot {item}: missing board serial")
        if serial in mapping:
            raise click.UsageError(
                f"--slot {item}: serial {serial} is mapped more than once")
        mapping[serial] = slot_number(slot)

    claimants = {}
    for serial, slot in mapping.items():
        claimants.setdefault(slot, []).append(serial)
    duplicates = {slot: sers for slot, sers in claimants.items()
                  if len(sers) > 1}
    if duplicates:
        raise click.UsageError(
            "each slot may be mapped to only one serial: " + "; ".join(
                f"slot {slot} claimed by {', '.join(sers)}"
                for slot, sers in sorted(duplicates.items())))
    return mapping


def reconcile_slot_serials(opts, mapping):
    """Make a slot map the run's target list, or check it matches --serial.

    "--serial any" with a SERIAL=N map means "target exactly the mapped
    boards" (which also lets the run terminate once they're all done); an
    explicit --serial list must name exactly the mapped boards.
    """
    if opts["serials"] == ("any",):
        opts["serials"] = tuple(sorted(mapping))
    elif set(opts["serials"]) != set(mapping):
        raise click.UsageError(
            "--slot SERIAL=N mappings must cover exactly the boards named "
            "with --serial (or use --serial any to target the mapped boards)")


backplane_option = click.option(
    "--backplane", type=click.Choice(sorted(BACKPLANES)), required=True,
    help="Backplane design. Pins every FRU field and the EEPROM geometry "
         "that are properties of the design, so EEPROM contents stay "
         "consistent across crates.")


@cli.command(name="write-backplane-eeprom")
@backplane_option
@click.option("--slot", "slots", multiple=True, required=True,
              metavar="[SERIAL=]N",
              help='Crate slot number, stored as the "slot=N" chassis-area '
                   "custom field. Each slot's EEPROM is the sole record of "
                   "its position, so this is how boards learn their slot. "
                   "Give a bare N with a single --serial, or repeat "
                   "SERIAL=N to program a whole crate in one run.")
@click.option("--crate-model", type=click.Choice(sorted(CRATES)), required=True,
              help="Crate model. Pins the crate model, product name and "
                   "revision FRU fields.")
@click.option("--chassis-serial-number", required=True, callback=fru_text,
              help="Serial number of the crate being commissioned "
                   "(3 digits, e.g. 011).")
@click.option("--board-serial-number", required=True, callback=fru_text,
              help="Serial number of the backplane PCB (3 digits, e.g. 027).")
@click.pass_context
def write_backplane_eeprom_cmd(ctx, backplane, crate_model, slots,
                               chassis_serial_number, board_serial_number):
    """Commission crate backplane EEPROM(s) with IPMI FRU descriptors.

    The design-dependent FRU content (manufacturer, part numbers, EEPROM
    geometry) comes from the named --backplane, and the crate (manufacturer,
    model, product name, revision) from --crate-model. Only per-crate data
    (slot mapping and serial numbers) is given here. Each written image is
    read back and verified before the board reports success.

    With a repeated "--slot SERIAL=N" mapping, every mapped board is
    programmed in a single run (one crate power-cycle), each receiving the
    shared fields plus its own slot.
    """
    mapping = parse_slot_map(slots, board_serials(ctx))
    reconcile_slot_serials(ctx.obj, mapping)

    design = BACKPLANES[backplane]
    crate_model = CRATES[crate_model]
    eeprom_size = design["eeprom"]["size"]
    mfg_date_time = int(
        (datetime.datetime.now(datetime.timezone.utc) - FRU_EPOCH)
        .total_seconds() // 60)

    def build_image(slot):
        data = {
            "common": {"format_version": 1, "size": eeprom_size},
            "chassis": dict(design["chassis"], **crate_model["chassis"],
                            serial_number=chassis_serial_number,
                            custom_fields=[f"slot={slot}"]),
            "board": dict(design["board"],
                          serial_number=board_serial_number,
                          mfg_date_time=mfg_date_time),
            "product": dict(crate_model["product"],
                            serial_number=chassis_serial_number),
        }
        try:
            return fru.dump(data)
        except ValueError as e:
            raise click.ClickException(f"cannot encode FRU image: {e}")

    alen = 1 if eeprom_size <= 256 else 2
    # The action runs from the group's result callback, so tie the image
    # files' lifetime to the root context, not this callback.
    tmpdir = tempfile.TemporaryDirectory(prefix="backplane-fru-")
    ctx.find_root().call_on_close(tmpdir.cleanup)
    images = {}
    for serial, slot in sorted(mapping.items()):
        blob = build_image(slot)
        path = os.path.join(tmpdir.name, f"{serial}.bin")
        with open(path, "wb") as fh:
            fh.write(blob)
        images[serial] = (path, hashlib.md5(blob).hexdigest(), slot)
        log.info("Backplane EEPROM write: %s -> slot %d (md5 %s)",
                 serial, slot, images[serial][1])
    # The backplane hangs off the CRS board's I2C0 - board wiring, not a
    # design parameter.
    return functools.partial(write_backplane_eeprom, images=images,
                             size=eeprom_size, bus=0,
                             chip=design["eeprom"]["address"], alen=alen)


@cli.command(name="read-backplane-eeprom")
@backplane_option
@click.option("--slot", "slots", multiple=True, metavar="[SERIAL=]N",
              help="Expected slot number: the board fails unless its EEPROM "
                   "agrees. Give a bare N with a single --serial, or repeat "
                   "SERIAL=N to verify a whole crate in one run.")
@click.pass_context
def read_backplane_eeprom_cmd(ctx, backplane, slots):
    """Read and decode the backplane EEPROM's IPMI FRU descriptor.

    Reports the decoded FRU areas, including the crate slot number carried
    in the "slot=N" chassis-area custom field. With --slot, also verifies
    the stored slot number(s) against the expected value(s) - the readback
    counterpart to a whole-crate write-backplane-eeprom run.
    """
    expected = {}
    if slots:
        expected = parse_slot_map(slots, board_serials(ctx))
        reconcile_slot_serials(ctx.obj, expected)
    design = BACKPLANES[backplane]
    eeprom_size = design["eeprom"]["size"]
    alen = 1 if eeprom_size <= 256 else 2
    return functools.partial(read_backplane_eeprom, size=eeprom_size,
                             bus=0, chip=design["eeprom"]["address"],
                             alen=alen, expected=expected)


def run(opts, actions):
    """Listen for beacons and walk each matching board through "actions".

    Each board runs the actions in order, rebooting in between: a completed
    stage ends in a reset, the board beacons again on its next pass through
    U-Boot, and the following stage picks it up from a fresh environment.
    The final stage instead ends in the state named by --then. A failed
    stage abandons that board's remaining stages.
    """
    serials = opts["serials"]
    crates = opts["crate"]
    serve_any = "any" in serials
    target_serials = set() if serve_any else set(serials)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.settimeout(1.0)
    sock.bind((opts["bind"], opts["discovery_port"]))

    if serve_any:
        log.info("Listening on port %d for any CRS board", opts["discovery_port"])
    else:
        log.info("Listening on port %d for boards: %s",
                 opts["discovery_port"], ", ".join(sorted(target_serials)))

    seen = set()        # serials we've already logged a beacon for
    threads = {}        # serial -> current/most recent worker Thread
    positions = {}      # serial -> stable tqdm progress-bar row
    progress = {}       # serial -> index of its next action
    failed = set()      # serials whose remaining actions were abandoned

    def on_done(serial, ok):
        if ok:
            progress[serial] += 1
        else:
            failed.add(serial)

    def finished(serial):
        return serial in failed or progress.get(serial, 0) >= len(actions)

    while True:
        # If specific serials were named, we know we're done once every one
        # of them has run out of actions (or failed) and its worker has
        # finished. This is the normal exit for a targeted run; the beacon
        # listener otherwise runs forever.
        if (not serve_any
                and target_serials <= progress.keys()
                and all(finished(s) for s in target_serials)
                and not any(t.is_alive() for t in threads.values())):
            log.info("All requested boards done, exiting")
            break

        try:
            data, (ip, port) = sock.recvfrom(BUF_SIZE)
        except socket.timeout:
            continue

        try:
            version, headers = parse_fwreq(data)
        except (ValueError, UnicodeDecodeError) as e:
            log.warning("Ignoring malformed beacon from %s:%d: %s", ip, port, e)
            continue

        serial = headers.get("Serial")
        crate_serial = headers.get("Crate Serial")
        if serial not in seen:
            seen.add(serial)
            log.info("Found CRS board %s at %s:%d", serial, ip, port)

        if crates and crate_serial not in crates:
            continue
        if not serve_any and serial not in target_serials:
            continue
        if serial in threads and threads[serial].is_alive():
            continue
        if finished(serial):
            continue

        index = progress.setdefault(serial, 0)
        # Chained stages are separated by a reboot so each starts from a
        # fresh U-Boot environment; only the final stage honours --then. An
        # action carrying its own "then" (interactive repl) overrides both.
        then = opts["then"] if index == len(actions) - 1 else "reset"
        then = getattr(actions[index], "then", then)
        positions.setdefault(serial, len(positions))
        if len(actions) > 1:
            log.info("[%s] starting stage %d/%d", serial, index + 1, len(actions))
        thread = threading.Thread(
            target=handle_board,
            args=(ip, port, version, serial, actions[index],
                  positions[serial], opts["verbose"], then, on_done),
            name=f"board-{serial}",
            daemon=True,
        )
        threads[serial] = thread
        thread.start()

    sock.close()


if __name__ == "__main__":
    cli()
