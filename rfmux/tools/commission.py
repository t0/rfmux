#!/usr/bin/env python3
"""
Commissioning steps for a new CRS board.

Pre-requisites:

- Linux
- Vivado (2026.2 recommended).

This step is intended to be performed ONCE, during commissioning, by
t0.technology or our contract manufacturer. In practice, nobody after that
should ever use this code.

Usage:

  uvx rfmux commission --serial=0123 --revision=5b

This performs all 3 of the following subcommands in sequence:

  reflash-ftdi         write the USB bridge's (FT4232H) EEPROM so that
                       Vivado's JTAG tools see the board as a cable, as
                       Xilinx's program_ftdi does
  reflash-spi          write the boot loader to QSPI flash over JTAG, with
                       Vivado's program_flash
  reflash-fru          write the board's IPMI FRU EEPROM from U-Boot, over
                       the board's USB serial console
"""

import sys

if not sys.platform.startswith("linux"):
    # usbfs and sysfs; "rfmux commission" is then absent
    raise ImportError("rfmux commission needs Linux")

import click
import contextlib
import ctypes
import datetime
import errno
import fcntl
import fru
import glob
import hashlib
import io
import os
import pathlib
import re
import signal
import socket
import struct
import subprocess
import time
import xmodem

from pexpect import EOF, TIMEOUT
from pexpect.fdpexpect import fdspawn
from serial import Serial, SerialException

from rfmux.tools.firmware import (
    FRU_EPOCH,
    HEXDUMP_LINE,
    PROMPT,
    resolve_image,
    validate_boot_bin,
)

EEPROM_SIZE = 256  # 93c56

SERIAL = re.compile(r"\d{4}")
REVISION = re.compile(r"[1-9][a-z]")
FIRMWARE = re.compile(r"([^:]+:)?r\d+\.\d+\.\d+(rc\d+)?")


def ftdi_checksum(words) -> int:
    c = 0xAAAA
    for w in words:
        c ^= w
        c = ((c << 1) | (c >> 15)) & 0xFFFF
    return c


def usb_serial(serial: str, revision: str) -> str:
    return f"r{revision}.{serial}"


def usb_eeprom_image(serial: str, revision: str) -> bytes:
    """The FT4232H EEPROM image Xilinx's program_ftdi writes (ftdi_configs
    and program_eeprom in Vitis/scripts/program_ftdi/ftdieeprom.tcl) for
    USB serial r<revision>.<serial>."""
    ee = bytearray(EEPROM_SIZE)

    # Configuration words; the string table at 0x0E is filled in below
    config = bytes.fromhex("8088030411600008803208000000000000000000000000005600")
    ee[: len(config)] = config

    # User area: Xilinx's FT4232H firmware ID, then vendor and board
    user = struct.pack("<I", 0x584A0004) + b"t0.technology\0CRS\0"
    ee[0x1A : 0x1A + len(user)] = user

    # USB string descriptors from 0x9A, each indexed in the string table
    # at 0x0E as (offset | 0x80, length). Vivado's udev rule matches the
    # manufacturer "Xilinx". The fourth (empty) descriptor is FTDI's
    # manufacturer ID, unindexed.
    pos = 0x9A
    strings = ("Xilinx", "t0.technology CRS", usb_serial(serial, revision), "")
    for i, s in enumerate(strings):
        desc = bytes([2 + 2 * len(s), 3]) + s.encode("utf-16le")
        if i < 3:
            ee[0x0E + 2 * i : 0x10 + 2 * i] = bytes([pos | 0x80, len(desc)])
        ee[pos : pos + len(desc)] = desc
        pos += len(desc)

    words = struct.unpack(f"<{EEPROM_SIZE // 2 - 1}H", ee[:-2])
    ee[-2:] = struct.pack("<H", ftdi_checksum(words))
    return bytes(ee)


def _control(
    usb: io.FileIO, request_type: int, request: int, value: int, index: int, buf=None
) -> None:
    # struct usbdevfs_ctrltransfer (linux/usbdevice_fs.h), native layout:
    # request type, request, value, index, length, timeout (ms), data
    xfer = struct.pack(
        "@BBHHHIP",
        request_type,
        request,
        value,
        index,
        len(buf) if buf is not None else 0,
        1000,
        ctypes.addressof(buf) if buf is not None else 0,
    )
    # USBDEVFS_CONTROL: _IOWR('U', 0, struct usbdevfs_ctrltransfer)
    fcntl.ioctl(usb, (3 << 30) | (len(xfer) << 16) | (ord("U") << 8), xfer)


def read_eeprom(usb: io.FileIO) -> bytes:
    out, buf = bytearray(), ctypes.create_string_buffer(2)
    for word in range(EEPROM_SIZE // 2):
        _control(usb, 0xC0, 0x90, 0, word, buf)  # vendor in, SIO_READ_EEPROM
        out += buf.raw
    return bytes(out)


def write_eeprom(usb: io.FileIO, image: bytes) -> None:
    for word, (value,) in enumerate(struct.iter_unpack("<H", image)):
        _control(usb, 0x40, 0x91, value, word)  # vendor out, SIO_WRITE_EEPROM


def _attr(dev: pathlib.Path, name: str) -> str:
    try:
        return (dev / name).read_text().strip()
    except OSError:
        return ""


def _describe(dev: pathlib.Path) -> str:
    return (
        f"{dev.name}: {_attr(dev, 'manufacturer')} "
        f"{_attr(dev, 'product')}, serial "
        f"{_attr(dev, 'serial') or '(none)'}"
    )


def find_ft4232h(serial: str | None = None) -> pathlib.Path:
    """The sysfs directory of the FT4232H attached, or of the one with this
    USB serial: there must be one only, so that the board being
    commissioned is the one written."""
    found = [
        d
        for d in sorted(pathlib.Path("/sys/bus/usb/devices").iterdir())
        if _attr(d, "idVendor") == "0403"  # FTDI
        and _attr(d, "idProduct") == "6011"  # FT4232H
    ]
    if serial is not None:
        if not (found := [d for d in found if _attr(d, "serial") == serial]):
            raise click.ClickException(
                f"no FT4232H with serial {serial} attached: is its USB "
                "bridge written (reflash-ftdi)?"
            )
    if len(found) == 1:
        return found[0]
    if not found:
        raise click.ClickException("no FT4232H (CRS USB bridge) attached")
    raise click.ClickException(
        f"{len(found)} FT4232H devices attached: unplug all but the board "
        "being commissioned" + "".join(f"\n  {_describe(d)}" for d in found)
    )


def device_node(dev: pathlib.Path) -> str:
    return (
        f"/dev/bus/usb/{int(_attr(dev, 'busnum')):03d}/"
        f"{int(_attr(dev, 'devnum')):03d}"
    )


def open_device(dev: pathlib.Path) -> io.FileIO:
    node = device_node(dev)
    try:
        return open(node, "r+b", buffering=0)
    except PermissionError:
        raise click.ClickException(
            f"no write access to {node}: install a udev rule"
        ) from None


def por_reset(dev: pathlib.Path) -> None:
    """Power-on reset the board: bit-bang mode on channel A with ADBUS6 an
    output drives USB_POR_B low, and leaving it releases the pin. Run
    while nothing (hw_server) is using channel A."""
    with open_device(dev) as usb:
        # Vendor out, SIO_SET_BITMODE on interface A (1): bit-bang mode
        # (0x01) with ADBUS6 (0x40) the only output, then reset mode (0x00)
        _control(usb, 0x40, 0x0B, 0x0140, 1)
        time.sleep(0.2)
        _control(usb, 0x40, 0x0B, 0x0000, 1)


def reset_and_wait(dev: pathlib.Path, serial: str, timeout: float = 10.0) -> None:
    """Reset the device so that it enumerates with the new strings. When
    they changed, the kernel reconnects it under a new address, and the
    reset reports ENODEV."""
    with open_device(dev) as usb:
        try:
            fcntl.ioctl(usb, (ord("U") << 8) | 20, 0)  # USBDEVFS_RESET
        except OSError as e:
            if e.errno != errno.ENODEV:
                raise
    deadline = time.monotonic() + timeout
    while _attr(dev, "serial") != serial:
        if time.monotonic() > deadline:
            raise click.ClickException(
                f"{dev.name} did not reappear with serial {serial} within "
                f"{timeout:.0f} s: replug the USB cable and check lsusb"
            )
        time.sleep(0.1)


def _strict(pattern: re.Pattern, form: str):
    def check(ctx, param, value):
        if value is not None and not pattern.fullmatch(value):
            raise click.BadParameter(f"{value!r} is not {form}")
        return value

    return check


def revision_option(required: bool = True):
    return click.option(
        "--revision",
        required=required,
        callback=_strict(REVISION, "a digit and a lowercase letter (e.g. 5b)"),
        help="Board revision, with its letter (e.g. 5b).",
    )


def serial_option(required: bool = True):
    return click.option(
        "--serial",
        required=required,
        callback=_strict(SERIAL, "4 digits (e.g. 0123)"),
        help="Board serial, as on its sticker: 4 digits (e.g. 0123).",
    )


def firmware_option():
    return click.option(
        "--firmware",
        default="r1.7.1",
        show_default=True,
        callback=_strict(FIRMWARE, "a release, [BRANCH:]RELEASE (e.g. r1.7.1)"),
        help="The release whose boot loader (boot.bin, fsbl.elf) the QSPI "
        'flash is written with, as "rfmux firmware list" names it.',
    )


def plan_ftdi(serial: str, revision: str, dev: pathlib.Path):
    wanted = usb_serial(serial, revision)
    image = usb_eeprom_image(serial, revision)
    click.echo(_describe(dev))
    open_device(dev).close()

    def run():
        with open_device(dev) as usb:
            if read_eeprom(usb) == image:
                click.echo("EEPROM already holds this image; nothing written")
                return
            write_eeprom(usb, image)
            if read_eeprom(usb) != image:
                raise click.ClickException("EEPROM readback does not match")
        click.echo("EEPROM written and verified; resetting the device")
        reset_and_wait(dev, wanted)
        click.echo(_describe(dev))

    return run


@click.group(invoke_without_command=True)
@revision_option(required=False)
@serial_option(required=False)
@firmware_option()
@click.pass_context
def cli(ctx, revision, serial, firmware):
    """Commission a new CRS board: reflash-ftdi, reflash-spi and
    reflash-fru in turn, or one of them.

    Every prerequisite of the three (Vivado, the boot loader's files, access
    to the board's USB bridge and serial console) is checked before
    anything is written. Exactly one FT4232H must be attached, the board
    powered with S1 at 0100 (QSPI).

    \b
    Examples:
        rfmux commission --revision 5b --serial 0123
        rfmux commission reflash-ftdi --revision 5b --serial 0123
    """
    if ctx.invoked_subcommand is not None:
        given = (
            ctx.get_parameter_source("firmware") != click.core.ParameterSource.DEFAULT
        )
        if revision or serial or given:
            raise click.UsageError(
                "give --revision, --serial and --firmware after the step"
            )
        return
    if revision is None or serial is None:
        raise click.UsageError("--revision and --serial are required")
    dev = find_ft4232h()
    steps = [
        plan_ftdi(serial, revision, dev),
        plan_spi(serial, revision, firmware, dev),
        plan_fru(serial, revision, firmware, dev),
    ]
    for step in steps:
        step()


@cli.command("reflash-ftdi")
@revision_option()
@serial_option()
def reflash_ftdi(revision, serial):
    """Write the USB bridge EEPROM, so that Vivado's tools find the board.

    The USB serial is r<revision>.<serial> (r5b.0123). Exactly one FT4232H
    must be attached. The board needs no power: the bridge
    runs from USB. The kernel's serial driver stays bound throughout. The
    device is reset afterwards, so it comes back with its new identity and
    Vivado's tools find it.
    """
    plan_ftdi(serial, revision, find_ft4232h())()


VIVADO_ROOTS = ("/opt/[Xx]ilinx", "/tools/[Xx]ilinx")
HW_SERVER_PORT = 3121
HW_SERVER_URL = f"tcp:localhost:{HW_SERVER_PORT}"


def find_vitis_bin() -> pathlib.Path:
    """The bin directory of the newest Vitis under VIVADO_ROOTS, in either
    install layout (2025.1/Vitis or Vitis/2023.1)."""
    found = {}
    for root in VIVADO_ROOTS:
        for tool in (
            *glob.glob(f"{root}/*/Vitis/bin/program_flash"),
            *glob.glob(f"{root}/Vitis/*/bin/program_flash"),
        ):
            if m := re.search(r"/(\d{4})\.(\d)/", tool):
                found[tuple(map(int, m.groups()))] = pathlib.Path(tool).parent
    if not found:
        raise click.ClickException(
            "no Vivado program_flash under " + " or ".join(VIVADO_ROOTS)
        )
    return found[max(found)]


@contextlib.contextmanager
def hw_server(bin_dir: pathlib.Path, timeout: float = 30.0):
    """A hw_server at HW_SERVER_URL: one already running, or one started
    here and stopped afterwards (program_flash would leave its own
    running)."""

    def listening() -> bool:
        with socket.socket() as s:
            return s.connect_ex(("localhost", HW_SERVER_PORT)) == 0

    if listening():
        yield
        return

    # hw_server is a wrapper script around the server: a session of its
    # own lets both be stopped together.
    proc = subprocess.Popen(
        [bin_dir / "hw_server"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + timeout
        while not listening():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise click.ClickException(f"{bin_dir / 'hw_server'} did not start")
            time.sleep(0.2)
        yield
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)


def jtag_target(listing: str, usb_serial: str) -> str:
    """The ARM debug port on the cable that carries usb_serial, from
    program_flash -jtagtargets: so only the board named is written."""
    targets = re.findall(r"^\s*\d+\s+(jsn-\S+)\s+\(name (\S+)", listing, re.M)
    for name, kind in targets:
        if kind == "arm_dap" and f"-{usb_serial}A-" in name:
            return name
    raise click.ClickException(
        f"no JTAG target on a cable {usb_serial}: is its USB bridge written "
        "(reflash-ftdi), the board powered, and S1 at 0100 (QSPI)?"
        + "".join(f"\n  {name} ({kind})" for name, kind in targets)
    )


def program_flash(bin_dir: pathlib.Path, *args: str, echo: bool = True) -> str:
    """Run program_flash; its output, echoed as it comes when echo."""
    proc = subprocess.Popen(
        [bin_dir / "program_flash", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if echo:
            click.echo(line, nl=False)
    if proc.wait() != 0:
        raise click.ClickException(
            f"program_flash failed (exit status {proc.returncode})"
        )
    return "".join(lines)


@cli.command(
    "reflash-spi",
    help=f"""
    Write the boot loader of release --firmware to QSPI flash over JTAG.

    Needs Vivado (the newest program_flash under {" or ".join(VIVADO_ROOTS)}),
    the board powered with S1 at 0100 (QSPI), and its USB bridge written by
    reflash-ftdi: the JTAG target written is the one on the cable that
    carries r<revision>.<serial>. boot.bin and fsbl.elf are fetched as
    "rfmux firmware fetch" does, and checked against the release. The
    board is then power-on reset, and boots the boot loader written.
    reflash-fru reads the flash back (program_flash -verify cannot).
    """,
)
@revision_option()
@serial_option()
@firmware_option()
def reflash_spi(revision, serial, firmware):
    plan_spi(serial, revision, firmware, find_ft4232h(usb_serial(serial, revision)))()


def plan_spi(serial: str, revision: str, firmware: str, dev: pathlib.Path):
    wanted = usb_serial(serial, revision)
    bin_dir = find_vitis_bin()
    boot_bin, _ = resolve_image(firmware, ("boot.bin",))
    validate_boot_bin(boot_bin.read_bytes(), boot_bin)
    fsbl, _ = resolve_image(firmware, ("fsbl.elf",))
    open_device(dev).close()

    def run():
        with hw_server(bin_dir):
            target = jtag_target(
                program_flash(
                    bin_dir, "-jtagtargets", "-url", HW_SERVER_URL, echo=False
                ),
                wanted,
            )
            click.echo(
                f"{target}: writing {firmware} boot loader "
                f"with {bin_dir / 'program_flash'}"
            )
            # Not -verify: it fails a correct write (2026.1 and 2026.2).
            # Vivado's mini U-Boot misreads this flash (2026.1's probes it
            # as 64 MiB); the board's own U-Boot reads it back matching
            # boot.bin. The density is in MB per MT25QU02G (2 Gb), one of
            # the pair.
            out = program_flash(
                bin_dir,
                "-f",
                str(boot_bin),
                "-fsbl",
                str(fsbl),
                "-flash_type",
                "qspi-x8-dual_parallel",
                "-flash_density",
                "256",
                "-url",
                HW_SERVER_URL,
                "-target_name",
                target,
            )
        if "Flash Operation Successful" not in out:
            raise click.ClickException(
                "program_flash did not report " '"Flash Operation Successful"'
            )
        click.echo(f"{wanted}: boot loader {firmware} written; power-on reset")
        por_reset(dev)

    return run


def console_tty(dev: pathlib.Path) -> str:
    """The board's serial console, by channel: the ttyUSB numbers shift
    when hw_server has taken channel A from ftdi_sio."""
    ttys = list((dev / f"{dev.name}:1.1").glob("ttyUSB*"))  # channel B
    if not ttys:
        raise click.ClickException(
            f"{dev.name}: no serial port on channel B (is ftdi_sio loaded?)"
        )
    return f"/dev/{ttys[0].name}"


def console(tty: str) -> Serial:
    """The board's serial console, flock()ed as picocom and pyserial lock
    it; refused while another program has it (screen opens it
    exclusively)."""
    try:
        return Serial(tty, 115200, exclusive=True)
    except SerialException as e:
        if e.errno == errno.EACCES:
            raise click.ClickException(
                f"no access to {tty}: join the dialout group"
            ) from None
        raise click.ClickException(f"{tty}: {e} (is a terminal open on it?)") from None


def send_xmodem(child: fdspawn, data: bytes) -> None:
    """Send data to U-Boot's loadx: firmware's send_xmodem, over a serial
    line, where loadx's banner arrives a byte at a time and would count as
    xmodem errors unless the console reads it first."""
    child.sendline("loadx")
    child.expect(r"## Ready for binary[^\n]*\n")

    def getc(size, timeout=1):
        try:  # xmodem's control bytes are ASCII
            return child.read_nonblocking(size, timeout).encode() or None
        except TIMEOUT:
            return None

    def putc(data, timeout=1):
        return os.write(child.child_fd, data)

    if not xmodem.XMODEM(getc, putc, mode="xmodem1k").send(
        io.BytesIO(data), quiet=True
    ):
        raise click.ClickException("xmodem transfer failed")
    child.expect(r"## Total Size")
    child.expect(PROMPT)


def uboot(child: fdspawn, command: str, timeout: float = 10) -> str:
    """Run a U-Boot command; its output."""
    child.sendline(command)
    child.expect(PROMPT, timeout=timeout)
    return child.before


# The board's FRU EEPROM, an AT24CS01 (128 bytes) behind an I2C mux
FRU_SIZE = 128
FRU_CHIP = 0x57
FRU_FILE_ID = "rfmux commission"


def fru_fields(serial: str, revision: str) -> dict[str, str]:
    """The board area as U-Boot reads it (fru display): what fru board_gen
    writes, so the environment U-Boot derives from it (board_serial,
    board_rev, ...) is unchanged. U-Boot's revision has no letter."""
    return {
        "Manufacturer Name": "t0",
        "Product Name": "crs",
        "Serial No": serial,
        "Part Number": "1",
        "File ID": FRU_FILE_ID,
        "Revision Number": revision[:-1],
    }


def fru_image(serial: str, revision: str, made: datetime.datetime) -> bytes:
    """The FRU EEPROM image: a board area laid out as fru board_gen lays
    it out, and a product area, which U-Boot ignores, holding the revision
    with its letter."""
    f = fru_fields(serial, revision)
    return fru.dump(
        {
            "common": {"format_version": 1, "size": FRU_SIZE},
            "board": {
                "manufacturer": f["Manufacturer Name"],
                "product_name": f["Product Name"],
                "serial_number": serial,
                "part_number": f["Part Number"],
                "fru_file_id": FRU_FILE_ID,
                "custom_fields": [f["Revision Number"]],
                "mfg_date_time": int((made - FRU_EPOCH).total_seconds() // 60),
            },
            "product": {
                "manufacturer": f["Manufacturer Name"],
                "product_name": f["Product Name"],
                "part_number": f["Part Number"],
                "product_version": revision,
                "serial_number": serial,
            },
        }
    )


def fru_display(child: fdspawn, addr: str) -> dict[str, str] | None:
    """The board area U-Boot decodes from the FRU image at addr, or None
    if it is not one (a blank EEPROM)."""
    if "error" in uboot(child, f"fru capture {addr}").lower():
        return None
    out = uboot(child, "fru display")
    return dict(re.findall(r"^ ([A-Za-z ]+): (.*?)\s*$", out, re.M))


def md5sum(child: fdspawn, addr: str, size: int) -> str:
    out = uboot(child, f"md5sum {addr} {size:#x}", timeout=60)
    if not (m := re.search(r"==> ([0-9a-f]{32})", out)):
        raise click.ClickException(f"md5sum failed: {out.strip()}")
    return m.group(1)


def stop_autoboot(child: fdspawn, dev: pathlib.Path) -> None:
    """Power-on reset the board and stop U-Boot before it boots."""
    por_reset(dev)
    child.expect("Hit any key to stop autoboot", timeout=60)
    child.send(" ")
    child.expect(PROMPT)


def write_fru(
    child: fdspawn,
    wanted: str,
    serial: str,
    revision: str,
    firmware: str,
    boot_loader: bytes,
) -> None:
    fields = fru_fields(serial, revision)
    image = fru_image(serial, revision, datetime.datetime.now(datetime.timezone.utc))
    image_md5 = hashlib.md5(image).hexdigest()
    scratch = "${loadaddr} + 0x400000"

    # The boot loader is checked here, where U-Boot can read the flash
    # back; reflash-spi cannot.
    size = len(boot_loader)
    uboot(child, "sf probe 0:0")
    uboot(child, f"sf read $loadaddr 0 {size:#x}", timeout=60)
    if md5sum(child, "$loadaddr", size) != hashlib.md5(boot_loader).hexdigest():
        raise click.ClickException(
            f"QSPI flash does not hold the {firmware} boot loader: run reflash-spi"
        )
    click.echo(f"{wanted}: boot loader {firmware} verified")

    uboot(child, "i2c dev 1")
    uboot(child, "i2c mw 0x70 0 1")  # mux to port 0
    uboot(child, f"setexpr scratch {scratch}")
    uboot(child, f"i2c read {FRU_CHIP:x} 0.1 {FRU_SIZE:x} $scratch")
    current = fru_display(child, "$scratch")
    click.echo(
        f"{wanted}: FRU EEPROM "
        + (
            "is blank"
            if current is None
            else f"holds serial {current.get('Serial No')}, revision "
            f"{current.get('Revision Number')}"
        )
    )

    send_xmodem(child, image)
    if md5sum(child, "$loadaddr", FRU_SIZE) != image_md5:
        raise click.ClickException("FRU image corrupted in transfer")
    decoded = fru_display(child, "$loadaddr")
    if decoded is None or any(decoded.get(k) != v for k, v in fields.items()):
        raise click.ClickException(
            f"U-Boot decodes the FRU image as {decoded}, not {fields}"
        )

    out = uboot(
        child, f"i2c write $loadaddr {FRU_CHIP:x} 0.1 " f"{FRU_SIZE:x}", timeout=30
    )
    if "error" in out.lower():
        raise click.ClickException(f"EEPROM write failed: {out.strip()}")
    uboot(child, f"i2c read {FRU_CHIP:x} 0.1 {FRU_SIZE:x} $scratch")
    if md5sum(child, "$scratch", FRU_SIZE) != image_md5:
        raise click.ClickException("EEPROM readback does not match")
    click.echo(
        f"{wanted}: FRU written and verified: "
        + ", ".join(f"{k} {v}" for k, v in fields.items())
    )

    # The AT24CS01's factory-programmed 128-bit serial number
    out = uboot(child, "i2c md 5f 80.1 10")
    uid = b"".join(
        bytes.fromhex(m.group(2).replace(" ", "")) for m in HEXDUMP_LINE.finditer(out)
    )
    click.echo(f"{wanted}: EEPROM unique ID {uid.hex()}")


@cli.command("reflash-fru")
@revision_option()
@serial_option()
@firmware_option()
def reflash_fru(revision, serial, firmware):
    """Write the board's IPMI FRU EEPROM, as fru board_gen does.

    Over the board's USB serial console (channel B of the FT4232H that
    reflash-ftdi wrote): the board is power-on reset and stopped in U-Boot,
    which first checks that the flash holds the boot loader of release
    --firmware, as reflash-spi writes it. The FRU image is
    built here and sent with xmodem, decoded by U-Boot's own FRU parser
    before it is written, then written and read back. The board is then
    reset. Needs S1 at 0100 (QSPI); the board needs no network.
    """
    plan_fru(serial, revision, firmware, find_ft4232h(usb_serial(serial, revision)))()


def plan_fru(serial: str, revision: str, firmware: str, dev: pathlib.Path):
    wanted = usb_serial(serial, revision)
    boot_bin, _ = resolve_image(firmware, ("boot.bin",))
    boot_loader = boot_bin.read_bytes()
    open_device(dev).close()
    console(console_tty(dev)).close()

    def run():
        # Found again: the ttyUSB numbers shift when hw_server has taken
        # channel A from ftdi_sio.
        with console(console_tty(dev)) as port:
            # One byte a read, so that expect stops at its match and leaves
            # what follows (xmodem's) unread
            child = fdspawn(
                port, timeout=10, maxread=1, encoding="utf-8", codec_errors="replace"
            )
            try:
                stop_autoboot(child, dev)
                write_fru(child, wanted, serial, revision, firmware, boot_loader)
                child.sendline("reset")
            except (TIMEOUT, EOF):
                raise click.ClickException(
                    f"U-Boot did not answer after {child.before[-200:]!r}"
                ) from None

    return run


if __name__ == "__main__":
    cli()
