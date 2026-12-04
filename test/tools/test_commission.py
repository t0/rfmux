"""rfmux commission reflash-ftdi writes what Xilinx's program_ftdi writes."""

import sys

import click
import pytest
from click.testing import CliRunner

if not sys.platform.startswith("linux"):
    pytest.skip("rfmux commission is Linux only", allow_module_level=True)

from rfmux.tools import commission  # noqa: E402

pytestmark = pytest.mark.portable

# Read back from board 0061 after
#   program_ftdi -write -ftdi FT4232H -serial r4b.0061 \
#       -vendor "t0.technology" -board "CRS" -desc "t0.technology CRS"
# (Vivado 2026.2).
PROGRAM_FTDI_0061 = bytes.fromhex(
    "80880304116000088032080000009a0ea824cc1200000000560004004a587430"
    "2e746563686e6f6c6f6779004352530000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000000000000000e0358006900"
    "6c0069006e0078002403740030002e0074006500630068006e006f006c006f00"
    "67007900200043005200530012037200340062002e0030003000360031000203"
    "0000000000000000000000000000000000000000000000000000000000005414")


def test_image_matches_program_ftdi():
    assert commission.usb_eeprom_image("0061", "4b") == PROGRAM_FTDI_0061


@pytest.mark.parametrize("args", [
    ["--revision", "5b", "--serial", "123"],
    ["--revision", "5b", "--serial", "01234"],
    ["--revision", "5b", "--serial", "012a"],
    ["--revision", "5", "--serial", "0123"],
    ["--revision", "5B", "--serial", "0123"],
    ["--revision", "5bb", "--serial", "0123"],
    ["--revision", "0b", "--serial", "0123"],
    ["--revision", "r5b", "--serial", "0123"],
    ["--revision", "5b"],
    ["--serial", "0123"],
])
@pytest.mark.parametrize("step",
                         [[], ["reflash-ftdi"], ["reflash-spi"], ["reflash-fru"]])
def test_malformed_identity_is_refused(step, args):
    result = CliRunner().invoke(commission.cli, [*step, *args])
    assert result.exit_code == 2        # usage error, before any device


# program_flash -jtagtargets with two boards on the hw_server
JTAG_TARGETS = """\
Connected to hw_server @ tcp:localhost:3121
Available targets and devices:
JTAG chain configuration
--------------------------------------------------
1  Xilinx/r4b.0061A/
   2  jsn-CRS-r4b.0061A-147ff093-0  (name xczu47dr  idcode 147ff093)
   3  jsn-CRS-r4b.0061A-5ba00477-0  (name arm_dap  idcode 5ba00477)
4  Xilinx/r5b.0123A/
   5  jsn-CRS-r5b.0123A-147ff093-0  (name xczu47dr  idcode 147ff093)
   6  jsn-CRS-r5b.0123A-5ba00477-0  (name arm_dap  idcode 5ba00477)
"""


def test_jtag_target_is_the_named_boards_debug_port():
    assert (commission.jtag_target(JTAG_TARGETS, "r5b.0123")
            == "jsn-CRS-r5b.0123A-5ba00477-0")


def test_jtag_target_absent_is_refused():
    with pytest.raises(click.ClickException, match="r5b.0124"):
        commission.jtag_target(JTAG_TARGETS, "r5b.0124")


def test_newest_vitis_is_used(tmp_path, monkeypatch):
    for tool in ("opt/xilinx/2025.2/Vitis/bin", "opt/Xilinx/2026.1/Vitis/bin",
                 "tools/Xilinx/Vitis/2023.1/bin"):
        (tmp_path / tool).mkdir(parents=True)
        (tmp_path / tool / "program_flash").touch()
    monkeypatch.setattr(commission, "VIVADO_ROOTS",
                        (f"{tmp_path}/opt/[Xx]ilinx",
                         f"{tmp_path}/tools/[Xx]ilinx"))
    assert (commission.find_vitis_bin()
            == tmp_path / "opt/Xilinx/2026.1/Vitis/bin")


@pytest.mark.parametrize("firmware", ["r1.7.1", "r1.6.2rc2",
                                      "firmware_r1.6.2:r1.6.2rc2"])
def test_firmware_names_a_release(firmware):
    assert commission.FIRMWARE.fullmatch(firmware)


@pytest.mark.parametrize("firmware", ["boot.bin", "1.7.1", "r1.7", ""])
@pytest.mark.parametrize("step", [[], ["reflash-spi"], ["reflash-fru"]])
def test_firmware_not_a_release_is_refused(step, firmware):
    result = CliRunner().invoke(
        commission.cli,
        [*step, "--revision", "5b", "--serial", "0123", "--firmware", firmware])
    assert result.exit_code == 2


# Board 0061's FRU EEPROM as U-Boot's "fru board_gen 0x20000000 t0 crs 0061
# 1 4" wrote it: header and board area (the rest was RAM past the image).
BOARD_GEN_0061 = bytes.fromhex(
    "01000001000000fe010600000000c27430c3637273c430303631c131d0552d426f"
    "6f742067656e657261746f72c134c10000000000000088")


def test_fru_board_area_is_board_gens(monkeypatch):
    monkeypatch.setattr(commission, "FRU_FILE_ID", "U-Boot generator")
    image = commission.fru_image("0061", "4b", commission.FRU_EPOCH)
    assert image[1:4] == BOARD_GEN_0061[1:4]        # area offsets
    assert image[8:len(BOARD_GEN_0061)] == BOARD_GEN_0061[8:]


def test_fru_image_fills_the_eeprom():
    image = commission.fru_image("0123", "5b", commission.FRU_EPOCH)
    assert len(image) == commission.FRU_SIZE


def test_fru_revision_drops_its_letter_for_uboot():
    assert commission.fru_fields("0123", "5b")["Revision Number"] == "5"


def test_identity_before_a_step_is_refused():
    result = CliRunner().invoke(
        commission.cli,
        ["--revision", "5b", "--serial", "0123", "reflash-ftdi"])
    assert result.exit_code == 2


def test_firmware_before_a_step_is_refused():
    result = CliRunner().invoke(
        commission.cli,
        ["--firmware", "r1.7.1", "reflash-spi", "--revision", "5b",
         "--serial", "0123"])
    assert result.exit_code == 2


def test_commissioning_checks_every_step_before_writing(monkeypatch):
    ran = []
    monkeypatch.setattr(commission, "find_ft4232h", lambda: "1-1")
    monkeypatch.setattr(commission, "plan_ftdi",
                        lambda *a: lambda: ran.append("ftdi"))
    monkeypatch.setattr(commission, "plan_spi",
                        lambda *a: lambda: ran.append("spi"))

    def fru_unready(*args):
        raise click.ClickException("no access to the console")
    monkeypatch.setattr(commission, "plan_fru", fru_unready)
    result = CliRunner().invoke(
        commission.cli, ["--revision", "5b", "--serial", "0123"])
    assert result.exit_code == 1
    assert ran == []

