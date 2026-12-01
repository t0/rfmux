"""rfmux firmware runs where Python has no POSIX terminal modules
(Windows): only the interactive repl and discover use them, and
discover's curses comes from windows-curses there."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.portable

FIRMWARE = Path(__file__).parents[2] / "rfmux" / "tools" / "firmware.py"


def test_firmware_imports_without_termios_tty_or_curses(monkeypatch):
    for name in ("termios", "tty", "curses"):
        monkeypatch.setitem(sys.modules, name, None)    # import fails
    spec = importlib.util.spec_from_file_location("firmware_posixless",
                                                  FIRMWARE)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
