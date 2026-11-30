"""rfmux monitor: Read only never writes to the board; Stress test does."""

from importlib import util
from pathlib import Path

import pytest

pytestmark = pytest.mark.portable

MONITOR = Path(__file__).parents[2] / "rfmux" / "tools" / "monitor.py"
REPLIES = {"get_firmware_release": {"version": "test"},
           "dump_housekeeping": {"temperatures": {}, "voltages": {}, "currents": {}}}


@pytest.fixture
def mon():
    """A fresh copy of the monitor (its state is module-level), with a
    board that records every call."""
    spec = util.spec_from_file_location("monitor_under_test", MONITOR)
    mon = util.module_from_spec(spec)
    spec.loader.exec_module(mon)
    sent = []

    class Board(mon.Board):
        def calls(self, calls, timeout=60):
            sent.extend(m for m, _, _ in calls)
            return [REPLIES.get(m, 0.0) for m, _, _ in calls]

    mon.Board = Board
    mon.sent = sent
    yield mon
    mon._stop_poll()


def start(mon, stress):
    return mon.start({"serial": "0109", "stress": stress, "nco_hz": 500e6,
                      "modules": [1, 2], "rate_hz": 50})


def writes(sent):
    return [m for m in sent if not m.startswith(("get_", "dump_"))]


def test_read_only_start_and_stop_never_write(mon):
    meta = start(mon, stress=False)
    mon.stop({})
    assert meta["mode"] == "read only"
    assert writes(mon.sent) == []


def test_read_only_refuses_module_changes(mon):
    start(mon, stress=False)
    with pytest.raises(ValueError):
        mon.modules({"modules": [1]})
    assert writes(mon.sent) == []


def test_stress_test_sets_tones_and_stop_clears_them(mon):
    start(mon, stress=True)
    assert "set_amplitude" in writes(mon.sent)
    del mon.sent[:]
    mon.stop({})
    assert writes(mon.sent).count("clear_channels") == len(mon.MODULES)
