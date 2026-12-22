"""The serial field lists the boards present and still takes any text."""

import pytest

pytest.importorskip("PyQt6")

from rfmux.core import discovery
from rfmux.tools.periscope.board_combo import BoardCombo
from rfmux.tools.periscope.session_startup_dialog import UnifiedStartupDialog

A = discovery.Board("0061", "rfmux0061.local", "192.0.2.61")
B = discovery.Board("0246", "rfmux0246.local", "192.0.2.246")


@pytest.fixture
def present(monkeypatch):
    """The boards on the network, for a test to change."""
    found = []
    monkeypatch.setattr(discovery, "boards", lambda wait=0.0: list(found))
    return found


def _items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


@pytest.mark.parametrize("text", ["", "02", "0061", "192.0.2.9"])
def test_boards_coming_and_going_leave_the_text_alone(qt_app, present, text):
    combo = BoardCombo()
    combo.lineEdit().setText(text)
    for boards in ([A], [A, B], [B], []):
        present[:] = boards
        combo.refresh()
        assert _items(combo) == [b.serial for b in boards]
        assert combo.currentText() == text


def test_a_picked_board_is_the_one_connected_to(qt_app, present):
    present[:] = [A, B]
    dlg = UnifiedStartupDialog(prefill={
        "connection_mode": UnifiedStartupDialog.CONN_HARDWARE})
    try:
        dlg.rb_no_session.setChecked(True)
        dlg.show()
        assert _items(dlg.board_combo) == ["0061", "0246"]
        dlg.board_combo.setCurrentIndex(1)
        dlg._validate_and_accept()
        assert dlg.get_configuration()["crs_serial"] == "0246"
    finally:
        dlg.deleteLater()
