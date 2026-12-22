"""A board serial, typed or picked from the boards on the network."""

from PyQt6 import QtCore, QtWidgets

from ...core import discovery


class BoardCombo(QtWidgets.QComboBox):
    """Lists the serials of the boards present while it is on screen, and
    takes any text. Boards coming and going never change the text."""

    REFRESH_MS = 500

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        # Completion would turn a serial being typed into a listed one
        self.setCompleter(None)
        self._boards = []
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(self.REFRESH_MS)
        self._timer.timeout.connect(self.refresh)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def refresh(self) -> None:
        boards = discovery.boards()
        # An open list is left alone: the user may be about to click it
        if boards == self._boards or self.view().isVisible():
            return
        self._boards = boards
        edit = self.lineEdit()
        text, cursor = edit.text(), edit.cursorPosition()
        blockers = [QtCore.QSignalBlocker(w) for w in (self, edit)]
        self.clear()
        for i, board in enumerate(boards):
            self.addItem(board.serial)
            self.setItemData(i, f"{board.hostname} ({board.address})",
                             QtCore.Qt.ItemDataRole.ToolTipRole)
        self.setCurrentIndex(self.findText(text))
        edit.setText(text)
        edit.setCursorPosition(cursor)
        del blockers
