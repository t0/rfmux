"""Restore dialog fields on creation and save them on acceptance.

Call ``remember_fields`` after creating the widgets. Exclude fields supplied
by the board or caller with ``skip``.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from PyQt6 import QtWidgets

from . import settings


def _read(widget: QtWidgets.QWidget) -> Optional[Any]:
    """Return a JSON-compatible widget value, or None if unavailable."""
    if isinstance(widget, QtWidgets.QComboBox):
        return widget.currentText()
    if isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
        return widget.value()
    if isinstance(widget, QtWidgets.QLineEdit):
        return widget.text()
    if isinstance(widget, (QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit)):
        return widget.toPlainText()
    if isinstance(widget, QtWidgets.QAbstractButton) and widget.isCheckable():
        return widget.isChecked()
    return None


def _write(widget: QtWidgets.QWidget, value: Any) -> None:
    """Restore a saved widget value if it is still valid."""
    if isinstance(widget, QtWidgets.QComboBox):
        index = widget.findText(str(value))
        if index >= 0:
            widget.setCurrentIndex(index)
        elif widget.isEditable():
            widget.setEditText(str(value))
    elif isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
        widget.setValue(type(widget.value())(value))
    elif isinstance(widget, QtWidgets.QLineEdit):
        widget.setText(str(value))
    elif isinstance(widget, (QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit)):
        widget.setPlainText(str(value))
    elif isinstance(widget, QtWidgets.QAbstractButton) and widget.isCheckable():
        widget.setChecked(bool(value))


def fields_of(dialog: QtWidgets.QWidget,
              skip: Iterable[str] = ()) -> dict[str, QtWidgets.QWidget]:
    """Return visible input widgets keyed by their dialog attribute names.

    Attribute names provide stable settings keys when layouts change.
    Explicitly hidden controls are excluded. Controls inside collapsed
    groups are included.
    """
    skipped = set(skip)
    return {
        name: widget
        for name, widget in vars(dialog).items()
        if name not in skipped
        and isinstance(widget, QtWidgets.QWidget)
        and not widget.isHidden()
        and _read(widget) is not None
    }


def restore_fields(dialog: QtWidgets.QWidget, *, name: str = "",
                   skip: Iterable[str] = ()) -> None:
    """Restore values from the last accepted instance of this dialog."""
    saved = settings.get_dialog_fields(name or type(dialog).__name__)
    if not saved:
        return
    for attr, widget in fields_of(dialog, skip).items():
        if attr in saved:
            try:
                _write(widget, saved[attr])
            except (TypeError, ValueError):
                pass


def save_fields(dialog: QtWidgets.QWidget, *, name: str = "",
                skip: Iterable[str] = ()) -> None:
    """Save current dialog fields, preserving settings for unavailable fields.

    This retains values for controls hidden by the current board or mode.
    """
    name = name or type(dialog).__name__
    saved = settings.get_dialog_fields(name)
    saved.update({attr: _read(widget)
                  for attr, widget in fields_of(dialog, skip).items()})
    settings.set_dialog_fields(name, saved)


def remember_fields(dialog: QtWidgets.QDialog, *, name: str = "",
                    skip: Iterable[str] = (), restore: bool = True) -> None:
    """Restore dialog fields and save them when the dialog is accepted.

    Saving is connected to the ``accepted`` signal, after custom validation.
    Cancelled dialogs are not saved. If ``restore`` is False, current field
    values are preserved on opening but are still saved on acceptance.
    """
    if restore:
        restore_fields(dialog, name=name, skip=skip)
    dialog.accepted.connect(
        lambda: save_fields(dialog, name=name, skip=skip))
