"""Show one resonator's sweeps, fits, and bias findings in detail."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import pyqtSignal

from rfmux.tuning.fits import FIT_PARAMS, collect_fit_params

from .amplitude_colorbar import AmplitudeColorBar
from .fit_display_toolbar import FitDisplayToolbar
from .layouts import FlowLayout, labelled
from .multisweep_grid_helpers import (
    MODEL_LINE_WIDTH, add_legend, drive_legend_labels, model_in_counts,
    plot_iq, plot_magnitude, reset_subplot, show_drive_colorbar, si,
    sweep_title)
from .utils import (
    ClickableViewBox, TABLEAU10_COLORS, UnitConverter, apply_plot_theme,
    iq_axis_labels, magnitude_axis_labels, square_axes, sweep_style,
    theme_colors)

#: The model curve's colour on the bias plot. Not the foreground, as the Fit
#: Results grid draws it: there the model lies over traces of every drive,
#: here it lies over one, and the small amplitude end of a schedule is drawn
#: in the near-black bottom of the inferno colormap, where a black line
#: vanishes.
#: Cyan is in neither that colormap nor the first three ``TABLEAU10_COLORS``,
#: which is what a drive is drawn in when there are few enough of them.
MODEL_COLOR = "#00B0F0"

#: How wide a row that is a sentence rather than a number may get before it
#: wraps. Long enough to read, short enough that one sentence does not set the
#: width of the column it is in.
SENTENCE_WRAP_PX = 320

#: How a fitted parameter and its error are written, and in what unit. The
#: error gets two significant figures, in the unit its value is written in:
#: more digits of an uncertainty is a claim about the claim. Anything not named
#: here is four significant figures in the units the fit reports it in.
PARAM_FORMATS = {
    "fr": (lambda value: f"{value / 1e6:.6f}", lambda e: f"{e / 1e6:.2g}", "MHz"),
    "Qr": (si, lambda e: si(e, 2), ""),
    "Qc": (si, lambda e: si(e, 2), ""),
    "Qi": (si, lambda e: si(e, 2), ""),
}

#: How everything else is written.
DEFAULT_FORMAT = (lambda value: f"{value:.4g}", lambda e: f"{e:.2g}", "")

#: What each parameter means, for the row that carries it.
PARAM_TOOLTIPS = {
    "fr": "Resonant frequency the model put the resonance at",
    "Qr": "Total quality factor",
    "Qc": "Coupling quality factor",
    "Qi": "Internal quality factor",
    "Qcre": "Real part of the complex coupling quality factor",
    "Qcim": "Imaginary part of the complex coupling quality factor",
    "A": "Overall scale of the skewed model",
    "a": "Nonlinearity; at or past 4√3/9 ≈ 0.77 the model is "
         "multivalued and the tone is driving the resonator into bifurcation",
    "amp": "Depth of the resonance in the nonlinear model",
    "phi": "Rotation of the resonance circle, in radians",
    "i0": "I offset of the nonlinear model",
    "q0": "Q offset of the nonlinear model",
}


class _Row(NamedTuple):
    """One ``parameter: value`` line of a column below the plots."""

    name: str
    value: str
    tooltip: str = ""
    warn: bool = False   # drawn in the flag colour
    wrap: bool = False   # a sentence, which wraps; a number never does


class _Column(NamedTuple):
    """One heading and the rows under it."""

    title: str
    rows: list


class DetectorDigestTab(QtWidgets.QWidget):
    """Detailed sweep sections, fits, and bias results for one resonator.

    The parent panel stores the measurement. This tab stores the selected
    resonator and model, and emits ``display_changed`` when either changes.
    The panel supplies the corresponding data through ``show_resonator``.
    """

    #: Emitted when the resonator or the model changes.
    display_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._traces: list = []
        self._colorbar_shown = False
        self._sweeps = None
        self._bias = None
        self._amplitude_to_color: dict = {}
        self._dark_mode = False
        self._unit_mode = "dbm"
        self._normalize = False
        self._dac_scale = None
        # So the arrow keys reach keyPressEvent: a plain QWidget takes no focus,
        # and the tab would never see them.
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self._setup_ui()
        self.toolbar.display_changed.connect(self.display_changed)

    # ── which resonator ──────────────────────────────────────────────────────

    def resonator(self):
        """Return the selected resonator name, or None if none is available."""
        return self.name_combo.currentData()

    def set_resonators(self, names) -> None:
        """Update the available resonator names in catalog order.

        The current selection is retained if available; otherwise, the first
        resonator is selected.
        """
        before = self.resonator()
        self.name_combo.blockSignals(True)
        self.name_combo.clear()
        for name in names:
            self.name_combo.addItem(name, name)
        self.name_combo.setCurrentIndex(max(0, self.name_combo.findData(before)))
        self.name_combo.blockSignals(False)
        self._say_where()
        if self.resonator() != before:
            self.display_changed.emit()

    def select(self, name: str) -> None:
        """Select the named resonator if it is available."""
        index = self.name_combo.findData(name)
        if index >= 0:
            self.name_combo.setCurrentIndex(index)

    def show_resonator(self, *, traces, sweeps, bias, amplitude_to_color,
                       dark_mode, unit_mode, normalize, dac_scale) -> None:
        """Display one resonator's sweep sections and analysis results.

        ``traces`` contains ``(step, direction, amplitude, section)`` tuples.
        ``sweeps`` is the module output used to read fits, or None during
        acquisition. ``bias`` is the resonator's ``BiasFinding``, if available.
        """
        self._traces = sorted(traces, key=lambda trace: (trace[0], trace[1]))
        self._sweeps = sweeps
        self._bias = bias
        self._amplitude_to_color = amplitude_to_color
        self._dark_mode = dark_mode
        self._unit_mode = unit_mode
        self._normalize = normalize
        self._dac_scale = dac_scale
        self.redraw()

    def redraw(self) -> None:
        """Rebuild the three plots and the columns under them."""
        for plot in self._plots:
            apply_plot_theme(plot, self._dark_mode)
        if self.resonator() is None or not self._traces:
            for plot in self._plots:
                plot.clear()
            self.colorbar.hide()
            self._show_columns([])
            return

        # Over the measurement's whole scale rather than this resonator's,
        # so the colours mean the same thing here as on the grids.
        self._colorbar_shown = show_drive_colorbar(
            self.colorbar, self._amplitude_to_color,
            {amplitude for _step, _direction, amplitude, _sweep in self._traces},
            self._dac_scale, self._unit_mode, self._dark_mode,
            any(direction == "downward"
                for _step, direction, _amplitude, _sweep in self._traces))
        self._draw_sweeps(self._plots[0])
        self._draw_loops(self._plots[1])
        self._draw_bias_sweep(self._plots[2], self.toolbar.get_model())
        self._show_columns([self._bias_column()] + self._fit_columns())

    def _bias_traces(self) -> list:
        """Return sections at the selected bias step, or an empty list without a bias."""
        if self._bias is None:
            return []
        return [trace for trace in self._traces if trace[0] == self._bias.iteration]

    # ── the plots ────────────────────────────────────────────────────────────

    def _draw_sweeps(self, plot) -> None:
        """Plot measured magnitudes at each amplitude and mark the selected bias step."""
        plot_item = self._fresh(plot, sweep_title(self.resonator(), self._traces))
        add_legend(plot_item, self._foreground())
        plot_magnitude(plot_item, self._traces, self._amplitude_to_color,
                       self._foreground(), self._unit_mode, self._normalize,
                       self._legend_labels(), self._bias, self._dac_scale)
        magnitude_axis_labels(plot_item, self._unit_mode, self._normalize)

    def _draw_loops(self, plot) -> None:
        """Plot the IQ loops and mark the bias point on the selected loop."""
        plot_item = self._fresh(plot, "IQ loops")
        add_legend(plot_item, self._foreground())
        plot_iq(plot_item, self._traces, self._amplitude_to_color,
                self._foreground(), self._unit_mode, self._normalize,
                self._legend_labels(), self._bias, self._dac_scale)
        iq_axis_labels(plot_item, self._unit_mode, self._normalize)
        square_axes(plot_item)

    def _draw_bias_sweep(self, plot, model) -> None:
        """Plot the section at the bias step with its fitted model and bias frequency."""
        traces = self._bias_traces()
        if not traces:
            plot_item = self._fresh(plot, "The bias point — none found yet")
            magnitude_axis_labels(plot_item, self._unit_mode, self._normalize)
            return

        drive = UnitConverter.format_probe_label(
            self._bias.amplitude, self._unit_mode, self._dac_scale)
        plot_item = self._fresh(plot, f"The bias point, at {drive}")
        add_legend(plot_item, self._foreground())
        plot_magnitude(plot_item, traces, self._amplitude_to_color,
                       self._foreground(), self._unit_mode, self._normalize,
                       drive_legend_labels(traces, self._unit_mode, self._dac_scale),
                       self._bias, self._dac_scale)
        if model is not None:
            label = f"{model.capitalize()} fit"
            for _step, direction, _amplitude, sweep in traces:
                try:
                    offsets, curve = model_in_counts(sweep, model)
                except (ValueError, KeyError):
                    continue  # no fit of this model, or one that did not converge
                plot_item.plot(offsets,
                               self._on_sweep_axis(np.abs(curve), sweep),
                               pen=self._model_pen(direction), name=label)
                # One entry for the model, however many of them are drawn: the
                # drives are already named, and the model is the other kind of
                # line rather than another sweep.
                label = None
        magnitude_axis_labels(plot_item, self._unit_mode, self._normalize)

    def _on_sweep_axis(self, magnitude, sweep):
        """Convert model magnitudes from counts to the displayed sweep units."""
        return UnitConverter.convert_amplitude(
            magnitude, self._unit_mode, normalize=self._normalize,
            drive=sweep['sweep_amplitude'], dac_scale=self._dac_scale)

    def _legend_labels(self):
        """Return drive labels, or None if amplitudes are shown by the colorbar."""
        if self._colorbar_shown:
            return None
        return drive_legend_labels(self._traces, self._unit_mode, self._dac_scale)

    def _model_pen(self, direction):
        return pg.mkPen(color=MODEL_COLOR, width=MODEL_LINE_WIDTH,
                        style=sweep_style(direction))

    # ── the columns ──────────────────────────────────────────────────────────

    def _bias_column(self) -> _Column:
        """Build the bias-point values and any warning for display below the plots."""
        if self._bias is None:
            return _Column("Bias point", [_Row(
                "", "No bias point yet. Find Bias chooses the drive and the "
                    "frequency this page is about.", wrap=True)])

        bias = self._bias
        rows = [
            _Row("Amplitude step", str(bias.iteration),
                 "Which step of the schedule the operating point came off"),
            _Row("Drive", UnitConverter.format_probe_label(
                bias.amplitude, self._unit_mode, self._dac_scale),
                 "In the units the panel is displaying; the plot's f_bias "
                 "legend carries it in normalized DAC units, which is what "
                 "goes back into a re-run"),
            _Row("Frequency", f"{bias.frequency_hz / 1e6:.6f} MHz",
                 "Where the tone goes, on the hardware's own frequency grid"),
            _Row("dI/df", f"{bias.dI_df:.4g} V/Hz",
                 "How fast I moves with frequency at the bias point"),
            _Row("dQ/df", f"{bias.dQ_df:.4g} V/Hz",
                 "How fast Q moves with frequency at the bias point"),
            _Row("|dIQ/df|", f"{np.hypot(bias.dI_df, bias.dQ_df):.4g} V/Hz",
                 "The responsivity the frequency search maximized"),
            _Row("Bifurcation this run", self._bifurcated_at(),
                 "The first bifurcation detected in these sweeps; the catalog "
                 "may retain an observation from an earlier run"),
        ]
        if not bias.good:
            rows.append(_Row("Flagged", f"{bias.flagged_kind}: {bias.flagged_because}",
                             "The answer is a default rather than something the "
                             "amplitude steps established", warn=True, wrap=True))
        return _Column("Bias point", rows)

    def _bifurcated_at(self) -> str:
        """Return the first detected bifurcation amplitude in the display units."""
        if self._bias.bifurcated_at is None:
            return "not seen"
        return UnitConverter.format_probe_label(
            self._bias.bifurcated_at, self._unit_mode, self._dac_scale)

    def _fit_columns(self) -> list:
        """Build one parameter column per model fitted at the selected bias step."""
        if self._bias is None or self._sweeps is None:
            return []
        return [self._fit_column(model, row)
                for model in FIT_PARAMS
                for row in collect_fit_params(
                    self._sweeps, model, names=[self.resonator()],
                    iterations=[self._bias.iteration])]

    def _fit_column(self, model: str, row: dict) -> _Column:
        """Build a column containing fitted parameters and fit status."""
        rows = []
        for param in FIT_PARAMS[model]:
            value = row["params"].get(param)
            if value is None:
                continue
            error = (row["errors"] or {}).get(param)
            rows.append(_Row(param, self._parameter(param, value, error),
                             self._parameter_tooltip(param, value, error)))
        if row["failed_because"]:
            rows.append(_Row("Rejected", row["failed_because"],
                             "What it converged on is usually the clue, so the "
                             "parameters are here anyway", warn=True, wrap=True))
        return _Column(f"{model.capitalize()} fit — {row['direction']}", rows)

    @staticmethod
    def _parameter(param: str, value, error) -> str:
        """Format a fitted parameter and uncertainty in the displayed units."""
        say, say_error, unit = PARAM_FORMATS.get(param, DEFAULT_FORMAT)
        text = say(value)
        if error is not None and np.isfinite(error):
            text += f" ± {say_error(error)}"
        return f"{text} {unit}".strip()

    @staticmethod
    def _parameter_tooltip(param: str, value, error) -> str:
        """Describe a parameter and show its value at full precision.

        NumPy scalars are converted to Python floats for readable formatting.
        """
        said = f"{param} = {float(value)!r}"
        if error is not None:
            said += f" ± {float(error)!r}"
        meaning = PARAM_TOOLTIPS.get(param)
        return f"{meaning}\n{said}" if meaning else said

    # ── what it is saying ────────────────────────────────────────────────────

    def _say_where(self) -> None:
        count = self.name_combo.count()
        self.where_label.setText(
            f"{self.name_combo.currentIndex() + 1} of {count}" if count else "")

    # ── construction ─────────────────────────────────────────────────────────

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.addWidget(self._navigation())

        self.colorbar = AmplitudeColorBar(self)
        self.colorbar.hide()
        layout.addWidget(self.colorbar)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        splitter.addWidget(self._plot_row())
        splitter.addWidget(self._column_area())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        # A starting split as well as a stretch: the stretch alone divides the
        # space a resize adds, and the columns' own size hint is one row.
        splitter.setSizes([560, 300])
        layout.addWidget(splitter)

    def _plot_row(self) -> QtWidgets.QWidget:
        plots = QtWidgets.QWidget()
        side_by_side = QtWidgets.QHBoxLayout(plots)
        side_by_side.setContentsMargins(0, 0, 0, 0)
        self._plots = []
        for _ in range(3):
            plot = pg.PlotWidget(viewBox=ClickableViewBox())
            plot.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                               QtWidgets.QSizePolicy.Policy.Expanding)
            self._plots.append(plot)
            side_by_side.addWidget(plot)
        return plots

    def _column_area(self) -> QtWidgets.QWidget:
        """Create a scrollable area with parameter columns that wrap to fit."""
        self._columns_host = QtWidgets.QWidget()
        self._columns_layout = FlowLayout(self._columns_host, margin=0)

        self._nothing_yet = QtWidgets.QLabel("Nothing swept yet")
        self._columns_layout.addWidget(self._nothing_yet)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._columns_host)
        return scroll

    def _show_columns(self, columns) -> None:
        """Replace the parameter columns below the plots."""
        while self._columns_layout.count():
            item = self._columns_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self._nothing_yet:
                widget.setParent(None)
                widget.deleteLater()
        self._nothing_yet.setVisible(not columns)
        if not columns:
            self._columns_layout.addWidget(self._nothing_yet)
            return
        for column in columns:
            self._columns_layout.addWidget(self._column_widget(column))

    def _column_widget(self, column: _Column) -> QtWidgets.QWidget:
        """Create a heading with parameter-value rows below it."""
        box = QtWidgets.QGroupBox(column.title)
        grid = QtWidgets.QGridLayout(box)
        grid.setContentsMargins(8, 4, 8, 4)
        grid.setVerticalSpacing(2)
        for index, row in enumerate(column.rows):
            name = QtWidgets.QLabel(f"{row.name}:" if row.name else "")
            value = QtWidgets.QLabel(row.value)
            # A number keeps its line, however wide that makes the column:
            # "1001.610484 ± 0.000274 MHz" broken over two lines to save a
            # centimetre makes a column of them unreadable. A sentence wraps.
            if row.wrap:
                value.setWordWrap(True)
                value.setMaximumWidth(SENTENCE_WRAP_PX)
            # Selectable, because these are numbers people copy into a notebook.
            value.setTextInteractionFlags(
                QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            if row.warn:
                value.setStyleSheet(f"color: {TABLEAU10_COLORS[3]};")
            if row.tooltip:
                name.setToolTip(row.tooltip)
                value.setToolTip(row.tooltip)
            grid.addWidget(name, index, 0, QtCore.Qt.AlignmentFlag.AlignTop)
            grid.addWidget(value, index, 1, QtCore.Qt.AlignmentFlag.AlignTop)
        return box

    def _navigation(self) -> QtWidgets.QWidget:
        """Create controls for selecting the resonator and fitted model."""
        bar = QtWidgets.QWidget()
        row = FlowLayout(bar, margin=0)

        self.prev_btn = QtWidgets.QPushButton("◀")
        self.prev_btn.setToolTip("The resonator before this one (Left arrow)")
        self.prev_btn.clicked.connect(self._previous)

        self.name_combo = QtWidgets.QComboBox()
        self.name_combo.setToolTip(
            "Which resonator this page is about, in the catalog's own order")
        self.name_combo.currentIndexChanged.connect(self._name_changed)

        self.next_btn = QtWidgets.QPushButton("▶")
        self.next_btn.setToolTip("The resonator after this one (Right arrow)")
        self.next_btn.clicked.connect(self._next)

        row.addWidget(self.prev_btn)
        row.addWidget(labelled("Resonator:", self.name_combo))
        row.addWidget(self.next_btn)

        self.where_label = QtWidgets.QLabel("")
        row.addWidget(self.where_label)

        # The model only: this page is about one drive, so there is no drive
        # to choose.
        self.toolbar = FitDisplayToolbar(name="digest", amplitudes=False)
        row.addWidget(self.toolbar)
        return bar

    def _name_changed(self) -> None:
        self._say_where()
        self.display_changed.emit()

    def _previous(self) -> None:
        self._step_resonator(-1)

    def _next(self) -> None:
        self._step_resonator(1)

    def _step_resonator(self, delta: int) -> None:
        """Select an adjacent resonator.

        A bound-method slot avoids retaining the tab through a lambda closure.
        """
        index = self.name_combo.currentIndex() + delta
        if 0 <= index < self.name_combo.count():
            self.name_combo.setCurrentIndex(index)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Select the previous or next resonator with the arrow keys."""
        if event.key() == QtCore.Qt.Key.Key_Left:
            self._step_resonator(-1)
        elif event.key() == QtCore.Qt.Key.Key_Right:
            self._step_resonator(1)
        else:
            super().keyPressEvent(event)

    def enable_zoom_box(self, enable: bool) -> None:
        """Apply the parent panel's zoom-box setting."""
        for plot in self._plots:
            plot.getViewBox().enableZoomBoxMode(enable)

    def _fresh(self, plot, title: str):
        """Clear and title a plot for the selected resonator."""
        return reset_subplot(plot, title, self._dark_mode)

    def _foreground(self) -> str:
        return theme_colors(self._dark_mode)[1]
