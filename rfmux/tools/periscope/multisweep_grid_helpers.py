"""Render per-resonator grids from multisweep entries."""

import weakref

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from rfmux.core.transferfunctions import (convert_roc_to_volts,
                                          convert_dacunits_to_volts)
from rfmux.tuning.bias import (
    BiasFinding, bifurcated_by_derivative, iq_arc_speed, iq_derivatives,
    hysteresis_separation)
from rfmux.tuning.fits import nonlinear_model_iq, skewed_model_magnitude

from .utils import (
    LINE_WIDTH, TABLEAU10_COLORS, COLORMAP_CHOICES, AMPLITUDE_COLORMAP_THRESHOLD,
    DOWNWARD_SWEEP_STYLE,
    ClickableViewBox, square_axes, UnitConverter,
    DEFAULT_SUBPLOT_COLUMNS, iq_axis_labels, iq_unit_mode,
    magnitude_axis_labels, amplitude_cmap_position, apply_plot_theme,
    legend_text_color, sweep_style, theme_colors,
)


def offset_khz(sweep, frequencies=None):
    """Return frequency offsets from the section centre, in kHz."""
    if frequencies is None:
        frequencies = sweep['frequencies']
    return (frequencies - sweep['original_center_frequency']) / 1e3


def sweep_title(name, traces):
    """Format the resonator name and sweep centre for a subplot title."""
    if not traces:
        return name
    centre = traces[0][3]['original_center_frequency']
    return f"{name} (f_central = {centre / 1e6:.4f} MHz)"


def reset_subplot(plot_widget, title, dark_mode):
    """Clear the subplot and legend, then apply its title and theme."""
    plot_item = plot_widget.getPlotItem()
    plot_item.clear()
    if plot_item.legend is not None:
        plot_item.legend.scene().removeItem(plot_item.legend)
        plot_item.legend = None
    plot_item.setTitle(title)
    apply_plot_theme(plot_widget, dark_mode)
    plot_item.showGrid(x=True, y=True, alpha=0.3)
    return plot_item


def drive_legend_labels(traces, unit_mode, dac_scale, *, direction=True):
    """Return labels keyed by step, direction, and amplitude."""
    labels = {}
    for step, way, amplitude, _sweep in traces:
        label = UnitConverter.format_probe_label(amplitude, unit_mode, dac_scale)
        if direction:
            label += " (Down)" if way == "downward" else " (Up)"
        labels[(step, way, amplitude)] = label
    return labels


def show_drive_colorbar(colorbar, amplitudes, drawn, dac_scale, unit_mode,
                        dark_mode, has_downward) -> bool:
    """Show a colorbar when too many amplitudes are drawn for a legend."""
    if len(drawn) <= AMPLITUDE_COLORMAP_THRESHOLD:
        colorbar.hide()
        return False
    amplitudes = sorted(amplitudes)
    colorbar.update_range(amplitudes[0], amplitudes[-1], dac_scale, unit_mode,
                          dark_mode, has_downward)
    colorbar.show()
    return True


def sweep_iq(sweep, unit_mode):
    """Return section IQ data in the display units.

    Counts are converted directly to volts when required, including during
    acquisition before ``iq_volts`` is stored.
    """
    return (sweep['iq_counts'] if iq_unit_mode(unit_mode) == 'counts'
            else convert_roc_to_volts(sweep['iq_counts']))


def update_sweep_grid(grid_layout, traces_by_name, plot_type, current_batch, batch_size,
                      amplitude_to_color, dark_mode, unit_mode='dbm', normalize=False,
                      prev_btn=None, next_btn=None, batch_label=None, widget_cache=None,
                      dac_scale=None, show_legend=True, fit_model='skewed',
                      bias_by_name=None, bias_settings=None,
                      on_resonator_double_click=None,
                      columns=DEFAULT_SUBPLOT_COLUMNS):
    """
    Update a grid layout with one subplot per resonator.

    Args:
        grid_layout: QGridLayout to populate with plots
        traces_by_name: ``{name: [(step, direction, amplitude, sweep), ...]}``,
            in the order to draw them; *sweep* is one of multisweep's entries
        plot_type: 'magnitude', 'iq', 'fit', 'bias', 'hysteresis' or 'frequency'
        current_batch: Current batch index (0-based)
        batch_size: Number of resonators per batch
        columns: Subplots per row
        amplitude_to_color: Dict mapping drive amplitude to colour
        dark_mode: Boolean for theme
        unit_mode: Unit mode for magnitude display ('counts', 'dbm', 'volts')
        normalize: Whether to normalize traces
        prev_btn: Optional previous batch button to enable/disable
        next_btn: Optional next batch button to enable/disable
        batch_label: Optional label to update with batch info
        widget_cache: Optional list to cache plot widgets for reuse
        dac_scale: Optional DAC scale (dBm) for formatting legend labels
        show_legend: Draw per-subplot legends (off when a colorbar is shown)
        fit_model: which model the ``fit`` plot type draws over the measurement
        bias_by_name: Optional ``{name: BiasFinding}``, marking each
            resonator's operating point on the sweeps it was chosen from
        bias_settings: Optional ``find_bias_points`` arguments, for the bars
            the 'bias' plot type draws
        on_resonator_double_click: Optional ``callable(name)``, called when a
            subplot is double-clicked, with the resonator it is drawing
    """
    if not traces_by_name:
        return

    names = list(traces_by_name)

    # Calculate batch range
    start_idx = current_batch * batch_size
    end_idx = min(start_idx + batch_size, len(names))
    batch_names = names[start_idx:end_idx]

    if not batch_names:
        return

    pen_color = theme_colors(dark_mode)[1]
    num_plots = len(batch_names)

    # Ensure widget cache exists
    if widget_cache is None:
        widget_cache = []

    # Expand cache if needed
    while len(widget_cache) < num_plots:
        widget_cache.append(_new_subplot(on_resonator_double_click))

    # Hide all cached widgets first
    for widget in widget_cache:
        widget.hide()

    # One legend entry per sweep of the call, so the same drive reads the same
    # in every subplot. Direction is the line style, and the label says which.
    legend_labels = drive_legend_labels(
        (trace for traces in traces_by_name.values() for trace in traces),
        unit_mode, dac_scale, direction=plot_type != "hysteresis")

    # Populate grid
    for idx, name in enumerate(batch_names):
        plot_widget = widget_cache[idx]
        traces = traces_by_name[name]
        plot_item = reset_subplot(plot_widget, sweep_title(name, traces), dark_mode)

        if plot_item:
            # Which resonator this subplot is currently drawing, for a
            # double-click to name. On the view box rather than captured in the
            # connection, because a cached widget draws a different resonator
            # on every batch and the connection is made once.
            plot_widget.getViewBox().resonator_name = name

            # Plot data with legend labels (suppressed when colorbar is active)
            labels = legend_labels if (show_legend and legend_labels) else None

            bias = (bias_by_name or {}).get(name)
            # Keep the reason in the tooltip, outside the plot and its labels.
            plot_widget.setToolTip(
                "" if bias is None or bias.good
                else f"{name} is flagged: {bias.flagged_because}")

            if plot_type == 'magnitude':
                plot_magnitude(plot_item, traces, amplitude_to_color,
                               pen_color, unit_mode, normalize, labels, bias,
                               dac_scale)
                magnitude_axis_labels(plot_item, unit_mode, normalize)
            elif plot_type == 'bias':
                _plot_bifurcation(plot_item, traces, pen_color, bias, bias_settings or {})
                plot_item.setLabel('left', 'Prominence', units='1/Hz')
                plot_item.setLabel('bottom', 'Drive amplitude (DAC fraction)')
            elif plot_type == 'hysteresis':
                _plot_hysteresis(plot_item, traces, amplitude_to_color, pen_color,
                                 bias, bias_settings or {}, labels)
                plot_item.setLabel('bottom', 'Frequency Offset', units='kHz')
            elif plot_type == 'frequency':
                _plot_bias_frequency(plot_item, traces, pen_color, bias)
                plot_item.setLabel('left', 'IQ arc speed', units='Counts/Hz')
                plot_item.setLabel('bottom', 'Frequency Offset', units='kHz')
            elif plot_type == 'fit':
                _plot_fit(plot_item, traces, pen_color, fit_model)
                # The fitters' normalization, not the drive's: a fit works on
                # the trace divided by its own off-resonance level, and this
                # tab draws measurement and model together in those units.
                plot_item.setLabel('left', 'Magnitude / off-resonance level')
                plot_item.setLabel('bottom', 'Frequency Offset', units='kHz')
            else:  # IQ
                plot_iq(plot_item, traces, amplitude_to_color,
                        pen_color, unit_mode, normalize, labels, bias,
                        dac_scale)
                iq_axis_labels(plot_item, unit_mode, normalize)
                square_axes(plot_item)

    arrange_plot_widgets(grid_layout, widget_cache[:num_plots], columns)
    for plot_widget in widget_cache[:num_plots]:
        plot_widget.show()

    # Update batch navigation
    total_batches = max(1, (len(names) + batch_size - 1) // batch_size)
    if prev_btn:
        prev_btn.setEnabled(current_batch > 0)
    if next_btn:
        next_btn.setEnabled(current_batch < total_batches - 1)
    if batch_label:
        batch_label.setText(f"{current_batch + 1} of {total_batches}")


# ---------------------------------------------------------------------------
# Per-resonator plotting helpers
# ---------------------------------------------------------------------------

def arrange_plot_widgets(grid: QtWidgets.QGridLayout, widgets: list,
                         columns: int = DEFAULT_SUBPLOT_COLUMNS) -> None:
    """Arrange equal-size subplots, clearing stale row and column stretches."""
    while grid.count():
        grid.takeAt(0)
    for row in range(grid.rowCount()):
        grid.setRowStretch(row, 0)
    for column in range(grid.columnCount()):
        grid.setColumnStretch(column, 0)
    columns = max(1, min(columns, len(widgets)))
    for index, widget in enumerate(widgets):
        row, column = divmod(index, columns)
        grid.addWidget(widget, row, column)
        grid.setRowStretch(row, 1)
        grid.setColumnStretch(column, 1)


def _new_subplot(on_resonator_double_click):
    """Create a subplot with double-click selection and zoom-box support."""
    view_box = ClickableViewBox()
    plot_widget = pg.PlotWidget(viewBox=view_box)
    plot_widget.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Expanding,
        QtWidgets.QSizePolicy.Policy.Expanding,
    )
    if on_resonator_double_click is not None:
        callback = _weakly(on_resonator_double_click)
        view_box.doubleClickedEvent.connect(
            lambda event, vb=view_box: _named_double_click(vb, event, callback()))
    return plot_widget


def _weakly(callback):
    """Wrap a callback, using a weak reference for bound methods.

    This avoids a reference cycle between a subplot and its parent panel.
    Plain functions are retained directly.
    """
    try:
        return weakref.WeakMethod(callback)
    except TypeError:
        return lambda: callback


def _named_double_click(view_box, event, callback):
    """Pass the subplot's resonator name to the callback and accept the event.

    Accepting the event prevents the view box's coordinate readout.
    """
    name = getattr(view_box, 'resonator_name', None)
    if name is None or callback is None:
        return
    callback(name)
    event.accept()


def add_legend(plot_item, pen_color):
    """Create or reuse the bottom-left legend."""
    plot_item.addLegend(
        offset=(10, -10),
        labelTextColor=legend_text_color(pen_color == theme_colors(True)[1]))


#: The translucent stroke over the sweep a resonator is biased at.
CHOSEN_TRACE_WIDTH = 2.5
CHOSEN_TRACE_ALPHA = 100


def _trace_pen(amplitude, direction, amplitude_to_color, pen_color):
    """Create a pen with amplitude colour and sweep-direction line style."""
    color = amplitude_to_color.get(amplitude, pen_color)
    return pg.mkPen(color=color, width=LINE_WIDTH, style=sweep_style(direction))


def _plot_trace(plot_item, x, y, amplitude, direction, amplitude_to_color,
                pen_color, *, chosen=False, name=None):
    """Plot a section, highlighting it with a wide overlay if selected."""
    curve = plot_item.plot(
        x, y,
        pen=_trace_pen(amplitude, direction, amplitude_to_color, pen_color),
        name=name)
    if chosen:
        color = pg.mkColor(amplitude_to_color.get(amplitude, pen_color))
        color.setAlpha(CHOSEN_TRACE_ALPHA)
        highlight = plot_item.plot(
            x, y,
            pen=pg.mkPen(color=color, width=LINE_WIDTH * CHOSEN_TRACE_WIDTH,
                         style=sweep_style(direction)))
        highlight.setProperty("bias_highlight", True)
    return curve


def _biased_at(bias, step) -> bool:
    """Return whether the step matches the resonator's bias step."""
    return bias is not None and step == bias.iteration


#: The bias frequency line's own style. Dashed, where a sweep is solid upward
#: and dotted downward, so the line is not read as a third direction.
BIAS_LINE_STYLE = QtCore.Qt.PenStyle.DashLine


def bias_legend_label(bias) -> str:
    """Name the bias line and its drive, in normalized DAC units."""
    return f"f_bias<br>amp={bias.amplitude:.2g}"


def _bias_frequency_line(plot_item, bias, sweep, amplitude_to_color, pen_color):
    """Draw a vertical line at the bias frequency."""
    offset = offset_khz(sweep, bias.frequency_hz)
    color = amplitude_to_color.get(bias.amplitude, pen_color)
    pen = pg.mkPen(color=color, width=LINE_WIDTH, style=BIAS_LINE_STYLE)
    plot_item.addLine(x=offset, pen=pen)
    if plot_item.legend is not None:
        legend_key(plot_item, bias_legend_label(bias), pen)


def _bias_point_marker(plot_item, bias, sweep, i_vals, q_vals,
                       amplitude_to_color, pen_color):
    """Mark the bias frequency on the displayed IQ loop.

    The position is interpolated from the displayed data after unit conversion
    and any normalization.
    """
    frequencies = np.asarray(sweep['frequencies'])
    order = np.argsort(frequencies)
    color = amplitude_to_color.get(bias.amplitude, pen_color)
    plot_item.plot(
        [np.interp(bias.frequency_hz, frequencies[order], np.asarray(i_vals)[order])],
        [np.interp(bias.frequency_hz, frequencies[order], np.asarray(q_vals)[order])],
        pen=None, symbol='o', symbolSize=9,
        symbolPen=pg.mkPen(color=color, width=2), symbolBrush=None)


def plot_magnitude(plot_item, traces, amplitude_to_color, pen_color,
                   unit_mode='dbm', normalize=False, legend_labels=None,
                   bias=None, dac_scale=None):
    """Plot |S21| against frequency offset for one resonator.

    Args:
        plot_item: PyQtGraph PlotItem
        traces: ``[(step, direction, amplitude, sweep), ...]``
        amplitude_to_color: Dict {amplitude: color}
        pen_color: Fallback pen color
        unit_mode: 'counts', 'dbm', or 'volts'
        normalize: Whether to state each sweep against the drive it was taken
            at, rather than as the power that came back
        legend_labels: Optional {(step, direction, amplitude): label}
        bias: Optional BiasFinding; its step gets a translucent wide overlay
            and its frequency gets a line
        dac_scale: the module's DAC full scale in dBm, which normalizing to
            volts or dB needs and normalizing to counts does not
    """
    # A legend for the bias line even when the colorbar is carrying the drives:
    # the line is the one thing on this plot that is not a measurement, and it
    # is also where a flagged point is marked.
    if legend_labels or bias is not None:
        add_legend(plot_item, pen_color)

    drawn = None
    for step, direction, amplitude, sweep in traces:
        counts = sweep['iq_counts']
        if len(counts) == 0:
            continue
        magnitude = UnitConverter.convert_amplitude(
            np.abs(counts), unit_mode, normalize=normalize,
            drive=amplitude, dac_scale=dac_scale)
        name = legend_labels.get((step, direction, amplitude)) if legend_labels else None
        _plot_trace(
            plot_item, offset_khz(sweep), magnitude, amplitude, direction,
            amplitude_to_color, pen_color,
            chosen=_biased_at(bias, step), name=name)
        drawn = sweep

    # Any drawn sweep will do: they are all centred on the same frequency, and
    # the line is a frequency.
    if bias is not None and drawn is not None:
        _bias_frequency_line(plot_item, bias, drawn, amplitude_to_color, pen_color)


#: Points per measured point when drawing a model curve. A fit evaluated on the
#: sweep's own frequencies is a polyline through the corners the fit saw, which
#: is not what the model looks like.
MODEL_OVERSAMPLE = 25


def _model_on_a_finer_grid(reader, sweep):
    """Evaluate a stored model on a finer frequency grid and return offsets in kHz."""
    frequencies = np.linspace(
        sweep['frequencies'][0], sweep['frequencies'][-1],
        MODEL_OVERSAMPLE * len(sweep['frequencies']))
    finer = {**sweep, 'frequencies': frequencies}
    return offset_khz(finer), reader(finer)


FIT_READERS = {
    'skewed': skewed_model_magnitude,
    'nonlinear': nonlinear_model_iq,
}


def model_in_counts(sweep, fit_model):
    """Return model offsets in kHz and values in the sweep's own counts.

    Skewed fits without normalization metadata use the default normalized
    convention. Nonlinear models already return counts.
    """
    offsets, model = _model_on_a_finer_grid(FIT_READERS[fit_model], sweep)
    if fit_model == 'skewed' and sweep['fits']['skewed'].get('normalized', True):
        model = model * np.abs(sweep['iq_counts'][-1])
    return offsets, model


#: How wide the model is drawn. Thinner than the measurement it lies on, so
#: that where the two agree the coloured line is still visible under it.
MODEL_LINE_WIDTH = 1

#: How faint the line at a fit's ``fr`` is. It marks where the model put the
#: resonance; it is not a thing that was measured, so it sits behind the two
#: lines that were.
FR_LINE_ALPHA = 120


def si(value: float, digits: int = 3) -> str:
    """Format a quality factor with an SI suffix."""
    if abs(value) >= 1e6:
        return f"{value / 1e6:.{digits}g}M"
    if abs(value) >= 1e3:
        return f"{value / 1e3:.{digits}g}k"
    return f"{value:.{digits}g}"


FIT_MEASURED_COLOR = "#3366CC"
FIT_RESONANCE_COLOR = "#CC6633"


def fit_axis_label(params: dict, fit_model: str) -> str:
    """Format a compact parameter summary for one fit."""
    names = ("fr", "Qi", "Qc") + (("a",) if fit_model == "nonlinear" else ())
    return "  ".join(f"{name}={params[name]:.1e}" for name in names
                     if params.get(name) is not None)


def fit_axis_medians(rows: list[tuple], fit_model: str) -> str:
    """Format median parameters for the displayed fits."""
    names = ("fr", "Qi", "Qc") + (("a",) if fit_model == "nonlinear" else ())
    summary = []
    for name in names:
        reported = [params[name] for _direction, _amplitude, params in rows
                    if params.get(name) is not None]
        values = [value for value in reported if np.isfinite(value)]
        if values:
            summary.append(f"{name}={np.median(values):.1e}")
        elif reported:
            summary.append(f"{name}=nan")
    return "med " + " ".join(summary)


def _plot_fit(plot_item: pg.PlotItem, traces: list[tuple], pen_color: str,
              fit_model: str) -> None:
    """Plot measured magnitudes and fitted models for one resonator.

    Both are normalized by the section's last measured IQ magnitude.
    Measurements are blue, models use a thinner foreground line, and fitted
    resonance frequencies are marked in orange. Line style indicates direction.
    If no usable fit is available, only the measurement is drawn.

    The top axis shows parameter values for one fit or medians for multiple
    fits. The tooltip lists values for each displayed fit.
    """
    fit_rows = []
    for _step, direction, amplitude, sweep in traces:
        counts = np.asarray(sweep['iq_counts'])
        if len(counts) == 0 or counts[-1] == 0:
            continue
        style = sweep_style(direction)
        plot_item.plot(
            offset_khz(sweep), np.abs(counts / counts[-1]),
            pen=pg.mkPen(color=FIT_MEASURED_COLOR, width=LINE_WIDTH, style=style))

        try:
            offsets, model = model_in_counts(sweep, fit_model)
        except (ValueError, KeyError):
            continue    # no fit of this model, or one that did not converge
        plot_item.plot(
            offsets, np.abs(model) / np.abs(counts[-1]),
            pen=pg.mkPen(color=pen_color, width=MODEL_LINE_WIDTH, style=style))
        _fr_line(plot_item, sweep, fit_model)
        params = ((sweep.get('fits') or {}).get(fit_model) or {}).get('params') or {}
        if fit_axis_label(params, fit_model):
            fit_rows.append((direction, amplitude, params))

    axis = plot_item.getAxis('top')
    axis.setStyle(showValues=False, tickLength=0)
    details = [f"{amplitude:.2g} {direction[0].upper()}: " +
               fit_axis_label(params, fit_model)
               for direction, amplitude, params in fit_rows]
    if len(fit_rows) > 1:
        axis_text = fit_axis_medians(fit_rows, fit_model)
    elif fit_rows:
        axis_text = fit_axis_label(fit_rows[0][2], fit_model)
    else:
        axis_text = ""
    axis.setLabel(text=axis_text)
    axis.setToolTip("\n".join(details))
    plot_item.showAxis('top', bool(fit_rows))


def _fr_line(plot_item, sweep, fit_model):
    """Mark the resonance frequency from this model."""
    params = ((sweep.get('fits') or {}).get(fit_model) or {}).get('params') or {}
    if params.get('fr') is None:
        return
    colour = pg.mkColor(FIT_RESONANCE_COLOR)
    colour.setAlpha(FR_LINE_ALPHA)
    plot_item.addLine(
        x=offset_khz(sweep, params['fr']),
        pen=pg.mkPen(color=colour, width=1, style=DOWNWARD_SWEEP_STYLE))


def _plot_bifurcation(
    plot_item: pg.PlotItem, traces: list[tuple], pen_color: str,
    bias: BiasFinding | None, settings: dict,
) -> None:
    """Plot pair strength and both thresholds against drive amplitude."""
    by_direction = {}
    for _step, direction, amplitude, sweep in traces:
        try:
            check = bifurcated_by_derivative(
                {direction: sweep},
                spike_prominence_factor=settings.get("spike_prominence_factor", 0.5),
                noise_gate_factor=settings.get("noise_gate_factor", 50.0),
            )
        except (ValueError, KeyError):
            continue
        by_direction.setdefault(direction, []).append((
            amplitude, check.metric["pair_strength"],
            check.diagnostics["shape_threshold"], check.diagnostics["noise_threshold"],
        ))
    for direction, rows in by_direction.items():
        values = np.asarray(sorted(rows)).T
        for y, colour, symbol in zip(
            values[1:],
            ("#3366CC", "#CC6633", "#339966"), ("o", "t", "s"),
        ):
            plot_item.plot(values[0], y, symbol=symbol, symbolSize=6,
                           symbolBrush=colour, symbolPen=colour,
                           pen=pg.mkPen(colour, width=1.5,
                                        style=sweep_style(direction)))
    if bias is not None and by_direction:
        pen = pg.mkPen(pen_color, style=QtCore.Qt.PenStyle.DotLine)
        plot_item.addLine(x=bias.amplitude, pen=pen)


def legend_key(plot_item, name: str, pen) -> None:
    """Add a labelled line sample without drawing another curve."""
    plot_item.legend.addItem(pg.PlotDataItem(pen=pen), name)


def hysteresis_limit_label(settings: dict) -> str:
    """Text for the limit line shared by all hysteresis subplots."""
    limit = settings.get("max_discrepancy", 0.1)
    units = ("dip depth" if settings.get("compare", "magnitude") == "magnitude"
             else "loop radius")
    return f"Limit: {limit:g} × {units}"


def _plot_hysteresis(
    plot_item: pg.PlotItem, traces: list[tuple], amplitude_to_color: dict,
    pen_color: str, bias: BiasFinding | None, settings: dict,
    legend_labels: dict | None = None,
) -> None:
    """Draw the hysteresis detector's separation curve for each amplitude."""
    compare = settings.get("compare", "magnitude")
    limit = settings.get("max_discrepancy", 0.1)
    divisor = limit if limit > 0 else 1.0
    units = "dip depth" if compare == "magnitude" else "loop radius"
    ylabel = "Up/down difference / limit" if limit > 0 else f"Up/down difference / {units}"
    plot_item.setLabel('left', ylabel)
    if legend_labels:
        add_legend(plot_item, pen_color)
    pairs = {}
    for step, direction, amplitude, sweep in traces:
        pairs.setdefault(step, {})[direction] = sweep
    drawn = False
    for step, pair in pairs.items():
        try:
            frequencies, separation = hysteresis_separation(pair, compare=compare)
        except (ValueError, KeyError):
            continue
        sweep = pair["upward"]
        amplitude = sweep["sweep_amplitude"]
        label = legend_labels.get((step, "upward", amplitude)) if legend_labels else None
        _plot_trace(
            plot_item,
            offset_khz(sweep, frequencies),
            separation / divisor, amplitude, "upward", amplitude_to_color,
            pen_color, chosen=_biased_at(bias, step), name=label)
        drawn = True
    pen = pg.mkPen(color=pen_color, width=1, style=DOWNWARD_SWEEP_STYLE)
    plot_item.addLine(y=limit / divisor, pen=pen)
    if not drawn:
        note = pg.TextItem("No usable up/down pairs", color=pen_color)
        plot_item.addItem(note)
    plot_item.getViewBox().setLimits(yMin=0)


#: The two components of the arc speed, under the line whose magnitude they
#: make. Green and red rather than the panel's usual I/Q blue and orange: those
#: two mean measured I and Q on the IQ tab, and these are their derivatives.
#: Neither is a ``TABLEAU10_COLORS`` entry, which is what a drive is drawn in
#: when there are few enough of them to have distinct colours -- the green in
#: that list is the third drive's -- and inferno, which carries the drives
#: above that, has no green at all and no red this bright.
DERIVATIVE_COLORS = {"dI/df": "#00B050", "dQ/df": "#FF2D2D"}

#: How wide a component is drawn, against the arc speed over it. Thin, because
#: the speed is the quantity the method maximizes and the components are what
#: it is made of.
DERIVATIVE_LINE_WIDTH = 1


def _plot_bias_frequency(plot_item, traces, pen_color, bias):
    """Plot IQ derivatives and arc speed with the selected bias frequency.

    The default bias-frequency method selects the maximum arc speed.
    The bias marker shows the final frequency after distance-limit handling
    and tone-grid quantization. Only sections supplied by the caller are drawn.
    """
    for _step, direction, _amplitude, sweep in traces:
        try:
            frequencies, dI_df, dQ_df = iq_derivatives(sweep)
            _same, speed = iq_arc_speed(sweep)
        except (ValueError, KeyError):
            continue        # too short or too degenerate to differentiate
        offsets = offset_khz(sweep, frequencies)
        style = sweep_style(direction)
        for label, values in (("dI/df", dI_df), ("dQ/df", dQ_df)):
            plot_item.plot(
                offsets, values,
                pen=pg.mkPen(color=DERIVATIVE_COLORS[label],
                             width=DERIVATIVE_LINE_WIDTH, style=style))
        plot_item.plot(offsets, speed,
                       pen=pg.mkPen(color=pen_color, width=LINE_WIDTH,
                                    style=style))

    if bias is not None and traces:
        _bias_frequency_line(plot_item, bias, traces[0][3], {}, pen_color)


def plot_iq(plot_item, traces, amplitude_to_color, pen_color,
            unit_mode='dbm', normalize=False, legend_labels=None, bias=None,
            dac_scale=None):
    """Plot the IQ loops of one resonator.

    Args:
        plot_item: PyQtGraph PlotItem
        traces: ``[(step, direction, amplitude, sweep), ...]``
        amplitude_to_color: Dict {amplitude: color}
        pen_color: Fallback pen color
        unit_mode: 'counts' draws raw IQ, anything else the entry's volts
        normalize: Whether to divide each loop by the drive it was taken at
        legend_labels: Optional {(step, direction, amplitude): label}
        bias: Optional BiasFinding; its step gets a translucent wide overlay
            and the point the tone sits at is marked on it
        dac_scale: the module's DAC full scale in dBm, which normalizing volts
            needs and normalizing counts does not

    A loop's axis is I, not frequency, so the bias frequency cannot be a
    vertical line here as it is on the magnitude plot. It is the point of the
    loop the tone will sit on, which is what the marker is.

    If normalization is enabled and the required drive metadata are available,
    each loop is divided by its own drive amplitude. This allows responses
    measured at different drive amplitudes to be compared.
    """
    if legend_labels:
        add_legend(plot_item, pen_color)

    for step, direction, amplitude, sweep in traces:
        iq = sweep_iq(sweep, unit_mode)
        if len(iq) == 0:
            continue

        i_vals, q_vals = np.real(iq), np.imag(iq)
        if normalize and UnitConverter.can_normalize(
                iq_unit_mode(unit_mode), amplitude, dac_scale):
            divisor = (amplitude if iq_unit_mode(unit_mode) == 'counts'
                       else convert_dacunits_to_volts(amplitude, dac_scale))
            i_vals, q_vals = i_vals / divisor, q_vals / divisor

        chosen = _biased_at(bias, step)
        name = legend_labels.get((step, direction, amplitude)) if legend_labels else None
        _plot_trace(
            plot_item, i_vals, q_vals, amplitude, direction,
            amplitude_to_color, pen_color, chosen=chosen, name=name)

        if chosen:
            _bias_point_marker(plot_item, bias, sweep, i_vals, q_vals,
                               amplitude_to_color, pen_color)


def create_amplitude_color_map(amplitude_values, dark_mode):
    """
    Create a color mapping for drive amplitudes.

    Uses TABLEAU10_COLORS for few amplitudes, colormap for many.

    Args:
        amplitude_values: Iterable of amplitude values
        dark_mode: Boolean for theme

    Returns:
        Dict mapping amplitude values to colors
    """
    sorted_amplitudes = sorted(set(amplitude_values))
    num_amps = len(sorted_amplitudes)

    if num_amps == 0:
        return {}

    amplitude_to_color = {}
    cmap_name = COLORMAP_CHOICES.get("AMPLITUDE_SWEEP", "inferno")
    use_cmap = pg.colormap.get(cmap_name) if cmap_name else None

    for amp_idx, amp_val in enumerate(sorted_amplitudes):
        if num_amps <= AMPLITUDE_COLORMAP_THRESHOLD:
            color = TABLEAU10_COLORS[amp_idx % len(TABLEAU10_COLORS)]
        else:
            if use_cmap:
                # As a QColor rather than the RGBA array the colormap hands
                # back by default: a scatter plot reads an array of colour
                # components as one pen per point.
                map_value = amplitude_cmap_position(
                    amp_idx / max(1, num_amps - 1), dark_mode)
                color = use_cmap.map(map_value, mode=pg.ColorMap.QCOLOR)
            else:
                color = TABLEAU10_COLORS[amp_idx % len(TABLEAU10_COLORS)]

        amplitude_to_color[amp_val] = color

    return amplitude_to_color
