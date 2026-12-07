#!/usr/bin/env python3
"""Magnitude and IQ panels for one module's multisweep output.

Select traces with names, iterations and directions; batchlen=None draws one
figure. Titles use file_metadata["path"] when available. color_unit chooses
"normalized" (the default) or "dbm"; all batches share the same colour scale.
Edit the trace loop in either plotting function to customize that view.
"""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.colorbar import Colorbar
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogFormatter

from rfmux.core.resonators import ResonatorCatalog
from rfmux.core.transferfunctions import convert_dacunits_to_dbm, convert_roc_to_dbm
from rfmux.tuning import collect_amplitude_iterations_for, find_iteration_matching_amplitude

__all__ = [
    "AMPLITUDE_CMAP",
    "BATCH_SIZE",
    "DIRECTION_LINESTYLES",
    "PLOT_STYLE",
    "amplitude_mappable",
    "amplitude_colorbar",
    "offset_khz",
    "sweep_iq",
    "section_names",
    "panels_per_row",
    "square_axes",
    "plot_magnitude_panels",
    "plot_iq_panels",
]


# Use the middle of the colormap to avoid black and pale yellow endpoints.
AMPLITUDE_CMAP = LinearSegmentedColormap.from_list(
    "gnuplot_truncated", plt.cm.gnuplot(np.linspace(0.15, 0.85, 256))
)

# Direction as line style, so colour is left to mean amplitude and nothing
# else. Anything not listed here falls back to dotted.
DIRECTION_LINESTYLES = {"upward": "-", "downward": "--"}
FALLBACK_LINESTYLE = ":"

# Resonators per figure.
BATCH_SIZE = 50

# Schedule arithmetic can perturb a DAC fraction by a few last-place bits. A
# relative comparison does not turn that into a large absolute window for the
# small amplitudes used here.
BIAS_AMPLITUDE_RTOL = 1e-6
TRACE_LINEWIDTH = 1.5
BIAS_TRACE_LINEWIDTH = 3.5
BIAS_COLOUR = "0.15"

# Applied per figure through plt.rc_context.
PLOT_STYLE = {
    "font.size": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 14,
    "axes.grid": True,
    # Show absolute tick values.
    "axes.formatter.useoffset": False,
    "axes.formatter.use_mathtext": True,
    # Use a shared exponent for large or small values.
    "axes.formatter.limits": (-3, 3),
}


def _decimal_amplitude(value: float, position: float | None = None) -> str:
    """Format a DAC fraction with four significant digits and no exponent."""
    return np.format_float_positional(
        value, precision=4, unique=False, fractional=False, trim="-",
    )


class _DecimalLogFormatter(LogFormatter):
    def __call__(self, value: float, position: float | None = None) -> str:
        # Preserve Matplotlib's minor-label selection across wide log ranges.
        return _decimal_amplitude(value) if super().__call__(value, position) else ""


def amplitude_colorbar(
    fig: plt.Figure, mappable: plt.cm.ScalarMappable, **kwargs,
) -> Colorbar:
    """Draw a normalized-amplitude colourbar with decimal tick labels."""
    bar = fig.colorbar(mappable, format=FuncFormatter(_decimal_amplitude), **kwargs)
    if isinstance(mappable.norm, LogNorm):
        bar.minorformatter = _DecimalLogFormatter()
    return bar


def amplitude_mappable(amplitudes, cmap=AMPLITUDE_CMAP):
    """Return a ScalarMappable for drive amplitudes, usable with ``fig.colorbar``.

    Use ``.to_rgba(amplitude)`` for each trace. The scale is logarithmic for
    positive amplitudes and linear otherwise.
    """
    low, high = min(amplitudes), max(amplitudes)
    if high <= low:
        # Widen the range for identical amplitudes so their colours map near
        # the centre of the colour scale.
        low, high = low * 0.9, high * 1.1
    norm = LogNorm(vmin=low, vmax=high) if low > 0 else Normalize(vmin=low, vmax=high)
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)


def offset_khz(sweep):
    """Return frequency offsets from the sweep centre in kHz."""
    return (sweep["frequencies"] - sweep["original_center_frequency"]) / 1e3


def sweep_iq(sweep, normalize=True):
    """Return readout counts, optionally divided by the drive's DAC fraction."""
    if normalize:
        return sweep["iq_counts"] / sweep["sweep_amplitude"]
    return sweep["iq_counts"]


def section_names(ms_module_output):
    """Read section names from one module's multisweep output."""
    try:
        iterations = ms_module_output["results"]
    except (TypeError, KeyError):
        keys = (list(ms_module_output) if isinstance(ms_module_output, dict)
                else type(ms_module_output).__name__)
        raise TypeError(
            "Expected one module's multisweep output — the value of "
            "multisweep_output[module_id] — rather than the whole output "
            f"keyed by module identifier. Got {keys}. If the output contains "
            "only one module, pass multisweep_output[list(multisweep_output)[0]]."
        ) from None

    for by_direction in iterations.values():
        for sections in by_direction.values():
            return list(sections)
    return []


def _as_list(value):
    """Return a list of selected values, or None for all values."""
    if value is None:
        return None
    if isinstance(value, (str, int, np.integer)):
        return [value]
    return list(value)


def _collect_traces(ms_module_output: dict, names, iterations, directions) -> dict:
    """Collect selected sweeps by resonator, retaining their direction."""
    measured_names = section_names(ms_module_output)
    names = measured_names if names is None else _as_list(names)
    at_bias = isinstance(iterations, str) and iterations == "bias"
    bias_catalog = {}
    if at_bias:
        report = ms_module_output.get("bias_report")
        if report is None or report.get("catalog") is None:
            raise ValueError('iterations="bias" requires a bias_report; run find_bias_points first.')
        bias_catalog = report["catalog"]["resonators"]
    iterations = None if at_bias else _as_list(iterations)
    directions = _as_list(directions)
    records = {}
    for name in names:
        records[name] = []
        measured = collect_amplitude_iterations_for(ms_module_output, name)
        if at_bias:
            bias = bias_catalog.get(name, {}).get("bias")
            if bias is None or bias.get("amplitude") is None:
                raise ValueError(f"{name} has no reported bias amplitude.")
            amplitude = bias["amplitude"]
            matched, step = find_iteration_matching_amplitude(ms_module_output, name, amplitude)
            measured = {step: matched}
        for step in measured:
            if iterations is not None and step not in iterations:
                continue
            for direction in measured[step]:
                if directions is None or direction in directions:
                    sweep = measured[step][direction]
                    if at_bias and not np.isclose(sweep["sweep_amplitude"], amplitude,
                                                   rtol=BIAS_AMPLITUDE_RTOL, atol=0):
                        raise ValueError(f"{name} has no sweep matching its reported bias amplitude {amplitude:g}.")
                    records[name].append(dict(sweep, sweep_direction=direction))
        if not records[name]:
            del records[name]
    if not records:
        raise ValueError("No sweeps to plot for the selected names, iterations and directions.")
    return records


def panels_per_row(count, few=5, many=7):
    """Choose a column count from the number of panels."""
    if count > 30:
        return many
    if count < 10:
        return count
    return few


def square_axes(panel):
    """Use equal data scales for I and Q without fixing the axes box."""
    panel.set_aspect("equal", adjustable="datalim")
    # A square panel is narrower than the default tick count assumes, and at
    # this type size the labels run into each other.
    panel.locator_params(axis="both", nbins=5)


def _batches(items, batchlen):
    """Split items into batches; if batchlen is zero or None, return one batch."""
    if not batchlen or batchlen >= len(items):
        return [items]
    return [items[start:start + batchlen] for start in range(0, len(items), batchlen)]


def _titled(fig, text):
    """Wrap the figure title and reserve space above the panel titles."""
    # Wrapped to roughly what the figure is wide enough to hold at the title's
    # type size: a one-panel figure is only a few inches across, and an
    # unwrapped title simply runs off both ends of it.
    columns = max(24, int(fig.get_figwidth() / 0.16))
    lines = textwrap.wrap(text, columns) or [text]
    band = (0.3 + 0.32 * len(lines)) / fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - band))
    fig.suptitle("\n".join(lines), y=1 - band / 2, va="center")


def _panel_grid(count, ncols, panel_size):
    """Create a panel grid, hide spare axes, and return figure, axes and panels."""
    nrows = -(-count // ncols)  # ceiling division, no import needed
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        constrained_layout=True,
        squeeze=False,
    )
    panels = axes.ravel()
    for spare in panels[count:]:
        spare.set_visible(False)
    return fig, axes, panels[:count]


def _colours(records: dict, color_unit: str, dac_scale: float | None):
    """Return a shared colour scale for all selected sections and batches."""
    if color_unit not in ("normalized", "dbm"):
        raise ValueError("color_unit must be 'dbm' or 'normalized'")
    values = []
    for name in records:
        for sweep in records[name]:
            amplitude = sweep["sweep_amplitude"]
            if color_unit == "dbm":
                if dac_scale is None or not np.isfinite(dac_scale):
                    raise ValueError("dBm colours require a finite dac_scale_dbm; use color_unit='normalized'.")
                if not np.isfinite(amplitude) or amplitude <= 0:
                    raise ValueError("dBm colours require a finite, positive amplitude.")
                amplitude = convert_dacunits_to_dbm(amplitude, dac_scale)
            values.append(amplitude)
    if color_unit == "normalized":
        return amplitude_mappable(values)
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 1, high + 1
    return plt.cm.ScalarMappable(norm=Normalize(low, high), cmap=AMPLITUDE_CMAP)


def _filename(ms_module_output: dict, title: str | None) -> str:
    if title is not None:
        return title
    path = ms_module_output.get("file_metadata", {}).get("path")
    return Path(path).name if path else "Unsaved multisweep"


def _legend(fig: plt.Figure, directions: list, bias_frequency: bool = False,
            bias_amplitude: bool = False) -> None:
    handles = []
    if len(directions) > 1:
        for direction in directions:
            handles.append(Line2D([], [], color="0.3", label=direction,
                                  ls=DIRECTION_LINESTYLES.get(direction, FALLBACK_LINESTYLE)))
    if bias_frequency:
        handles.append(Line2D([], [], color=BIAS_COLOUR, lw=2, ls="--",
                              label="new bias frequency"))
    if bias_amplitude:
        handles.append(Line2D([], [], color="0.3", lw=BIAS_TRACE_LINEWIDTH,
                              label="trace at new bias amplitude"))
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))


def plot_magnitude_panels(
    ms_module_output: dict, names=None, iterations=None,
    directions=("upward", "downward"), normalize: bool = True,
    ncols: int | None = None, panel_size: tuple = (7.0, 5.0),
    title: str | None = None, batchlen: int | None = BATCH_SIZE,
    show_bias_frequency: bool = True, highlight_bias_amplitude: bool = True,
    xlim_khz: tuple | None = None, color_unit: str = "normalized",
) -> None:
    """Plot drive-referenced dB, or received dBm with normalize=False.

    Names, iterations, and directions accept one value or a list. If None,
    all are included. With ``iterations="bias"``, each resonator's reported
    bias amplitude is matched to a measured step with relative tolerance
    1e-6. A missing report or unmatched amplitude raises ValueError.

    If ``batchlen`` is None, all resonators are plotted in one figure.
    ``color_unit`` sets the colourbar units: normalized DAC amplitude or
    drive power in dBm. Bias annotations are taken from the saved report.
    """
    records = _collect_traces(ms_module_output, names, iterations, directions)
    dac_scale = ms_module_output.get("dac_scale_dbm")
    if normalize and (dac_scale is None or not np.isfinite(dac_scale)):
        raise ValueError("Drive-referenced dB requires a finite dac_scale_dbm; use normalize=False.")
    colors = _colours(records, color_unit, dac_scale)
    catalog = {}
    report = ms_module_output.get("bias_report")
    if report is not None and report.get("catalog") is not None:
        for resonator in ResonatorCatalog.from_dict(report["catalog"]):
            catalog[resonator.name] = resonator.bias

    names = list(records)
    batch_size = batchlen or len(names)
    columns = min(ncols or panels_per_row(min(batch_size, len(names))), len(names))
    for start in range(0, len(names), batch_size):
        batch = names[start:start + batch_size]
        with plt.rc_context(PLOT_STYLE):
            fig, axes, panels = _panel_grid(len(batch), columns, panel_size)
            directions_drawn = []
            frequency_marked = False
            amplitude_marked = False
            for index in range(len(batch)):
                name = batch[index]
                ax = panels[index]
                bias = catalog.get(name)
                for sweep in records[name]:
                    amplitude = sweep["sweep_amplitude"]
                    magnitude = convert_roc_to_dbm(np.abs(sweep["iq_counts"]))
                    if normalize:
                        if not np.isfinite(amplitude) or amplitude <= 0:
                            raise ValueError("Drive normalization requires a finite, positive amplitude.")
                        magnitude -= convert_dacunits_to_dbm(amplitude, dac_scale)
                    value = amplitude
                    if color_unit == "dbm":
                        value = convert_dacunits_to_dbm(amplitude, dac_scale)
                    highlight = (highlight_bias_amplitude and bias is not None
                                 and np.isclose(amplitude, bias.amplitude,
                                                rtol=BIAS_AMPLITUDE_RTOL, atol=0))
                    direction = sweep["sweep_direction"]
                    ax.plot(offset_khz(sweep), magnitude, color=colors.to_rgba(value),
                            ls=DIRECTION_LINESTYLES.get(direction, FALLBACK_LINESTYLE),
                            lw=BIAS_TRACE_LINEWIDTH if highlight else TRACE_LINEWIDTH,
                            zorder=2 if highlight else 1)
                    amplitude_marked |= highlight
                    if direction not in directions_drawn:
                        directions_drawn.append(direction)
                center = records[name][0]["original_center_frequency"]
                if show_bias_frequency and bias is not None:
                    ax.axvline((bias.frequency_hz - center) / 1e3,
                               color=BIAS_COLOUR, lw=2, ls="--", zorder=3)
                    frequency_marked = True
                ax.set_title(f"{name}  {center / 1e6:.3f} MHz")
                ax.set_xlabel("$f - f_\\mathrm{centre}$ [kHz]")
                ax.set_ylabel("|S21| [dB, drive-referenced]" if normalize else "received power [dBm]")
                if xlim_khz is not None:
                    ax.set_xlim(xlim_khz)
            _legend(fig, directions_drawn, frequency_marked, amplitude_marked)
            if color_unit == "dbm":
                fig.colorbar(colors, ax=axes, label="Sweep drive power [dBm]")
            else:
                amplitude_colorbar(fig, colors, ax=axes, label="Sweep drive amplitude [normalized DAC units]")
            _titled(fig, _filename(ms_module_output, title))
            plt.show()


def plot_iq_panels(
    ms_module_output: dict, names=None, iterations=None,
    directions=("upward", "downward"), normalize: bool = True,
    ncols: int | None = None, panel_size: tuple = (6.0, 6.0),
    title: str | None = None, batchlen: int | None = BATCH_SIZE,
    color_unit: str = "normalized",
) -> None:
    """Plot IQ loops in counts, divided by DAC amplitude if normalize=True.

    Selection, batching and colour options match plot_magnitude_panels,
    including iterations="bias" for each resonator's reported bias amplitude.
    """
    records = _collect_traces(ms_module_output, names, iterations, directions)
    dac_scale = ms_module_output.get("dac_scale_dbm")
    colors = _colours(records, color_unit, dac_scale)
    names = list(records)
    batch_size = batchlen or len(names)
    columns = min(ncols or panels_per_row(min(batch_size, len(names))), len(names))
    for start in range(0, len(names), batch_size):
        batch = names[start:start + batch_size]
        with plt.rc_context(PLOT_STYLE):
            fig, axes, panels = _panel_grid(len(batch), columns, panel_size)
            directions_drawn = []
            for index in range(len(batch)):
                name = batch[index]
                ax = panels[index]
                for sweep in records[name]:
                    iq = sweep_iq(sweep, normalize)
                    value = sweep["sweep_amplitude"]
                    if color_unit == "dbm":
                        value = convert_dacunits_to_dbm(value, dac_scale)
                    direction = sweep["sweep_direction"]
                    ax.plot(iq.real, iq.imag, color=colors.to_rgba(value),
                            ls=DIRECTION_LINESTYLES.get(direction, FALLBACK_LINESTYLE),
                            lw=TRACE_LINEWIDTH)
                    if direction not in directions_drawn:
                        directions_drawn.append(direction)
                center = records[name][0]["original_center_frequency"]
                ax.set_title(f"{name}  {center / 1e6:.3f} MHz")
                units = "counts / DAC amplitude" if normalize else "counts"
                ax.set_xlabel(f"I [{units}]", labelpad=28)
                ax.set_ylabel(f"Q [{units}]")
                square_axes(ax)
            _legend(fig, directions_drawn)
            if color_unit == "dbm":
                fig.colorbar(colors, ax=axes, label="Sweep drive power [dBm]")
            else:
                amplitude_colorbar(fig, colors, ax=axes, label="Sweep drive amplitude [normalized DAC units]")
            _titled(fig, _filename(ms_module_output, title))
            plt.show()
