#!/usr/bin/env python3
"""Plot fitted models from one module's multisweep.

Fits are read from each sweep entry's ``fits`` dict::

    from rfmux.tuning import fit_sweeps
    import example_plotting_fits as fitplots

    ms_module_output = multisweep_output[crs.module[1].index()]
    fit_sweeps(ms_module_output, at_bias=True)
    fitplots.plot_fit_panels(ms_module_output, model="skewed", at_bias=True)
    q_summary = fitplots.plot_fit_histograms(
        ms_module_output, model="skewed", directions="upward")
    q_summary["Qr"]["median"]

Skewed and nonlinear models use magnitude versus frequency; circle fits use
IQ counts. For failed fits, the measured data and failure reason are displayed. Each call
plots one sweep direction. Style is applied per figure; ``batchlen=None``
puts all resonators in one figure. Titles use the saved filename.
Magnitude panels default to drive-referenced dB; normalize=False shows received
dBm. Circle fits stay in raw IQ counts. For skewed fits made with
fit_sweeps(normalize=False), the stored normalization metadata selects the scale.
The histogram figure shows accepted skewed or nonlinear fits: resonant
frequency coloured by Qr, then log-scale Qr, Qc and Qi distributions.
Nonlinear fits add a logarithmic histogram of positive ``a`` values.
"""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.colorbar import Colorbar
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogFormatter

from rfmux.core.transferfunctions import convert_roc_to_dbm, convert_dacunits_to_dbm
from rfmux.tuning import (
    collect_amplitude_iterations_for,
    collect_fit_params,
    find_iteration_matching_amplitude,
    nonlinear_model_iq,
    skewed_model_magnitude,
)
from rfmux.tuning.fits import BIFURCATION_A

__all__ = [
    "AMPLITUDE_CMAP",
    "BATCH_SIZE",
    "MEASURED_COLOUR",
    "PLOT_STYLE",
    "amplitude_mappable",
    "amplitude_colorbar",
    "model_on_a_finer_grid",
    "offset_khz",
    "panels_per_row",
    "plot_fit_panels",
    "plot_fit_histograms",
    "square_axes",
]


# Applied per figure through plt.rc_context.
PLOT_STYLE = {
    "font.size": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 14,
    "axes.grid": True,
    # A Q of 3e5 or an axis of raw IQ counts otherwise reads as six digits per
    # tick, or picks a different exponent in each panel of the same figure.
    "axes.formatter.useoffset": False,
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 3),
}

# Resonators per figure.
BATCH_SIZE = 50

# Avoid the dark and pale endpoints of the colormap.
AMPLITUDE_CMAP = LinearSegmentedColormap.from_list(
    "gnuplot_truncated", plt.cm.gnuplot(np.linspace(0.15, 0.85, 256))
)

# Single-step plots distinguish data and model by colour.
MEASURED_COLOUR = "0.45"
FIT_COLOUR = "crimson"

def panels_per_row(count, few=5, many=7):
    """Choose a column count from the number of panels."""
    if count > 30:
        return many
    if count < 10:
        return count
    return few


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
        low, high = low * 0.9, high * 1.1
    norm = LogNorm(vmin=low, vmax=high) if low > 0 else Normalize(vmin=low, vmax=high)
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)


def offset_khz(entry, frequencies=None):
    """Return frequency offsets from the sweep centre in kHz."""
    if frequencies is None:
        frequencies = entry["frequencies"]
    return (np.asarray(frequencies) - entry["original_center_frequency"]) / 1e3


def square_axes(panel):
    """Use equal data scales for I and Q without fixing the axes box."""
    panel.set_aspect("equal", adjustable="datalim")
    # A square panel is narrower than the default tick count assumes, and at
    # this type size the labels run into each other.
    panel.locator_params(axis="both", nbins=5)


def model_on_a_finer_grid(reader, entry, oversample=25):
    """Return frequencies and model values evaluated on a denser sweep grid."""
    frequencies = np.linspace(
        entry["frequencies"][0],
        entry["frequencies"][-1],
        oversample * len(entry["frequencies"]),
    )
    return frequencies, reader({**entry, "frequencies": frequencies})


def _as_list(value):
    if value is None:
        return None
    if isinstance(value, (str, int, np.integer)):
        return [value]
    return list(value)


def _collect(ms_module_output: dict, names, iterations, direction: str,
             at_bias: bool = False) -> dict:
    """Return selected sweep sections as ``{name: {step: section}}``."""
    if "results" not in ms_module_output:
        raise TypeError("Pass one module's multisweep output.")
    if names is None:
        names = []
        for step in ms_module_output["results"].values():
            for sweeps in step.values():
                for name in sweeps:
                    if name not in names:
                        names.append(name)
    else:
        names = _as_list(names)
    iterations = _as_list(iterations)
    records = {}
    for name in names:
        selected = {}
        measured = collect_amplitude_iterations_for(ms_module_output, name)
        bias_step = (find_iteration_matching_amplitude(ms_module_output, name)[1]
                     if at_bias else None)
        for step in measured:
            if at_bias and step != bias_step:
                continue
            if iterations is not None and step not in iterations:
                continue
            if direction in measured[step]:
                selected[step] = measured[step][direction]
        if selected:
            records[name] = selected
    if not records:
        raise ValueError("No sweeps match the selected names, iterations and direction.")
    return records


def _filename(ms_module_output: dict, title: str | None) -> str:
    if title is not None:
        return title
    path = ms_module_output.get("file_metadata", {}).get("path")
    return Path(path).name if path else "Unsaved multisweep"


def plot_fit_histograms(
    ms_module_output: dict, *, model: str = "skewed", iterations=None, directions=None,
    spread: str = "stddev", percentiles: tuple[float, float] = (16, 84),
    x_limits: tuple[float, float] = (1e3, 1e6), title: str | None = None,
) -> dict[str, dict]:
    """Plot fitted frequencies and parameter distributions for one module.

    ``iterations`` and ``directions`` accept one value, multiple values, or
    None for all. Only accepted fits are plotted. ``x_limits`` sets the shared
    Q histogram range and Qr colour scale. Positive nonlinear ``a`` values
    up to 1 are plotted on a logarithmic axis.

    The returned dictionary contains each parameter's median, spread,
    ``spread_kind``, plotted count ``n``, and total accepted fit count before
    axis limits. By default, spread is the standard deviation. With
    ``spread="percentile"``, it is the interval at the requested
    ``percentiles``. Median and spread are None when no valid values remain.
    """
    rows = collect_fit_params(
        ms_module_output, model, iterations=iterations, directions=directions,
    )
    rows = [row for row in rows if row["failed_because"] is None]
    if not rows:
        raise ValueError(f"No accepted {model} fits to plot.")
    if spread not in ("stddev", "percentile", "percentiles"):
        raise ValueError("spread must be 'stddev' or 'percentile'.")
    spread_kind = "stddev" if spread == "stddev" else "percentile"

    params = ("Qr", "Qc", "Qi") + (("a",) if model == "nonlinear" else ())
    values_by_param = {}
    for param in params:
        values = np.asarray([row["params"].get(param, np.nan) for row in rows])
        lower, upper = (0., 1.) if param == "a" else x_limits
        above_lower = values > lower if param == "a" else values >= lower
        values_by_param[param] = values[np.isfinite(values) & above_lower &
                                         (values <= upper)]
    summaries = {}

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(params) + 1,
                                 figsize=(5 * (len(params) + 1), 4.5),
                                 constrained_layout=True)
        ordered = sorted(rows, key=lambda row: row["params"]["fr"])
        frequencies = np.asarray([row["params"]["fr"] / 1e6 for row in ordered])
        qr = np.asarray([row["params"].get("Qr", np.nan) for row in ordered])
        axes[0].scatter(np.arange(len(rows)), frequencies, color="0.5", s=18)
        finite = np.isfinite(qr) & (qr > 0)
        if finite.any():
            points = axes[0].scatter(
                np.flatnonzero(finite), frequencies[finite], c=qr[finite],
                cmap="viridis", norm=LogNorm(*x_limits, clip=True), s=18,
            )
            fig.colorbar(points, ax=axes[0], label="Qr")
        axes[0].set(title="Resonant frequency", xlabel="Frequency rank", ylabel="fr [MHz]")

        for index, param in enumerate(params, start=1):
            ax = axes[index]
            values = values_by_param[param]
            limits = x_limits
            if param == "a":
                lower = 1e-3
                if values.size:
                    lower = 10 ** (np.floor(np.log10(values.min())) - 1)
                limits = (lower, 1.)
            summary = {"median": None, "spread": None, "spread_kind": spread_kind,
                       "n": len(values), "total": len(rows)}
            summaries[param] = summary
            count = f"N={len(values)}"
            if len(values) < len(rows):
                count += f" (of total {len(rows)})"
            ax.set(title=param, xlabel=param, ylabel="Fits", xscale="log",
                   xlim=limits)
            if param == "a":
                ax.axvline(BIFURCATION_A, color="C2", linestyle="--",
                           label=f"Bifurcation limit: {BIFURCATION_A:.2f}")
            if not values.size:
                ax.plot([], [], color="none", label=count)
                ax.legend(fontsize=10)
                continue
            edges = np.geomspace(*limits, 31)
            counts, _ = np.histogram(values, bins=edges)
            ax.stairs(counts, edges, color="C0", linewidth=2)
            median = float(np.median(values))
            summary["median"] = median
            if spread != "stddev":
                lower, upper = np.percentile(values, percentiles)
                summary["spread"] = (float(lower), float(upper))
                label = (f"median: {median:.1e}\nP{percentiles[0]:g}–P{percentiles[1]:g}: "
                         f"{lower:.1e}–{upper:.1e}")
            else:
                summary["spread"] = float(np.std(values))
                label = f"median: {median:.1e}\nstd: {summary['spread']:.0e}"
            ax.axvline(median, color="C3", linestyle="--", label=f"{label}\n{count}")
            ax.legend(fontsize=10)
        fig.suptitle(_filename(ms_module_output, title))
        plt.show()
    return summaries


def plot_fit_panels(
    ms_module_output: dict, model: str = "skewed", names=None,
    iterations=None, direction: str = "upward", oversample: int = 25,
    ncols: int | None = None, panel_size: tuple | None = None,
    title: str | None = None, batchlen: int | None = BATCH_SIZE,
    normalize: bool = True, skewed_normalized: bool = True,
    at_bias: bool = False,
) -> None:
    """Overlay measured points and fitted curves, one resonator per panel.

    Names and iterations accept one value or a list. If ``batchlen`` is None,
    all resonators are plotted in one figure. With ``at_bias=True``, the step
    closest to each resonator's recorded catalog bias amplitude is selected.
    Only sections matching the other supplied filters are included.

    Magnitudes are displayed relative to drive power in dB, or as received
    power in dBm if ``normalize=False``. Circle fits are always shown in counts.
    For skewed fits without normalization metadata, ``skewed_normalized``
    specifies the convention; stored metadata takes precedence.
    """
    if model not in ("skewed", "nonlinear", "circle"):
        raise ValueError("model must be 'skewed', 'nonlinear' or 'circle'")
    records = _collect(ms_module_output, names, iterations, direction, at_bias)
    dac_scale = ms_module_output.get("dac_scale_dbm")
    if model != "circle" and normalize:
        if dac_scale is None or not np.isfinite(dac_scale):
            raise ValueError("Drive-referenced dB requires a finite dac_scale_dbm; use normalize=False.")
    amplitudes = []
    one_step = True
    for name in records:
        if len(records[name]) > 1:
            one_step = False
        for sweep in records[name].values():
            amplitudes.append(sweep["sweep_amplitude"])
    colors = amplitude_mappable(amplitudes)
    if panel_size is None:
        panel_size = (6., 6.) if model == "circle" else (6., 5.)
    names = list(records)
    batch_size = batchlen or len(names)
    columns = min(ncols or panels_per_row(min(batch_size, len(names))), batch_size, len(names))

    for start in range(0, len(names), batch_size):
        batch = names[start:start + batch_size]
        rows = int(np.ceil(len(batch) / columns))
        with plt.rc_context(PLOT_STYLE):
            fig, axes = plt.subplots(rows, columns, squeeze=False,
                                     figsize=(panel_size[0]*columns, panel_size[1]*rows),
                                     constrained_layout=True)
            panels = axes.ravel()
            for index in range(len(batch)):
                name = batch[index]
                ax = panels[index]
                failures = []
                for step in records[name]:
                    sweep = records[name][step]
                    fit = (sweep.get("fits") or {}).get(model)
                    if fit is None:
                        raise ValueError(f"No {model} fit; run fit_sweeps first.")
                    failed = fit.get("failed_because")
                    color = MEASURED_COLOUR if one_step else colors.to_rgba(sweep["sweep_amplitude"])
                    fit_color = FIT_COLOUR if one_step else color
                    iq = np.asarray(sweep["iq_counts"])
                    if model == "circle":
                        ax.plot(iq.real, iq.imag, ".", ms=9, color=color)
                        if failed is None:
                            center, radius = fit["center"], fit["radius"]
                            angle = np.linspace(0, 2*np.pi, 400)
                            ax.plot(center.real + radius*np.cos(angle),
                                    center.imag + radius*np.sin(angle), color=fit_color, lw=2.5)
                            ax.plot(center.real, center.imag, "+", color=fit_color, ms=16)
                        ax.set_xlabel("I [counts]", labelpad=28)
                        ax.set_ylabel("Q [counts]")
                        square_axes(ax)
                    else:
                        drive_dbm = 0.
                        if normalize:
                            amplitude = sweep["sweep_amplitude"]
                            if not np.isfinite(amplitude) or amplitude <= 0:
                                raise ValueError("Drive normalization requires a finite, positive amplitude.")
                            drive_dbm = convert_dacunits_to_dbm(amplitude, dac_scale)
                        measured = convert_roc_to_dbm(np.abs(iq)) - drive_dbm
                        ax.plot(offset_khz(sweep), measured, ".", ms=9, color=color)
                        if failed is None:
                            if model == "skewed":
                                frequencies, curve = model_on_a_finer_grid(skewed_model_magnitude, sweep, oversample)
                                # Restore counts before converting to received power.
                                if fit.get("normalized", skewed_normalized):
                                    curve = curve * np.abs(iq[-1])
                            else:
                                frequencies, curve = model_on_a_finer_grid(nonlinear_model_iq, sweep, oversample)
                            predicted = convert_roc_to_dbm(np.abs(curve)) - drive_dbm
                            ax.plot(offset_khz(sweep, frequencies), predicted, color=fit_color, lw=2.5)
                        ax.locator_params(axis="x", nbins=5)
                        ax.set_xlabel("$f - f_\\mathrm{centre}$ [kHz]")
                        ax.set_ylabel("|S21| [dB, drive-referenced]" if normalize else "received power [dBm]")
                    if failed is not None:
                        failures.append(textwrap.fill(f"step {step}: {failed}", 35))
                center_hz = sweep["original_center_frequency"]
                ax.set_title(f"{name}  {center_hz / 1e6:.3f} MHz")
                if failures:
                    ax.text(.03, .03, "\n".join(failures), transform=ax.transAxes,
                            fontsize=11, va="bottom", color="firebrick")
            for spare in panels[len(batch):]:
                spare.set_visible(False)
            fig.legend(handles=[
                Line2D([], [], ls="none", marker=".", color=MEASURED_COLOUR, label="measured"),
                Line2D([], [], color=FIT_COLOUR if one_step else MEASURED_COLOUR, label=f"{model} fit"),
            ], loc="outside lower center", ncols=2)
            if not one_step:
                amplitude_colorbar(fig, colors, ax=axes, label="drive amp. [norm.]")
            fig.suptitle(_filename(ms_module_output, title))
            plt.show()
