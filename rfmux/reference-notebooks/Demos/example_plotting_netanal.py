#!/usr/bin/env python3
"""Plot one module's network analysis and saved resonance search.

    import example_plotting_netanal as naplots

    na_module_output = netanal_output[crs.module[1].index()]
    naplots.plot_netanal(na_module_output)
    naplots.plot_mini_netanal(na_module_output)
    naplots.plot_resonance_search(na_module_output)
    naplots.plot_candidate_details(na_module_output, batchlen=50)

Search plots require find_resonances_in_netanal to have run on the module.
Titles use the saved filename; title overrides it. Candidate markers show
measured depth and width, not fitted Q values. The search plot shades the
measured frequencies excluded by saved search bounds. Edit each function's
plotting loop to customize its view.
"""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from rfmux.core.transferfunctions import convert_roc_to_dbm
from rfmux.tuning import load_resonance_search

__all__ = [
    "BATCH_SIZE",
    "PLOT_STYLE",
    "FOUND_COLOUR",
    "REJECTED_COLOUR",
    "panels_per_row",
    "plot_netanal",
    "plot_mini_netanal",
    "plot_resonance_search",
    "plot_candidate_details",
]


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

}

# Candidates per figure.
BATCH_SIZE = 50

FOUND_COLOUR = "red"
REJECTED_COLOUR = "darkorange"


def panels_per_row(count: int, few: int = 5, many: int = 7) -> int:
    """Choose a column count from the number of panels."""
    if count > 30:
        return many
    if count < 10:
        return count
    return few


def _title(na_module_output: dict, title: str | None) -> str:
    if "results" not in na_module_output:
        raise TypeError("Pass one module's output: netanal_output[module_id].")
    if title is not None:
        return title
    path = na_module_output.get("file_metadata", {}).get("path")
    return Path(path).name if path else "Unsaved network analysis"


def plot_netanal(
    na_module_output: dict, phase: bool = True,
    figsize: tuple = (14.0, 8.0), title: str | None = None,
    *, normalize: bool = True,
) -> None:
    """Plot saved drive-referenced dB and optional phase against frequency.

    normalize=False shows received power in dBm instead.
    """
    title = _title(na_module_output, title)
    trace = na_module_output["results"]
    frequencies = np.asarray(trace["frequencies"])
    iq = np.asarray(trace["iq_counts"])
    if normalize:
        magnitude = trace["magnitude_db"]
        if magnitude is None:
            raise ValueError("No drive-referenced magnitude; use normalize=False.")
        ylabel = "|S21| [dB, drive-referenced]"
    else:
        magnitude = convert_roc_to_dbm(np.abs(iq))
        ylabel = "received power [dBm]"

    with plt.rc_context(PLOT_STYLE):
        nrows = 2 if phase else 1
        fig, axes = plt.subplots(
            nrows, 1, figsize=figsize, sharex=True,
            constrained_layout=True, squeeze=False,
        )
        panels = axes[:, 0]

        panels[0].plot(frequencies / 1e6, magnitude, lw=1.0)
        panels[0].set_ylabel(ylabel)

        if nrows == 2:
            panels[1].plot(frequencies / 1e6, np.degrees(np.angle(iq)), lw=1.0)
            panels[1].set_ylabel("phase [deg]")

        panels[-1].set_xlabel("frequency [MHz]")

        fig.suptitle(title)
        plt.show()


def plot_mini_netanal(
    na_module_output: dict, figsize: tuple = (8.0, 4.0),
    title: str | None = None, *, normalize: bool = True,
) -> None:
    """Plot magnitude alone in drive-referenced dB, or received power in dBm."""
    plot_netanal(
        na_module_output, phase=False, figsize=figsize,
        title=title, normalize=normalize,
    )


def plot_resonance_search(
    na_module_output: dict, figsize: tuple = (16.0, 6.0),
    title: str | None = None, mark_rejected: bool = True,
) -> None:
    """Plot the measured trace, candidates, and saved search bounds."""
    title = _title(na_module_output, title)
    found = load_resonance_search(na_module_output)
    trace = na_module_output["results"]
    with plt.rc_context(PLOT_STYLE):
        fig, panel = plt.subplots(figsize=figsize, constrained_layout=True)

        panel.plot(
            trace["frequencies"] / 1e6, trace["magnitude_db"], lw=0.9, zorder=1,
        )
        span_min = np.min(trace["frequencies"]) / 1e6
        span_max = np.max(trace["frequencies"]) / 1e6
        shaded = False
        for name, key, previous_key in (
            ("min", "fmin", "min_frequency_hz"),
            ("max", "fmax", "max_frequency_hz"),
        ):
            bound_hz = found.settings.get(key, found.settings.get(previous_key))
            if bound_hz is None:
                continue
            bound = bound_hz / 1e6
            shade_start, shade_end = (
                (span_min, min(bound, span_max)) if name == "min"
                else (max(bound, span_min), span_max)
            )
            if shade_start < shade_end:
                panel.axvspan(
                    shade_start, shade_end, color="0.8", alpha=0.4,
                    label="outside search range" if not shaded else None,
                )
                shaded = True
            if span_min < bound < span_max:
                panel.axvline(
                    bound, color="0.35", ls=":", lw=1.5, zorder=2,
                    label=f"search {name}: {bound:.3f} MHz",
                )
        if found.candidates:
            indices = [c.index for c in found.candidates]
            panel.scatter(
                trace["frequencies"][indices] / 1e6,
                trace["magnitude_db"][indices],
                s=200, facecolor="none", edgecolor=FOUND_COLOUR, lw=2, zorder=3,
                label=f"found ({len(found.candidates)})",
            )
        if mark_rejected:
            for candidate in found.rejected:
                panel.axvline(
                    candidate.frequency_hz / 1e6,
                    color=REJECTED_COLOUR, ls="--", lw=1.5, alpha=0.8, zorder=2,
                )
            if found.rejected:
                # A proxy handle: one legend entry for the whole set rather
                # than one per line.
                panel.add_line(Line2D(
                    [], [], color=REJECTED_COLOUR, ls="--", lw=1.5,
                    label=f"rejected ({len(found.rejected)})",
                ))

        panel.set_xlabel("frequency [MHz]")
        panel.set_ylabel("|S21| [dB, drive-referenced]")
        if shaded or found.candidates or (mark_rejected and found.rejected):
            panel.legend(loc="lower right")

        fig.suptitle(title)
        plt.show()


def plot_candidate_details(
    na_module_output: dict, include_rejected: bool = False,
    span_widths: float = 4.0, ncols: int | None = None,
    panel_size: tuple = (6.0, 5.0), title: str | None = None,
    batchlen: int | None = BATCH_SIZE,
) -> None:
    """Plot sampled dips with prominence and half-prominence width markers.

    span_widths sets the window on each side, with at least eight samples per
    side where available. batchlen=None puts all candidates in one figure.
    include_rejected adds rejected candidates and their rejection reasons.
    """
    title = _title(na_module_output, title)
    found = load_resonance_search(na_module_output)
    trace = na_module_output["results"]
    candidates = list(found.candidates)
    if include_rejected:
        candidates.extend(found.rejected)
        candidates.sort(key=lambda candidate: candidate.frequency_hz)
    if not candidates:
        raise ValueError("No candidates to draw; use include_rejected=True to show rejected candidates.")

    spacing = float(np.mean(np.abs(np.diff(trace["frequencies"]))))
    batch_size = batchlen or len(candidates)
    columns = ncols or panels_per_row(min(batch_size, len(candidates)))
    columns = min(columns, batch_size, len(candidates))
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        with plt.rc_context(PLOT_STYLE):
            nrows = -(-len(batch) // columns)  # ceiling division, no import needed
            fig, axes = plt.subplots(
                nrows, columns,
                figsize=(panel_size[0] * columns, panel_size[1] * nrows),
                constrained_layout=True, squeeze=False,
            )
            panels = axes.ravel()
            for spare in panels[len(batch):]:
                spare.set_visible(False)

            for index in range(len(batch)):
                panel = panels[index]
                candidate = batch[index]
                rejected = candidate.rejected_because is not None
                colour = REJECTED_COLOUR if rejected else FOUND_COLOUR

                # A window a few widths wide, but never so few samples that there
                # is nothing to look at — an unresolved dip is exactly the case
                # this plot exists to show.
                half = max(int(np.ceil(span_widths * candidate.width_hz / spacing)), 8)
                low = max(candidate.index - half, 0)
                high = min(candidate.index + half + 1, len(trace["frequencies"]))
                panel.plot(
                    (trace["frequencies"][low:high] - candidate.frequency_hz) / 1e3,
                    trace["magnitude_db"][low:high],
                    ".-", ms=8, lw=1.2,
                )

                # Depth and width as the finder measured them. The width bar is
                # drawn centred; find_peaks' two crossings are usually a little
                # asymmetric.
                floor = trace["magnitude_db"][candidate.index]
                panel.vlines(0.0, floor, floor + candidate.depth_db, color=colour, lw=2.5)
                panel.hlines(
                    floor + candidate.depth_db / 2,
                    -candidate.width_hz / 2e3, candidate.width_hz / 2e3,
                    color=colour, lw=2.5,
                )

                panel.set_xlabel("$f - f_\\mathrm{candidate}$ [kHz]")
                panel.set_ylabel("|S21| [dB, drive-referenced]")
                panel.set_title(
                    f"{candidate.frequency_hz / 1e6:.3f} MHz", color=colour,
                )
                note = (
                    f"{candidate.depth_db:.1f} dB deep\n"
                    f"{candidate.width_hz / 1e3:.1f} kHz wide"
                )
                if rejected:
                    # The reason is a sentence, so wrap it rather than let it run
                    # off the panel.
                    note += "\n" + "\n".join(
                        textwrap.wrap(candidate.rejected_because, 34)
                    )
                panel.text(
                    0.04, 0.06, note, transform=panel.transAxes, fontsize=12,
                    va="bottom",
                )

            if any(c.rejected_because is not None for c in batch):
                fig.legend(
                    [Line2D([], [], color=FOUND_COLOUR, lw=2.5),
                     Line2D([], [], color=REJECTED_COLOUR, lw=2.5)],
                    ["accepted", "rejected"],
                    loc="outside lower center", ncols=2,
                )

            fig.suptitle(title)
            plt.show()
