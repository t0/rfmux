"""Detect resonance dips in dB magnitude arrays and store their statistics.

``find_resonances`` searches arrays. ``find_resonances_in_netanal`` searches
one module's network-analysis output and stores the result in that output.
``find_sweeps_with_nearby_resonances`` checks multisweeps for pairs of dips.
"""

from __future__ import annotations

import warnings
from html import escape
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import signal

from ..core.resonators import ResonatorCatalog
from . import store
from .store import plain
from .sweep_results import _refuse_container

__all__ = [
    "ResonanceCandidate",
    "ResonanceSearch",
    "find_resonances",
    "find_resonances_in_netanal",
    "find_sweeps_with_nearby_resonances",
    "load_resonance_search",
    "attach_resonance_search",
]


# ─── Results ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ResonanceCandidate:
    """Statistics for one detected dip or manually added frequency.

    Attributes:
        frequency_hz: dip frequency in Hz, or the exact manually added value.
        index: zero-based sample index in the input measurement arrays. For a
            manually added frequency, this is the nearest sample.
        depth_db: dip prominence in dB, measured by SciPy on the inverted trace.
        width_hz: width at half prominence on the dB trace, converted from samples
            using the mean frequency spacing. This is not a half-power width.
        q_estimate: frequency_hz / width_hz; an estimate, not a fitted Q.
        rejected_because: rejection reason, or None for an accepted candidate.

    Manual additions have NaN depth_db, width_hz, and q_estimate. Fields are
    read-only; use the search's accept() and reject() methods to change selection.
    """

    frequency_hz: float
    index: int  # index into the input measurement arrays
    depth_db: float  # prominence in dB against the local baseline
    width_hz: float  # width at half that prominence, on the dB trace
    q_estimate: float  # frequency_hz / width_hz; screening estimate, not fitted Q
    rejected_because: str | None = None

    # Manually added candidates have NaN depth, width, and Q estimate.
    # Compare their fields explicitly; NaN does not compare equal to itself.

    @property
    def accepted(self) -> bool:
        """Return True when rejected_because is None."""
        return self.rejected_because is None

    def to_dict(self) -> dict:
        """Return the six stored fields as Python scalars in a new dictionary."""
        return {
            "frequency_hz": float(self.frequency_hz),
            "index": int(self.index),
            "depth_db": float(self.depth_db),
            "width_hz": float(self.width_hz),
            "q_estimate": float(self.q_estimate),
            "rejected_because": self.rejected_because,
        }

    @classmethod
    def from_dict(cls, d) -> ResonanceCandidate:
        """Read a candidate dictionary; an omitted rejection reason means accepted."""
        return cls(
            frequency_hz=float(d["frequency_hz"]),
            index=int(d["index"]),
            depth_db=float(d["depth_db"]),
            width_hz=float(d["width_hz"]),
            q_estimate=float(d["q_estimate"]),
            rejected_because=d.get("rejected_because"),
        )


@dataclass(slots=True)
class ResonanceSearch:
    """Accepted and rejected candidates from one resonance search.

    Attributes:
        candidates: list of accepted ResonanceCandidate objects, ordered by
            increasing frequency. ``accepted`` refers to this same list.
        rejected: list of candidates removed by spacing/count filters or manual
            edits. Dips excluded by prominence or width limits are not recorded.
        settings: dictionary of the detection/filter parameters passed to
            find_resonances(). Manual edits do not update these settings.
        label: optional text used in messages and display output.
        module: source module number, or None for a direct array search.
        amplitude: source probe amplitude as a fraction of DAC full scale, or
            None for a direct array search. Used as the to_catalog() default.

    ``resonance_frequencies_hz`` returns accepted frequencies as a new list.
    ``len(search)`` counts accepted candidates. Input trace arrays are not stored.
    """

    # Saved search format. Bump when from_dict cannot read the changed shape.
    SCHEMA_VERSION = 2

    candidates: list[ResonanceCandidate]  # accepted, in frequency order
    rejected: list[ResonanceCandidate]  # spacing/count rejections and manual removals
    settings: dict = field(default_factory=dict)  # how this search was run
    label: str | None = None  # e.g. "module 2", for messages
    module: int | None = None  # module that supplied the searched netanal
    amplitude: float | None = None  # measured netanal probe amplitude

    @property
    def resonance_frequencies_hz(self) -> list[float]:
        """Return a new list of accepted frequencies in Hz, in increasing order."""
        return [c.frequency_hz for c in self.candidates]

    @property
    def accepted(self) -> list[ResonanceCandidate]:
        """Return the candidates list itself, not a copy."""
        return self.candidates

    def _repr_html_(self) -> str:
        columns = ["frequency (Hz)", "prominence (dB)", "width (Hz)",
                   "estimated Q", "rejection reason"]
        rows = ["<tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>"]
        for c in (self.candidates + self.rejected)[:20]:
            values = [f"{c.frequency_hz:.3f}", f"{c.depth_db:.3g}",
                      f"{c.width_hz:.4g}", f"{c.q_estimate:.4g}",
                      c.rejected_because or ""]
            rows.append("<tr>" + "".join(
                f"<td>{escape(v)}</td>" for v in values) + "</tr>")
        return (f"<p>{escape(self.label or 'Resonance search')}: "
                f"{len(self)} accepted, {len(self.rejected)} rejected "
                "(first 20 shown)</p><table>" + "".join(rows) + "</table>")

    def __len__(self) -> int:
        return len(self.candidates)

    def to_catalog(
        self, module: int | None = None, amplitude: float | None = None, **kwargs
    ) -> ResonatorCatalog:
        """Create a ResonatorCatalog from the accepted frequencies.

        Args:
            module: module number assigned to the catalog. None uses self.module.
            amplitude: initial bias amplitude for every resonator, as a fraction of
                DAC full scale. None uses self.amplitude.
            **kwargs: passed to ResonatorCatalog.from_frequencies(), including
                names, name, and min_separation_hz.

        Returns:
            ResonatorCatalog: named resonators with channels 1..N in frequency order.
            Bias frequencies are rounded to the hardware tone grid.

        Raises:
            ValueError: module or amplitude is absent from both the arguments and
                the search. Direct array searches require both arguments.
        """
        module = self.module if module is None else module
        amplitude = self.amplitude if amplitude is None else amplitude
        missing = [
            name for name, value in (("module", module), ("amplitude", amplitude))
            if value is None
        ]
        if missing:
            raise ValueError(
                "This search has no recorded "
                f"{' and '.join(missing)}; pass {', '.join(f'{name}=' for name in missing)} "
                "to to_catalog()."
            )
        return ResonatorCatalog.from_frequencies(
            self.resonance_frequencies_hz, module=module, amplitude=amplitude, **kwargs
        )

    # -- editing by hand ------------------------------------------------------
    #
    # Manual edits move candidates between accepted and rejected lists,
    # retaining their measured properties.

    #: Default rejection reason for manual removals.
    BY_HAND = "removed by hand"

    def reject(self, frequency_hz: float, *,
               reason: str = BY_HAND) -> ResonanceCandidate:
        """Move the nearest accepted candidate to the rejected list.

        Args:
            frequency_hz: frequency in Hz used to select the nearest candidate.
                There is no maximum allowed distance.
            reason: text stored in rejected_because; defaults to "removed by hand".

        Returns:
            ResonanceCandidate: the rejected record with unchanged measurements.

        Raises:
            ValueError: the accepted list is empty.

        Changes this object only. Use attach_resonance_search() to update the
        measurement dictionary and optionally save it.
        """
        if not self.candidates:
            raise ValueError(
                f"{self.label or 'This search'} has no accepted candidates."
            )
        nearest = min(self.candidates,
                      key=lambda c: abs(c.frequency_hz - frequency_hz))
        self.candidates.remove(nearest)
        rejected = replace(nearest, rejected_because=reason)
        self.rejected.append(rejected)
        return rejected

    def accept(self, frequency_hz: float, *, frequencies=None) -> ResonanceCandidate:
        """Restore a rejected candidate or add a frequency to the accepted list.

        Args:
            frequency_hz: frequency in Hz to restore or add.
            frequencies: original measurement frequency array, in Hz and measurement
                order. Required to add a new candidate or match by nearest sample.
                May be omitted when restoring an exact rejected frequency.

        Returns:
            ResonanceCandidate: the first rejected record matching frequency_hz or
            its nearest sample index, with its reason cleared. If none matches,
            returns a new record at frequency_hz with the nearest sample index and
            NaN depth, width, and Q estimate. No dip is required at that frequency.

        Raises:
            ValueError: no rejected frequency matches and frequencies was omitted,
                or frequencies is empty.

        Changes this object only; does not apply the search filters or remove
        existing accepted duplicates. Use attach_resonance_search() to save edits.
        """
        index = (None if frequencies is None else
                 int(np.argmin(np.abs(np.asarray(frequencies) - frequency_hz))))
        for candidate in self.rejected:
            if (candidate.frequency_hz == frequency_hz or
                    (index is not None and candidate.index == index)):
                self.rejected.remove(candidate)
                return self._insert(replace(candidate, rejected_because=None))
        if index is None:
            raise ValueError("Pass frequencies= from the measurement to add a frequency.")
        return self._insert(ResonanceCandidate(
            frequency_hz=float(frequency_hz), index=index,
            depth_db=np.nan, width_hz=np.nan, q_estimate=np.nan,
        ))

    def _insert(self, candidate: ResonanceCandidate) -> ResonanceCandidate:
        """Append a candidate, sort accepted candidates by frequency, and return it."""
        self.candidates.append(candidate)
        self.candidates.sort(key=lambda c: c.frequency_hz)
        return candidate

    # -- persistence ----------------------------------------------------------

    def to_dict(self) -> dict:
        """Return search fields as a dictionary of Python values.

        Keys are schema_version, resonance_frequencies_hz, candidates, rejected,
        settings, label, module, and amplitude. The frequency list contains accepted
        frequencies in Hz. candidates and rejected are lists of candidate dictionaries.
        Editing those lists or candidate dictionaries does not change the search.
        No input trace arrays are included. Use this format for inspection or saving.
        """
        return {
            "schema_version": self.SCHEMA_VERSION,
            "resonance_frequencies_hz": self.resonance_frequencies_hz,
            "candidates": [c.to_dict() for c in self.candidates],
            "rejected": [c.to_dict() for c in self.rejected],
            "settings": plain(self.settings),
            "label": self.label,
            "module": self.module,
            "amplitude": self.amplitude,
        }

    @classmethod
    def from_dict(cls, d, *, frequencies=None) -> ResonanceSearch:
        """Reconstruct a search from a versioned dictionary.

        Args:
            d: dictionary returned by to_dict(), in format version 1 or 2.
            frequencies: measurement frequencies in Hz and measurement order.
                Required for version-1 candidate records to map their saved
                sample indices to the measurement. Unused for version 2.

        Returns:
            ResonanceSearch: candidate lists and metadata from d. The
                frequency
            list is derived from candidates, not the saved frequency-list key.

        Raises:
            ValueError: unsupported format version, or version-1 candidates
                supplied without measurement frequencies.
        """
        version = d.get("schema_version")
        if version not in (1, cls.SCHEMA_VERSION):
            raise ValueError(
                f"schema_version={version!r}, expected {cls.SCHEMA_VERSION}: "
                f"this dict was written by a different version of "
                f"ResonanceSearch."
            )

        def read_candidate(record: dict) -> ResonanceCandidate:
            candidate = ResonanceCandidate.from_dict(record)
            if version == 1:
                if frequencies is None:
                    raise ValueError("Pass frequencies= from the measurement to load a version 1 search.")
                sample_hz = d["frequencies_hz"][candidate.index]
                candidate = replace(candidate, index=int(np.argmin(
                    np.abs(np.asarray(frequencies) - sample_hz))))
            return candidate

        return cls(
            candidates=[read_candidate(c) for c in d["candidates"]],
            rejected=[read_candidate(c) for c in d["rejected"]],
            settings=d.get("settings", {}),
            label=d.get("label"),
            module=d.get("module"),
            amplitude=d.get("amplitude"),
        )

    def __repr__(self) -> str:
        where = self.label or "trace"
        head = (
            f"ResonanceSearch({where}): {len(self.candidates)} found, "
            f"{len(self.rejected)} rejected"
        )
        rows = [f"  {'MHz':>12}  {'depth dB':>8}  {'width Hz':>10}  {'est. Q':>9}"]
        shown = self.candidates[:10]
        for c in shown:
            rows.append(
                f"  {c.frequency_hz / 1e6:>12.6f}  {c.depth_db:>8.2f}  "
                f"{c.width_hz:>10.3g}  {c.q_estimate:>9.3g}"
            )
        if len(self.candidates) > len(shown):
            rows.append(f"  ... {len(self.candidates) - len(shown)} more")
        return "\n".join([head] + rows)


# ─── The search ───────────────────────────────────────────────────────────────


def find_resonances(
    frequencies,
    magnitude_db,
    *,
    min_dip_depth_db: float = 1.0,
    min_Q: float | None = 1e4,
    max_Q: float | None = 1e7,
    min_frequency_hz: float | None = None,
    max_frequency_hz: float | None = None,
    min_separation_hz: float | None = 0.0,
    require_isolation: bool = True,
    expected_resonances: int | None = None,
    label: str | None = None,
) -> ResonanceSearch:
    """Find dips in a dB magnitude trace and return their statistics.

    Parameters
    ----------
    frequencies : array_like, shape (N,)
        Sample frequencies in Hz, strictly increasing; at least three samples.
    magnitude_db : array_like, shape (N,)
        Finite real dB magnitude at each sample frequency. Use the netanal's
        stored magnitude_db array. No unit conversion or normalization is applied.
    min_dip_depth_db : float, default 1.0
        Minimum dip prominence in dB; must be positive. Prominence is measured
        by scipy.signal.find_peaks on the negative magnitude trace.
    min_Q : float or None, default 1e4
        Controls the maximum accepted width: approximately frequency / min_Q
        in Hz. Lower values allow wider dips. None disables this Q-based limit.
    max_Q : float or None, default 1e7
        Controls the minimum accepted width: approximately frequency / max_Q
        in Hz. Lower values exclude more narrow dips. None disables this limit.
        Q limits must be positive, with min_Q < max_Q when both are supplied.
    min_frequency_hz, max_frequency_hz : float or None, default None
        Inclusive frequency bounds in Hz for accepted dip centers. None leaves
        that end unbounded. Dip prominence and width use the full trace.
    min_separation_hz : float or None, default 0.0
        Frequency distance in Hz at or below which two candidates are treated
        as neighbours. Must be nonnegative. None skips the spacing filter;
        0.0 affects only candidates at identical frequencies.
    require_isolation : bool, default True
        Spacing-filter policy. True rejects every candidate with a neighbour.
        False processes candidates by increasing trace magnitude at the dip,
        retaining each unless it is a neighbour of an already retained candidate.
        This ranking uses the dip minimum, not its prominence.
    expected_resonances : int or None, default None
        Maximum number retained after the spacing filter. If more survive,
        retain this many candidates with the largest prominence and warn. If
        fewer survive, keep all and warn. Must be at least 1, or None to skip.
    label : str or None, default None
        Text identifying this trace in warnings and result display output.

    Returns
    -------
    ResonanceSearch
        candidates contains accepted records in increasing frequency order.
        resonance_frequencies_hz is their frequency list in Hz. rejected contains
        spacing/count rejections and their reasons; prominence/width exclusions
        are not recorded. Candidate indices refer to the supplied arrays.
        The input arrays are not modified, retained, or saved.

    Notes
    -----
    Widths are measured at half prominence on the dB trace. Q-based width
    limits are converted to samples using the mean frequency spacing and
    rounded up to whole samples. q_estimate is frequency / measured width;
    it is not a fitted resonator Q.

    Raises
    ------
    ValueError
        Arrays have invalid shape, fewer than three samples, non-increasing
        frequencies, nonfinite or complex dB values, or invalid filter limits.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    trace_db = np.asarray(magnitude_db)
    if magnitude_db is None:
        raise ValueError("The measurement has no magnitude_db values.")
    if np.iscomplexobj(trace_db) or not np.all(np.isfinite(trace_db)):
        raise ValueError("magnitude_db must contain finite real dB values.")
    who = f"{label}: " if label else ""

    # -- validate ------------------------------------------------------------
    if frequencies.ndim != 1:
        raise ValueError(f"{who}frequencies must be 1-D, got shape {frequencies.shape}.")
    if trace_db.shape != frequencies.shape:
        raise ValueError(
            f"{who}frequencies has shape {frequencies.shape} but magnitude_db has "
            f"{trace_db.shape}; they must describe the same points."
        )
    if len(frequencies) < 3:
        raise ValueError(
            f"{who}a dip needs at least 3 points to have a width; got "
            f"{len(frequencies)}."
        )
    if not np.all(np.diff(frequencies) > 0):
        raise ValueError(
            f"{who}frequencies must be strictly increasing. Sort the sweep "
            f"first (np.argsort)."
        )
    if min_dip_depth_db <= 0:
        raise ValueError(f"{who}min_dip_depth_db={min_dip_depth_db}: must be positive.")
    for name, q in (("min_Q", min_Q), ("max_Q", max_Q)):
        if q is not None and q <= 0:
            raise ValueError(f"{who}{name}={q}: must be positive or None.")
    if min_Q is not None and max_Q is not None and min_Q >= max_Q:
        raise ValueError(
            f"{who}min_Q={min_Q:g} must be below max_Q={max_Q:g}. min_Q sets the "
            f"widest dip accepted and max_Q the narrowest."
        )
    for name, bound in (("min_frequency_hz", min_frequency_hz),
                        ("max_frequency_hz", max_frequency_hz)):
        if bound is not None and (not np.isfinite(bound) or bound < 0):
            raise ValueError(f"{who}{name}={bound}: must be finite and nonnegative or None.")
    if (min_frequency_hz is not None and max_frequency_hz is not None
            and min_frequency_hz > max_frequency_hz):
        raise ValueError(f"{who}min_frequency_hz must not exceed max_frequency_hz.")
    if min_separation_hz is not None and min_separation_hz < 0:
        raise ValueError(
            f"{who}min_separation_hz={min_separation_hz}: must be a separation "
            f"in Hz. 0 cuts exact duplicates only; None skips the pass."
        )
    if expected_resonances is not None and expected_resonances < 1:
        raise ValueError(
            f"{who}expected_resonances={expected_resonances}: pass None if you "
            f"don't know how many to expect."
        )

    settings = {
        "min_dip_depth_db": min_dip_depth_db,
        "min_Q": min_Q,
        "max_Q": max_Q,
        "min_frequency_hz": min_frequency_hz,
        "max_frequency_hz": max_frequency_hz,
        "min_separation_hz": min_separation_hz,
        "require_isolation": require_isolation,
        "expected_resonances": expected_resonances,
    }

    # Use mean spacing because take_netanal dithers the tone frequencies.
    point_spacing_hz = float(np.mean(np.diff(frequencies)))

    # Width limits in samples, evaluated at every point so they track frequency
    # across the sweep instead of being fixed at its middle.
    min_width_pts = _width_in_points(frequencies, max_Q, point_spacing_hz, floor=0.0)
    max_width_pts = _width_in_points(
        frequencies, min_Q, point_spacing_hz, floor=float(len(frequencies))
    )

    peaks, properties = signal.find_peaks(
        -trace_db,
        prominence=min_dip_depth_db,
        width=(min_width_pts, max_width_pts),
    )

    candidates = []
    for i, peak in enumerate(peaks):
        width_hz = float(properties["widths"][i]) * point_spacing_hz
        frequency_hz = float(frequencies[peak])
        candidates.append(
            ResonanceCandidate(
                frequency_hz=frequency_hz,
                index=int(peak),
                depth_db=float(properties["prominences"][i]),
                width_hz=width_hz,
                q_estimate=frequency_hz / width_hz if width_hz > 0 else np.inf,
            )
        )

    candidates = [
        candidate for candidate in candidates
        if (min_frequency_hz is None or candidate.frequency_hz >= min_frequency_hz)
        and (max_frequency_hz is None or candidate.frequency_hz <= max_frequency_hz)
    ]

    # -- rejection passes ----------------------------------------------------
    rejected: list[ResonanceCandidate] = []

    if min_separation_hz is not None:
        if require_isolation:
            candidates, dropped = _separation_pass(candidates, min_separation_hz)
        else:
            candidates, dropped = _thinning_pass(candidates, min_separation_hz, trace_db)
        rejected += dropped

    if expected_resonances is not None:
        candidates, dropped = _count_pass(candidates, expected_resonances, who)
        rejected += dropped

    return ResonanceSearch(
        candidates=candidates,
        rejected=rejected,
        settings=settings,
        label=label,
    )


def _width_in_points(frequencies, q, point_spacing_hz: float, floor: float):
    """Return ceil(frequency / q / spacing), or a constant array if q is None."""
    if q is None:
        return np.full(len(frequencies), floor)
    return np.ceil(frequencies / q / point_spacing_hz)


# ─── Rejection passes ─────────────────────────────────────────────────────────
#
# Each pass returns (kept, rejected), with a reason for each rejection.


def _separation_pass(candidates, min_separation_hz: float):
    """Return (accepted, rejected), rejecting pairs separated by <= the limit.

    Candidates are compared in frequency order. Every member of a close pair
    is rejected, including all three candidates when both A-B and B-C are close.
    Each rejected record identifies its nearest neighbour in rejected_because.
    """
    ordered = sorted(candidates, key=lambda c: c.frequency_hz)
    kept: list[ResonanceCandidate] = []
    dropped: list[ResonanceCandidate] = []

    for i, c in enumerate(ordered):
        neighbours = ordered[max(i - 1, 0) : i] + ordered[i + 1 : i + 2]
        nearest = min(
            neighbours, key=lambda n: abs(n.frequency_hz - c.frequency_hz), default=None
        )
        gap = abs(nearest.frequency_hz - c.frequency_hz) if nearest else np.inf

        if gap <= min_separation_hz:
            dropped.append(
                replace(
                    c,
                    rejected_because=(
                        f"collided: {_gap_text(gap)} from the candidate at "
                        f"{nearest.frequency_hz / 1e6:.6f} MHz, within the "
                        f"{_gap_text(min_separation_hz)} separation cut, so both "
                        f"were removed"
                    ),
                )
            )
        else:
            kept.append(c)
    return kept, dropped


def _thinning_pass(candidates, min_separation_hz: float, trace_db):
    """Return (accepted, rejected) after selecting separated dip minima.

    Process candidates by increasing trace_db[candidate.index]. Reject each
    candidate within min_separation_hz of an already accepted candidate; retain
    it otherwise. Return accepted candidates in increasing frequency order.
    """
    by_depth = sorted(candidates, key=lambda c: float(trace_db[c.index]))  # deepest first
    kept: list[ResonanceCandidate] = []
    dropped: list[ResonanceCandidate] = []
    for c in by_depth:
        winner = next(
            (k for k in kept if abs(k.frequency_hz - c.frequency_hz) <= min_separation_hz),
            None,
        )
        if winner is None:
            kept.append(c)
        else:
            gap = abs(winner.frequency_hz - c.frequency_hz)
            dropped.append(
                replace(
                    c,
                    rejected_because=(
                        f"thinned: {_gap_text(gap)} from the deeper candidate at "
                        f"{winner.frequency_hz / 1e6:.6f} MHz, within the "
                        f"{_gap_text(min_separation_hz)} separation, which was "
                        f"kept instead"
                    ),
                )
            )
    kept.sort(key=lambda c: c.frequency_hz)
    return kept, dropped


def _gap_text(gap_hz: float) -> str:
    """Format a frequency difference in Hz below 1000 Hz, otherwise in kHz."""
    return f"{gap_hz:.0f} Hz" if gap_hz < 1e3 else f"{gap_hz / 1e3:.3g} kHz"


def _count_pass(candidates, expected: int, who: str):
    """Retain at most expected candidates ranked by decreasing prominence.

    Return (accepted, rejected). Warn if the input count differs from expected.
    """
    if len(candidates) <= expected:
        if len(candidates) < expected:
            warnings.warn(
                f"{who}found {len(candidates)} resonances, expected {expected}. "
                f"Try lowering min_dip_depth_db, or min_Q if the dips are broad."
            )
        return candidates, []

    by_depth = sorted(candidates, key=lambda c: c.depth_db, reverse=True)
    dropped = [
        replace(
            c,
            rejected_because=(
                f"only the {expected} deepest of {len(candidates)} candidates "
                f"were kept (expected_resonances={expected})"
            ),
        )
        for c in by_depth[expected:]
    ]
    warnings.warn(
        f"{who}found {len(candidates)} candidates, kept the {expected} deepest."
    )
    return sorted(by_depth[:expected], key=lambda c: c.frequency_hz), dropped


# ─── Netanal convenience wrapper ──────────────────────────────────────────────


def find_resonances_in_netanal(
    na_module_output, *, label: str | None = None, save=None, **kwargs
) -> ResonanceSearch:
    """Search one module's netanal and store the result in that module output.

    Args:
        na_module_output: one module's dictionary from take_netanal(), selected
            as netanal[module_id]. Requires measurement="netanal" and results
            containing frequencies (Hz) and magnitude_db (dB). Frequency order
            may be increasing or decreasing.
        label: text for search messages and the filename on a first save.
            None uses "module N" for search messages when module is recorded;
            the generated module label is not used in the filename.
        save: True saves the updated measurement, False skips writing, and None
            uses store.autosave_enabled(). An existing file is updated; otherwise
            a new file is created. Save errors emit a warning.
        **kwargs: detection/filter arguments passed to find_resonances().

    Returns:
        ResonanceSearch: candidate statistics and filter settings. Candidate
        indices refer to the original measurement arrays in measurement order.
        module and amplitude are read from the module output and its
        results["sweep_amplitude"], respectively, for use by to_catalog().

    Replaces results["resonance_search"] with search.to_dict(), even when
    save=False. Does not modify the input trace arrays. Later edits to the
    returned object require attach_resonance_search() to update the stored copy.
    """
    _refuse_container(na_module_output, what="netanal", variable="netanal")
    if not isinstance(na_module_output, dict) or "results" not in na_module_output:
        raise TypeError("Expected one module's netanal with 'results'.")
    if na_module_output.get("measurement") != "netanal":
        raise TypeError("This result is not a netanal.")
    trace = na_module_output["results"]
    if not trace:
        raise ValueError("This netanal has no trace in it — nothing was measured.")

    frequencies = np.asarray(trace["frequencies"])
    trace_db = np.asarray(trace["magnitude_db"])
    # Check frequency order directly before calling the ascending-grid search.
    descending = frequencies.size > 1 and frequencies[0] > frequencies[-1]
    if descending:
        frequencies, trace_db = frequencies[::-1], trace_db[::-1]

    module = na_module_output.get("module")
    search = replace(
        find_resonances(
            frequencies,
            trace_db,
            label=label or (f"module {module}" if module is not None else None),
            **kwargs,
        ),
        module=module,
        amplitude=trace.get("sweep_amplitude"),
    )
    if descending:
        def original_index(candidate: ResonanceCandidate) -> ResonanceCandidate:
            return replace(candidate, index=len(frequencies) - 1 - candidate.index)
        search.candidates = [original_index(c) for c in search.candidates]
        search.rejected = [original_index(c) for c in search.rejected]
    attach_resonance_search(na_module_output, search, save=save, label=label)
    return search


def load_resonance_search(na_module_output: dict) -> ResonanceSearch:
    """Read a ResonanceSearch from one module's netanal dictionary.

    Reads na_module_output["results"]["resonance_search"]. Version-1 sample
    indices are mapped to results["frequencies"] in measurement order.
    Does not read a file, rerun detection, or modify the measurement dictionary.
    """
    trace = na_module_output["results"]
    return ResonanceSearch.from_dict(
        trace["resonance_search"], frequencies=trace["frequencies"])


def attach_resonance_search(
    na_module_output: dict, search: ResonanceSearch, *,
    save: bool | None = None, label: str | None = None,
) -> None:
    """Replace one netanal module's stored search and optionally save it.

    Args:
        na_module_output: module dictionary whose results["resonance_search"]
            will be replaced. Its trace must correspond to search's indices.
        search: ResonanceSearch to serialize with to_dict().
        save: True writes the measurement, False skips writing, and None uses
            store.autosave_enabled(). Existing saved files are updated.
        label: filename label on a first save; existing filenames are retained.
            Does not change search.label.

    Returns None. Replaces the stored dictionary even if saving is disabled
    or fails. Save errors emit a warning. Later edits to search do not update
    the stored dictionary until this function is called again.
    """
    na_module_output["results"]["resonance_search"] = search.to_dict()
    store.maybe_save(na_module_output, "netanal", save=save, label=label)


# ─── Collided resonances inside a multisweep section ──────────────────────────


def find_sweeps_with_nearby_resonances(
    ms_module_output,
    min_separation_hz: float,
    *,
    min_prominence_db: float = 1.0,
    min_dip_spacing_hz: float = 10.0,
    iq_key: str = "iq_counts",
    iteration: int | None = None,
    direction: str | None = None,
) -> list[str]:
    """Return resonator names whose multisweeps contain two nearby dips.

    Args:
        ms_module_output: one module's multisweep dictionary, with sweeps at
            results[amplitude_step][direction][resonator_name].
        min_separation_hz: maximum frequency difference in Hz for a pair to
            qualify, inclusive. Must be nonnegative. float("inf") selects any
            sweep with at least two detected dips.
        min_prominence_db: positive minimum dip prominence in dB; default 1.0.
        min_dip_spacing_hz: minimum spacing used to distinguish detected minima,
            in Hz; default 10.0. Converted to a sample distance using the median
            absolute frequency step and rounded to at least one sample. Must be
            positive; pairs removed by this detection limit cannot be reported.
        iq_key: sweep dictionary key for complex IQ or linear magnitude data;
            default "iq_counts". "iq_volts" is also supported. Converted to dB
            before detection; do not select an array already expressed in dB.
        iteration: amplitude-step key to inspect, or None for all steps.
        direction: "upward" or "downward" to inspect, or None for all directions.

    Returns:
        list[str]: resonator names, each included once if any selected sweep
        contains a qualifying pair. Order follows traversal of the input
        dictionaries. Does not modify the multisweep or remove resonators.

    Raises:
        ValueError: invalid thresholds or no sweeps match iteration/direction.
        KeyError: a selected sweep lacks iq_key.
    """
    # -- validate ------------------------------------------------------------
    if min_separation_hz < 0:
        raise ValueError(
            f"min_separation_hz={min_separation_hz}: must be a separation in "
            f"Hz (>= 0). Use float('inf') to cull on any second dip at all."
        )
    if min_prominence_db <= 0:
        raise ValueError(f"min_prominence_db={min_prominence_db}: must be positive.")
    if min_dip_spacing_hz <= 0:
        raise ValueError(f"min_dip_spacing_hz={min_dip_spacing_hz}: must be positive.")

    _refuse_container(ms_module_output)
    try:
        results = ms_module_output["results"]
    except (TypeError, KeyError):
        raise TypeError(
            "Expected one module's multisweep output (with 'results' and "
            "'call_params')."
        ) from None

    flagged_names: list[str] = []
    examined = 0

    for step, by_direction in results.items():
        if iteration is not None and step != iteration:
            continue

        for swept_direction, sections in by_direction.items():
            if direction is not None and swept_direction != direction:
                continue

            for name, sweep in sections.items():
                examined += 1
                # A qualifying pair in any selected sweep is sufficient.
                if name in flagged_names:
                    continue
                if iq_key not in sweep:
                    raise KeyError(
                        f"{name!r} has no {iq_key!r}. Its sweep holds "
                        f"{', '.join(repr(k) for k in sweep)}."
                    )
                if _has_collided_pair(
                    sweep,
                    min_separation_hz=min_separation_hz,
                    min_prominence_db=min_prominence_db,
                    min_dip_spacing_hz=min_dip_spacing_hz,
                    iq_key=iq_key,
                ):
                    flagged_names.append(name)

    if not examined:
        raise ValueError(
            f"iteration={iteration}, direction={direction} selected no sweeps. "
            f"This result has iterations {sorted(results)} and directions "
            f"{sorted({d for by_direction in results.values() for d in by_direction})}."
        )

    return flagged_names


def _multisweep_magnitude_db(iq: np.ndarray) -> np.ndarray:
    """Return median-referenced dB magnitude for multisweep dip detection.

    Replace zeros with the smallest positive magnitude before taking logs.
    Raise ValueError if no magnitude is positive.
    """
    magnitude = np.abs(np.asarray(iq))
    positive = magnitude[magnitude > 0]
    if positive.size == 0:
        raise ValueError("Cannot convert an all-zero magnitude to dB.")
    magnitude = np.maximum(magnitude, positive.min())
    return 20.0 * np.log10(magnitude / np.median(magnitude))


def _has_collided_pair(
    sweep, *, min_separation_hz, min_prominence_db, min_dip_spacing_hz, iq_key
) -> bool:
    """Return True if two detected dip frequencies differ by <= min_separation_hz.

    Apply prominence and sample-distance limits before comparing frequencies.
    Return False for fewer than three samples or an all-zero IQ array.
    """
    frequencies = np.asarray(sweep["frequencies"], dtype=float)
    iq = np.asarray(sweep[iq_key])

    # These inputs cannot establish a pair of dips.
    if frequencies.size < 3 or not np.any(np.abs(iq) > 0):
        return False

    mag_db = _multisweep_magnitude_db(iq)

    # Median step, so a downward sweep (descending frequencies) or a stray
    # duplicated point does not set the scale.
    step_hz = float(np.median(np.abs(np.diff(frequencies))))
    spacing_points = max(1, int(round(min_dip_spacing_hz / step_hz)))

    # Resonances are dips in |S21|, so they are peaks in the inverted trace.
    dips, _ = signal.find_peaks(
        -mag_db, prominence=min_prominence_db, distance=spacing_points
    )
    if len(dips) < 2:
        return False

    # Sorted, so the closest pair is an adjacent pair — and sorting is what lets
    # a downward sweep be read with the same test as an upward one.
    dip_frequencies = np.sort(frequencies[dips])
    return bool(np.any(np.diff(dip_frequencies) <= min_separation_hz))
