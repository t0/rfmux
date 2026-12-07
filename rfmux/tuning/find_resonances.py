"""Detect resonance dips and record their frequencies, depths, and widths.

Use ``find_resonances`` to search frequency and dB magnitude arrays, or
``find_resonances_in_netanal`` to search the network-analysis output for one
module and store the results in place. Use
``find_sweeps_with_nearby_resonances`` to identify multisweep sections with
pairs of nearby dips.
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
    """Measured properties of one detected dip or a manually added frequency.

    Attributes:
        frequency_hz: Detected dip frequency in Hz, or the exact frequency
            added manually.
        index: Zero-based sample index in the input measurement arrays.
            For a manually added frequency, the nearest sample is used.
        depth_db: Dip prominence in dB, measured on the inverted magnitude
            data using SciPy.
        width_hz: Width at half prominence on the dB magnitude data,
            converted from samples to Hz using the mean frequency spacing.
            This is not a half-power width.
        q_estimate: ``frequency_hz / width_hz``. This is an estimate for
            filtering candidates, not a fitted quality factor.
        rejected_because: Rejection reason, or None if the candidate is accepted.

    Notes:
        For manually added frequencies, ``depth_db``, ``width_hz``, and
        ``q_estimate`` are NaN. Fields are read-only. Use ``search.accept()``
        and ``search.reject()`` to change the selection.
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
        """Return True if ``rejected_because`` is None."""
        return self.rejected_because is None

    def to_dict(self) -> dict:
        """Return a new dictionary of candidate fields as plain Python values."""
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
        """Create a candidate from a dictionary.

        If ``rejected_because`` is omitted, the candidate is accepted.
        """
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
    """Accepted and rejected candidates from a resonance search.

    Attributes:
        candidates: Accepted ``ResonanceCandidate`` objects in increasing
            frequency order. ``accepted`` refers to the same list.
        rejected: Candidates rejected by the spacing or count filters, or
            removed manually. Dips excluded by the prominence, width, or
            frequency bounds are not recorded.
        settings: Detection and filter parameters passed to
            ``find_resonances()``. These are not changed by manual edits.
        label: Optional text for messages and displayed results.
        module: Source module number, or None for a direct array search.
        amplitude: Measured probe amplitude as a fraction of DAC full scale,
            or None for a direct array search. This is the default amplitude
            for ``to_catalog()``.

    The accepted frequencies are available as a new list through
    ``resonance_frequencies_hz``. ``len(search)`` is the number of accepted
    candidates. Input measurement arrays are not stored.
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
        """Return the accepted candidate list, without copying it."""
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
        """Create a resonator catalog from the accepted frequencies.

        Args:
            module: Module number for the catalog. If None, ``self.module``
                is used.
            amplitude: Initial bias amplitude for every resonator, as a
                fraction of DAC full scale. If None, ``self.amplitude`` is used.
            **kwargs: Arguments passed to ``ResonatorCatalog.from_frequencies()``,
                including ``names``, ``name``, and ``min_separation_hz``.

        Returns:
            ResonatorCatalog: Named resonators with channels 1 through N
            assigned in frequency order. Bias frequencies are rounded to the
            hardware tone grid.

        Raises:
            ValueError: Module or amplitude is missing from both the arguments
                and the search. Supply both for a direct array search.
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
        """Reject the accepted candidate nearest to a frequency.

        The candidate is moved from the accepted list to the rejected list.
        Only this search object is modified. Use ``attach_resonance_search()``
        to update the measurement dictionary and optionally save it.

        Args:
            frequency_hz: Frequency in Hz used to select the nearest candidate.
                There is no maximum allowed distance.
            reason: Text stored in ``rejected_because``. Defaults to
                "removed by hand".

        Returns:
            ResonanceCandidate: A replacement record with the rejection reason
            set and the measured properties unchanged.

        Raises:
            ValueError: The accepted list is empty.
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
        """Restore a rejected candidate or add an accepted frequency manually.

        Only this search object is modified. Search filters are not applied,
        and existing accepted duplicates are not removed. Use
        ``attach_resonance_search()`` to update the measurement dictionary
        and optionally save it.

        Args:
            frequency_hz: Frequency in Hz to restore or add.
            frequencies: Original measurement frequencies in Hz, in measurement
                order. Required to add a new frequency or match a rejected
                candidate by nearest sample. May be omitted when restoring an
                exact rejected frequency.

        Returns:
            ResonanceCandidate: The first rejected candidate matching the
            frequency or nearest sample index, with the rejection reason
            cleared. If none matches, a new candidate is created at
            ``frequency_hz`` with the nearest sample index and NaN depth,
            width, and Q estimate. A detected dip is not required.

        Raises:
            ValueError: No rejected frequency matches and ``frequencies`` is
                omitted, or the supplied frequency array is empty.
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
        """Add an accepted candidate, sort the list by frequency, and return it."""
        self.candidates.append(candidate)
        self.candidates.sort(key=lambda c: c.frequency_hz)
        return candidate

    # -- persistence ----------------------------------------------------------

    def to_dict(self) -> dict:
        """Return the search results and metadata as a dictionary.

        The keys are ``schema_version``, ``resonance_frequencies_hz``,
        ``candidates``, ``rejected``, ``settings``, ``label``, ``module``, and
        ``amplitude``. The frequency list contains accepted frequencies in Hz.
        Candidate records are converted to new dictionaries; editing them or
        the returned lists does not change the search. Input measurement arrays
        are not included.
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
        """Reconstruct a search from a saved dictionary.

        Args:
            d: Dictionary returned by ``to_dict()``, in format version 1 or 2.
            frequencies: Measurement frequencies in Hz, in measurement order.
                Required to map version-1 candidate indices to the measurement
                samples. Not used for version 2.

        Returns:
            ResonanceSearch: Candidate lists and metadata from ``d``. The
            accepted frequency list is derived from the candidate records;
            the saved ``resonance_frequencies_hz`` list is not used.

        Raises:
            ValueError: The format version is unsupported, or version-1
                candidate records are supplied without measurement frequencies.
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
    fmin: float | None = None,
    fmax: float | None = None,
    min_separation_hz: float | None = 0.0,
    require_isolation: bool = True,
    expected_resonances: int | None = None,
    label: str | None = None,
) -> ResonanceSearch:
    """Detect dips in dB magnitude data and return their measured properties.

    Parameters
    ----------
    frequencies : array_like, shape (N,)
        Sample frequencies in Hz, in strictly increasing order. At least
        three samples are required.
    magnitude_db : array_like, shape (N,)
        Finite real dB magnitude at each frequency. For a network analysis,
        use the stored ``magnitude_db`` array. No unit conversion or
        normalization is applied.
    min_dip_depth_db : float, default 1.0
        Minimum dip prominence in dB. Must be positive. Prominence is
        measured by ``scipy.signal.find_peaks`` on the inverted magnitude
        data.
    min_Q : float or None, default 1e4
        Lower Q limit, corresponding to a maximum dip width of approximately
        ``frequency / min_Q`` Hz. Wider dips are allowed with lower values.
        If None, this width limit is disabled.
    max_Q : float or None, default 1e7
        Upper Q limit, corresponding to a minimum dip width of approximately
        ``frequency / max_Q`` Hz. Narrower dips are allowed with higher
        values. If None, this width limit is disabled. Both Q limits must
        be positive, with ``min_Q < max_Q`` when both are supplied.
    fmin, fmax : float or None, default None
        Inclusive frequency bounds in Hz for dip centres. If either is
        None, that bound is not applied. Prominence and width are measured
        using the full input data.
    min_separation_hz : float or None, default 0.0
        Maximum frequency difference in Hz for two candidates to be
        considered neighbours, including the limit itself. Must be
        nonnegative. If None, spacing is not checked. If zero, only
        candidates at identical frequencies are considered neighbours.
    require_isolation : bool, default True
        If True, every candidate with a neighbour is rejected. If False,
        candidates are considered in order of increasing magnitude at the
        dip minimum. A candidate is accepted unless it is a neighbour of
        one already accepted. This order is based on the dip minimum,
        not prominence.
    expected_resonances : int or None, default None
        Expected number of candidates after checking spacing. If more are
        found, only this many with the largest prominence are retained.
        If fewer are found, all are retained. A warning is issued in either
        case. Must be at least 1. If None, the count is not checked or limited.
    label : str or None, default None
        Text identifying the measurement in warnings and displayed results.

    Returns
    -------
    ResonanceSearch
        Accepted candidates in increasing frequency order, available through
        ``candidates``, with their frequencies in ``resonance_frequencies_hz``.
        Candidates rejected by the spacing or count filters are listed in
        ``rejected`` with their reasons. Candidate indices refer to the
        supplied arrays, which are not modified, stored, or saved.

    Notes
    -----
        Widths are measured at half prominence on the dB magnitude data.
        Q-based width limits are converted to samples using the mean
        frequency spacing, then rounded up to whole samples. The
        ``q_estimate`` is frequency divided by measured width, not a fitted
        resonator quality factor. Dips excluded by prominence, width, or
        frequency bounds are not recorded in ``rejected``.

    Raises
    ------
    ValueError
        The input arrays have invalid shapes, fewer than three samples,
        non-increasing frequencies, or non-finite or complex dB values,
        or the filter limits are invalid.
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
    for name, bound in (("fmin", fmin), ("fmax", fmax)):
        if bound is not None and (not np.isfinite(bound) or bound < 0):
            raise ValueError(f"{who}{name}={bound}: must be finite and nonnegative or None.")
    if fmin is not None and fmax is not None and fmin > fmax:
        raise ValueError(f"{who}fmin must not exceed fmax.")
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
        "fmin": fmin,
        "fmax": fmax,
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
        if (fmin is None or candidate.frequency_hz >= fmin)
        and (fmax is None or candidate.frequency_hz <= fmax)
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
    """Convert a Q limit to a dip width in samples, rounded up.

    If ``q`` is None, an array filled with ``floor`` is returned.
    """
    if q is None:
        return np.full(len(frequencies), floor)
    return np.ceil(frequencies / q / point_spacing_hz)


# ─── Rejection passes ─────────────────────────────────────────────────────────
#
# Each pass returns (kept, rejected), with a reason for each rejection.


def _separation_pass(candidates, min_separation_hz: float):
    """Reject every candidate with a neighbour within the separation limit.

    The limit is inclusive. If A and B are too close, and B and C are too
    close, all three are rejected. The nearest neighbour is identified in
    each rejection reason. Returns ``(accepted, rejected)`` in frequency
    order.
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
    """Select separated candidates, starting with the lowest dip magnitude.

    Candidates are considered in order of increasing
    ``trace_db[candidate.index]``. A candidate is rejected if its distance
    from an accepted candidate is at most ``min_separation_hz``; otherwise,
    it is accepted. Returns ``(accepted, rejected)``, with accepted
    candidates in increasing frequency order.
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
    """Limit the candidate count, retaining the most prominent dips.

    Returns ``(accepted, rejected)``. If the count exceeds ``expected``,
    only the ``expected`` most prominent candidates are retained. Otherwise,
    all candidates are retained. A warning is issued if the input count
    differs from ``expected``.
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
    """Detect resonances in the network-analysis output for one module.

    The module output is modified in place: ``results["resonance_search"]``
    is replaced with ``search.to_dict()``, even if saving is disabled.
    The measurement arrays are not modified. To store later edits to the
    returned search object, use ``attach_resonance_search()``.

    Args:
        na_module_output: Output of a network-analysis measurement for one
            module, selected as ``netanal[module_id]``. Requires
            ``measurement="netanal"`` and ``results`` containing
            ``frequencies`` (Hz) and ``magnitude_db`` (dB). Frequencies may
            be in increasing or decreasing order.
        label: Text for search messages and the filename on a first save.
            If None and the module number is recorded, "module N" is used
            for messages. This generated label is not used in the filename.
        save: If True, the measurement is saved. If False, it is not saved.
            If None, saving is controlled by ``store.autosave_enabled()``.
            An existing file is updated; otherwise, a new file is created.
            A warning is issued if saving fails.
        **kwargs: Detection and filter arguments passed to ``find_resonances()``.

    Returns:
        ResonanceSearch: Candidate properties and filter settings. Indices
        refer to the original measurement arrays in measurement order.
        The module number and ``results["sweep_amplitude"]`` are recorded
        as defaults for ``to_catalog()``.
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
    """Load a resonance search from a module's network-analysis output.

    The search is reconstructed from ``results["resonance_search"]``.
    Version-1 sample indices are mapped to ``results["frequencies"]`` in
    measurement order. No file is read, detection is not repeated, and the
    measurement dictionary is not modified.
    """
    trace = na_module_output["results"]
    return ResonanceSearch.from_dict(
        trace["resonance_search"], frequencies=trace["frequencies"])


def attach_resonance_search(
    na_module_output: dict, search: ResonanceSearch, *,
    save: bool | None = None, label: str | None = None,
) -> None:
    """Store a resonance search in the network-analysis output for one module.

    The output is modified in place: ``results["resonance_search"]`` is
    replaced with ``search.to_dict()``. This happens even if saving is
    disabled or fails. To store later edits to the search object, call
    this function again.

    Args:
        na_module_output: Output of a network-analysis measurement for one
            module. The search indices must refer to its measurement arrays.
        search: Resonance search to store.
        save: If True, the measurement is saved. If False, it is not saved.
            If None, saving is controlled by ``store.autosave_enabled()``.
            Existing files are updated. A warning is issued if saving fails.
        label: Filename label when creating a file. Existing filenames are
            kept. ``search.label`` is not changed.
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
    """Identify resonators with two nearby dips in a sweep section.

    The multisweep output is not modified, and no resonators are removed.

    Args:
        ms_module_output: Output of a multisweep measurement for one module,
            with sweep sections at
            ``results[amplitude_step][direction][resonator_name]``.
        min_separation_hz: Maximum frequency difference in Hz for a pair of
            dips to be reported, including the limit itself. Must be
            nonnegative. Use ``float("inf")`` to include any section with
            at least two detected dips.
        min_prominence_db: Minimum dip prominence in dB. Must be positive.
        min_dip_spacing_hz: Minimum spacing in Hz for detecting separate
            dips. Must be positive. This is converted to a sample distance
            using the median absolute frequency step, rounded to the nearest
            integer, with a minimum of one sample. Dips excluded by this
            detection limit are not considered when checking for nearby pairs.
        iq_key: Sweep section dictionary key for complex IQ or linear
            magnitude data, such as "iq_counts" or "iq_volts". The data are
            converted to dB before detection. Do not select data already in dB.
        iteration: Amplitude-step key to inspect. If None, all steps are used.
        direction: "upward" or "downward". If None, both directions are used.

    Returns:
        list[str]: Resonator names, each included once if a pair is found in
        any selected sweep section. Names are in the order of the first
        matching section in the input dictionaries.

    Raises:
        ValueError: Thresholds are invalid or no sections match the requested
            iteration and direction.
        KeyError: An inspected section is missing ``iq_key``.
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
    """Convert IQ data to dB magnitude relative to the median magnitude.

    Zeros are replaced with the smallest positive magnitude before
    conversion. If no magnitude is positive, ValueError is raised.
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
    """Check whether a sweep section contains a pair of nearby dips.

    Prominence and sample-spacing limits are applied before comparing dip
    frequencies. Returns True if their separation is at most
    ``min_separation_hz``, or False if no pair is found. Fewer than three
    samples or an all-zero IQ array also give False.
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
