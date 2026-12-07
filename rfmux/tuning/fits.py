"""Fit skewed, nonlinear, and circle models to resonator sweep sections.

A sweep section is one resonator's measurement at one amplitude in one
direction. With :func:`fit_sweeps`, the multisweep output for one module is
modified in place. Results are stored in each section's ``fits[model]``
dictionary. The model functions below reconstruct curves from those results.

The nonlinear model and fitter are adapted from citkid
(https://github.com/loganfoote/citkid), Apache License 2.0. In this version,
Numba and cable delay are omitted, and gain is estimated from samples at
both ends of the sweep section.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from . import store
from .sweep_results import (
    _iteration_matching_amplitude,
    _refuse_container,
    _refuse_netanal,
)

__all__ = [
    "MODELS",
    "BIFURCATION_A",
    "FitFailed",
    "fit_sweeps",
    "select_sweeps_at_amplitude",
    "fit_section",
    "FIT_PARAMS",
    "collect_fit_params",
    "skewed_model_magnitude",
    "nonlinear_model_iq",
    "gain_corrected_iq",
    "centered_iq",
    "s21_skewed",
    "fit_skewed",
    "nonlinear_iq",
    "get_y_nonlinear",
    "guess_p0_nonlinear",
    "fit_nonlinear_iq",
    "remove_gain",
    "calculate_residuals",
    "circle_fit_pratt",
    "center_resonance_iq_circle",
]

#: The models :func:`fit_sweeps` knows how to run, and the default set.
MODELS = ("skewed", "nonlinear", "circle")

#: Parameters of the nonlinear model, in the order its fitter works in.
NONLINEAR_PARAMS = ("fr", "Qr", "amp", "phi", "a", "i0", "q0")

#: Bifurcation threshold (Swenson et al. 2013). Above this value, the model
#: selects a stable branch using the acquisition direction.
BIFURCATION_A = 4 * np.sqrt(3) / 9

#: Parameters of the skewed Lorentzian. ``Qc`` and ``Qi`` are derived from the
#: other three Qs; their errors propagate the fitted Qs' full covariance.
SKEWED_PARAMS = ("fr", "Qr", "Qc", "Qi", "Qcre", "Qcim", "A")
SKEWED_FITTED_PARAMS = ("fr", "Qr", "Qcre", "Qcim", "A")

#: Parameters exposed in tables and displays. Circle fits store centre and
#: radius separately; derived nonlinear Qc and Qi are not listed here.
FIT_PARAMS = {"skewed": SKEWED_PARAMS, "nonlinear": NONLINEAR_PARAMS}


class FitFailed(Exception):
    """A fit failed; the reason is included in the exception message."""


@contextmanager
def _suppress_optimizer_warnings():
    """Suppress optimizer warnings during fitting.

    The process-wide warning filter is set before worker threads start and
    restored after they finish. Separate contexts in each thread could
    restore conflicting filters.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        yield


def fit_sweeps(
    ms_module_output: Mapping,
    *,
    models: str | Sequence[str] = MODELS,
    sections: Iterable[Mapping] | None = None,
    at_bias: bool = False,
    names=None,
    iterations=None,
    directions=None,
    approx_Qr: float = 1e4,
    normalize: bool = True,
    fr_limit_hz: float | None = None,
    fit_nonlinearity: bool = True,
    n_extrema_points: int = 5,
    max_residual: float = 0.1,
    max_workers: int | None = None,
    progress_callback=None,
    save=None,
    label=None,
) -> None:
    """Fit selected sweep sections from a multisweep measurement.

    A sweep section is one resonator's measurement at one amplitude in one
    direction. The multisweep output is modified in place: fit results are
    stored in each selected section's ``fits[model]`` dictionary. Existing
    results are replaced only for the requested models.

    Only sections that match every supplied selection filter are fitted.

    Args:
        ms_module_output: Output of a multisweep measurement for one module:
            ``multisweep_output[crs.module[m].index()]``.
        models: One model name or a list or tuple of names: "skewed",
            "nonlinear", or "circle". Defaults to all three.
        sections: Sweep section dictionaries to fit, or None for all.
            Pass the original dictionaries from this module, not copies.
            Repeated entries are fitted once, in stored order. To select
            by amplitude, use ``select_sweeps_at_amplitude()``.
        at_bias: Fit only the amplitude step closest to each resonator's
            bias amplitude in the catalog saved with the measurement.
        names: Resonator name, list, tuple, or set of names, or None for all.
        iterations: Amplitude-step index, list, tuple, or set of indices,
            or None for all.
        directions: Sweep direction, list, tuple, or set of directions,
            or None for all.
        approx_Qr: Initial estimate of the loaded quality factor for the
            skewed fit.
        normalize: Divide the section's IQ data by its last sample before
            fitting the skewed model.
        fr_limit_hz: Maximum distance, in Hz, between the skewed fit's
            resonance frequency and the section's middle frequency sample.
            If None, the limit is 37.5% of the section's frequency span.
            The bounds are restricted to the measured frequency range.
        fit_nonlinearity: Fit the nonlinear model's nonlinearity parameter
            ``a``. If False, it is constrained near zero.
        n_extrema_points: Number of samples at each end of the frequency
            range used to estimate gain for the nonlinear fit.
        max_residual: Maximum accepted nonlinear-fit error: complex RMS
            error divided by the mean magnitude of the gain-corrected data.
        max_workers: Number of worker threads. If None, one worker thread
            is used per CPU, up to four threads.
        progress_callback: Called with ``(completed, total)`` as fit results
            are collected in stored section order.
        save: If True, the updated multisweep is saved. If False, it is not
            saved. If None, saving is controlled by ``store.autosave_enabled()``.
        label: Filename label when creating a file. Existing filenames
            are kept.

    Notes:
        For each fit, ``failed_because`` is set to None on success or to a
        failure message. If the residual exceeds ``max_residual`` for a
        nonlinear fit, the fitted parameters are retained.

    Raises:
        TypeError: The input is a full measurement container rather than
            one module's result, is a network-analysis result, or uses
            an unsupported filter or models argument.
        KeyError: Required fields are missing from the module result.
        ValueError: A model or resonator name is unknown, sections contains
            entries that do not belong to this module, or no sections match.
    """
    sections = _select_sections(
        ms_module_output,
        entries=sections,
        names=names,
        iterations=iterations,
        directions=directions,
    )
    if at_bias:
        matched = {
            name: _iteration_matching_amplitude(ms_module_output, name, None)
            for name in {section["name"] for section in sections}
        }
        sections = [
            section for section in sections
            if section["iteration"] == matched[section["name"]]
        ]
        if not sections:
            raise ValueError("Nothing to fit at the matched bias amplitudes.")
    _fit_sections(
        sections,
        models=models,
        approx_Qr=approx_Qr,
        normalize=normalize,
        fr_limit_hz=fr_limit_hz,
        fit_nonlinearity=fit_nonlinearity,
        n_extrema_points=n_extrema_points,
        max_residual=max_residual,
        max_workers=max_workers,
        progress_callback=progress_callback,
    )
    store.maybe_save(ms_module_output, "multisweep", save=save, label=label)


def select_sweeps_at_amplitude(
    ms_module_output: Mapping,
    *,
    amplitude: float | None = None,
    names=None,
    directions=None,
) -> list[dict]:
    """Select sweep sections at the closest measured amplitude for each resonator.

    The original sweep section dictionaries are returned in stored order,
    without fitting, copying, or saving. Pass them to
    ``fit_sweeps(..., sections=...)`` to fit the selection.

    Args:
        ms_module_output: Output of a multisweep measurement for one module.
        amplitude: Target amplitude in DAC units. If None, each resonator's
            bias amplitude from the catalog in ``call_params`` is used.
        names: Resonator names to include, as in :func:`fit_sweeps`.
        directions: Sweep directions to include, as in :func:`fit_sweeps`.

    Notes:
        Amplitudes are matched using
        :func:`~rfmux.tuning.sweep_results.find_iteration_matching_amplitude`.
        There is no maximum allowed difference from the target amplitude.
        If two steps are equally close, the first acquired step is selected.
        Check ``sweep_amplitude`` in the returned sections if a tolerance
        is required.
    """
    sections = _select_sections(
        ms_module_output, names=names, directions=directions
    )
    wanted = {s["name"] for s in sections}
    at_bias = {
        name: _iteration_matching_amplitude(ms_module_output, name, amplitude)
        for name in wanted
    }
    sections = [
        s for s in sections if s["iteration"] == at_bias[s["name"]]
    ]
    if not sections:
        raise ValueError(
            f"No section of {sorted(wanted)[:4]} at its matched amplitude "
            f"survived directions={directions!r}."
        )
    return [section["entry"] for section in sections]


def fit_section(
    entry: dict,
    *,
    models: str | Sequence[str] = MODELS,
    approx_Qr: float = 1e4,
    normalize: bool = True,
    fr_limit_hz: float | None = None,
    fit_nonlinearity: bool = True,
    n_extrema_points: int = 5,
    max_residual: float = 0.1,
) -> dict:
    """Fit one sweep section and return its ``fits`` dictionary.

    The section is modified in place. Existing results are replaced only
    for the requested models.

    Args:
        entry: Original sweep section dictionary from a multisweep result.
            The ``frequencies`` and ``iq_counts`` arrays are fitted.
        models: One model name or a list or tuple of names from :data:`MODELS`.
        approx_Qr, normalize, fr_limit_hz, fit_nonlinearity, n_extrema_points,
        max_residual: As described in :func:`fit_sweeps`.

    Returns:
        dict: The section's ``fits`` dictionary, not a copy.

    Notes:
        Failures are recorded separately for each model. If fitting fails
        for one model, fitting is still attempted for the remaining models.

    Raises:
        ValueError: No models are requested, a model name is unknown, or
            ``frequencies`` or ``iq_counts`` is missing or None.
    """
    models = _resolve_models(models)

    frequencies = entry.get("frequencies")
    iq_counts = entry.get("iq_counts")
    if frequencies is None or iq_counts is None:
        missing = [
            k for k in ("frequencies", "iq_counts") if entry.get(k) is None
        ]
        raise ValueError(
            f"This section has no {' or '.join(missing)}, so there is "
            f"nothing to fit. Its keys are {sorted(entry)}."
        )

    frequencies = np.asarray(frequencies, dtype=float)
    iq_counts = np.asarray(iq_counts)
    fits = entry.setdefault("fits", {})
    for model in models:
        try:
            fits[model] = _FITTERS[model](
                frequencies,
                iq_counts,
                sweep_direction=entry.get("sweep_direction"),
                approx_Qr=approx_Qr,
                normalize=normalize,
                fr_limit_hz=fr_limit_hz,
                fit_nonlinearity=fit_nonlinearity,
                n_extrema_points=n_extrema_points,
                max_residual=max_residual,
            )
        except Exception as exc:
            fits[model] = _failed_fit(model, exc)
        if model == "skewed":
            fits[model]["normalized"] = bool(normalize)
    return fits


# ─── Reading the fits back ────────────────────────────────────────────────────


def skewed_model_magnitude(entry: Mapping) -> np.ndarray:
    """Return the fitted skewed model at the sweep section's frequencies.

    If the fit was normalized, the returned magnitude is on the same scale
    as ``np.abs(entry["iq_counts"] / entry["iq_counts"][-1])``.
    Otherwise, it is on the same scale as ``np.abs(entry["iq_counts"])``.

    Raises:
        ValueError: No skewed fit parameters are available for this section.
    """
    fit = (entry.get("fits") or {}).get("skewed")
    if fit is None:
        raise ValueError("This section has no skewed fit. Run fit_sweeps first.")
    params = fit["params"]
    if params is None:
        raise ValueError(
            f"The skewed fit did not converge: {fit.get('failed_because')}"
        )
    return s21_skewed(
        np.asarray(entry["frequencies"], dtype=float),
        params["fr"],
        params["Qr"],
        params["Qcre"],
        params["Qcim"],
        params["A"],
    )


def nonlinear_model_iq(entry: Mapping) -> np.ndarray:
    """Return the fitted nonlinear IQ model at the sweep section's frequencies.

    If a gain estimate is stored with the fit, the model is multiplied by
    that gain to restore readout counts. Otherwise, the model values are
    returned unchanged.

    Raises:
        ValueError: No nonlinear fit parameters are available for this section.
    """
    fit = (entry.get("fits") or {}).get("nonlinear")
    if fit is None:
        raise ValueError("This section has no nonlinear fit. Run fit_sweeps first.")
    params = fit["params"]
    if params is None:
        raise ValueError(
            f"The nonlinear fit did not converge: {fit.get('failed_because')}"
        )
    gain = fit.get("gain")
    model = nonlinear_iq(
        np.asarray(entry["frequencies"], dtype=float),
        *(params[p] for p in NONLINEAR_PARAMS),
        sweep_direction=entry.get("sweep_direction"),
    )
    return model if gain is None else model * gain


def gain_corrected_iq(entry: Mapping) -> np.ndarray:
    """Return the sweep section's IQ data divided by the estimated readout gain.

    The gain estimate is taken from the stored nonlinear fit.

    Raises:
        ValueError: No nonlinear gain estimate is available for this section.
    """
    fit = (entry.get("fits") or {}).get("nonlinear")
    gain = (fit or {}).get("gain")
    if gain is None:
        raise ValueError(
            "This section has no nonlinear-fit gain estimate. Run "
            "fit_sweeps(..., models=('nonlinear',)) on it first."
        )
    return np.asarray(entry["iq_counts"]) / gain


def centered_iq(entry: Mapping) -> np.ndarray:
    """Return the sweep section's IQ data with the fitted circle centre subtracted.

    Raises:
        ValueError: No fitted circle centre is available for this section.
    """
    fit = (entry.get("fits") or {}).get("circle")
    if not fit or fit.get("center") is None:
        raise ValueError(
            "This section has no circle fit. Run "
            "fit_sweeps(..., models=('circle',)) on it first."
        )
    return np.asarray(entry["iq_counts"]) - fit["center"]


def collect_fit_params(
    ms_module_output: Mapping,
    model: str,
    *,
    names=None,
    iterations=None,
    directions=None,
) -> list[dict]:
    """Collect fitted parameters for one model, with one row per sweep section.

    For example::

        rows = collect_fit_params(ms_module_output, "skewed")
        plt.hist([r["params"]["Qi"] for r in rows], bins=40)

    Args:
        ms_module_output: Output of a multisweep measurement for one module.
        model: Model name from :data:`FIT_PARAMS`.
        names: Resonator names to include, as in :func:`fit_sweeps`.
        iterations: Amplitude-step indices to include, as in :func:`fit_sweeps`.
        directions: Sweep directions to include, as in :func:`fit_sweeps`.

    Returns:
        list[dict]: Rows in stored section order, with ``name``, ``iteration``,
        ``direction``, ``amplitude``, ``params``, ``errors``, and
        ``failed_because``. The stored parameter dictionary is returned
        without copying. The stored error dictionary is also returned unless
        it is missing or empty, in which case a new empty dictionary is used.

    Notes:
        Fits without parameters are omitted. Fits rejected by ``max_residual``
        are included; filter on ``failed_because`` to exclude them.
    """
    if model not in FIT_PARAMS:
        raise ValueError(
            f"Unknown model {model!r}: named parameters come from "
            f"{tuple(FIT_PARAMS)}."
            + (" The circle fit records a centre and a radius; read those off "
               "the entry, or use centered_iq()." if model == "circle" else "")
        )

    sections = _select_sections(
        ms_module_output, names=names, iterations=iterations,
        directions=directions, allow_empty=True,
    )
    rows = []
    for section in sections:
        fit = (section["entry"].get("fits") or {}).get(model)
        if fit is None or fit.get("params") is None:
            continue
        rows.append(
            {
                "name": section["name"],
                "iteration": section["iteration"],
                "direction": section["direction"],
                "amplitude": section["entry"].get("sweep_amplitude"),
                "params": fit["params"],
                "errors": fit.get("errors") or {},
                "failed_because": fit.get("failed_because"),
            }
        )
    return rows


# ─── Selecting what to fit ────────────────────────────────────────────────────


def _iter_sections(ms_module_output: Mapping):
    """Yield each sweep section with its name, amplitude-step index, and direction."""
    _refuse_container(ms_module_output)
    _refuse_netanal(ms_module_output)
    for iteration, by_direction in ms_module_output["results"].items():
        for direction, sections in by_direction.items():
            for name, entry in sections.items():
                yield {
                    "name": name,
                    "iteration": int(iteration),
                    "direction": direction,
                    "entry": entry,
                }


def _as_filter(wanted, what: str) -> set | None:
    """Convert filter values to a set, or return None for no restriction."""
    if wanted is None:
        return None
    if isinstance(wanted, (str, int, np.integer)):
        return {wanted}
    if not isinstance(wanted, (Sequence, set, frozenset)):
        raise TypeError(
            f"{what} must be a single value, sequence, or set; got "
            f"{type(wanted).__name__}."
        )
    return set(wanted)


def _filter_names(names, available: set[str]) -> set[str]:
    """Return the requested names, raising ValueError for names not measured."""
    wanted = _as_filter(names, "names")
    if wanted is None:
        return set(available)
    unknown = sorted(wanted - available)
    if unknown:
        listed = sorted(available)[:4]
        more = " …" if len(available) > 4 else ""
        raise ValueError(
            f"names {unknown} were not swept. Available resonators: "
            f"{listed}{more}."
        )
    return wanted


def _select_sections(
    ms_module_output: Mapping, *, names=None, iterations=None, directions=None,
    allow_empty: bool = False, entries: Iterable[Mapping] | None = None,
) -> list[dict]:
    """Return matching sweep sections in stored order.

    If ``allow_empty`` is False, ValueError is raised when no sections match.
    """
    sections = list(_iter_sections(ms_module_output))
    if not sections and not allow_empty:
        raise ValueError("There are no sections in this result to fit.")

    keep_entries = None if entries is None else {id(entry) for entry in entries}
    if keep_entries is not None:
        available = {id(section["entry"]) for section in sections}
        if keep_entries - available:
            raise ValueError(
                "sections must be original sweep entries from this module."
            )
        if not keep_entries:
            raise ValueError("Nothing to fit: sections is empty.")

    keep_names = _filter_names(names, {s["name"] for s in sections})
    keep_iterations = _as_filter(iterations, "iterations")
    keep_directions = _as_filter(directions, "directions")

    selected = [
        s
        for s in sections
        if s["name"] in keep_names
        and (keep_entries is None or id(s["entry"]) in keep_entries)
        and (keep_iterations is None or s["iteration"] in keep_iterations)
        and (keep_directions is None or s["direction"] in keep_directions)
    ]
    if not selected and not allow_empty:
        raise ValueError(
            f"Nothing to fit: names={names!r}, iterations={iterations!r}, "
            f"directions={directions!r} selected none of the "
            f"{len(sections)} sections in this result. It has iterations "
            f"{sorted({s['iteration'] for s in sections})} and directions "
            f"{sorted({s['direction'] for s in sections})}."
        )
    return selected


def _resolve_models(models: str | Sequence[str]) -> tuple[str, ...]:
    """Validate model names and return a tuple."""
    if isinstance(models, str):
        models = (models,)
    resolved = tuple(models)
    if not resolved:
        raise ValueError(
            f"models is empty: nothing would be fitted. Pass at least one of "
            f"{MODELS}."
        )
    unknown = [m for m in resolved if m not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Must be from {MODELS}.")
    return resolved


# ─── Running the fits ─────────────────────────────────────────────────────────


def _fit_sections(
    sections: list[dict],
    *,
    models: str | Sequence[str] = MODELS,
    approx_Qr: float = 1e4,
    normalize: bool = True,
    fr_limit_hz: float | None = None,
    fit_nonlinearity: bool = True,
    n_extrema_points: int = 5,
    max_residual: float = 0.1,
    max_workers: int | None = None,
    progress_callback=None,
) -> None:
    """Fit sweep sections in place, reporting progress in stored order."""
    models = _resolve_models(models)
    fit_options = {
        "models": models,
        "approx_Qr": approx_Qr,
        "normalize": normalize,
        "fr_limit_hz": fr_limit_hz,
        "fit_nonlinearity": fit_nonlinearity,
        "n_extrema_points": n_extrema_points,
        "max_residual": max_residual,
    }

    def fit_one(section: dict) -> dict:
        entry = section["entry"]
        try:
            return fit_section(entry, **fit_options)
        except Exception as exc:
            # Invalid section data must replace any results from an earlier run.
            fits = entry.setdefault("fits", {}) if isinstance(entry, dict) else {}
            for model in models:
                fits[model] = _failed_fit(model, exc)
                if model == "skewed":
                    fits[model]["normalized"] = bool(normalize)
            return fits

    if max_workers is None:
        max_workers = min(4, os.cpu_count() or 1)

    total = len(sections)
    with _suppress_optimizer_warnings(), ThreadPoolExecutor(
        max_workers=max(1, max_workers)
    ) as executor:
        # Preserve section order in progress callbacks.
        submitted = [executor.submit(fit_one, s) for s in sections]

        for completed, future in enumerate(submitted, start=1):
            future.result()

            if progress_callback is not None:
                progress_callback(completed, total)


def _failed_fit(model: str, exc: Exception) -> dict:
    reason = f"{type(exc).__name__}: {exc}"
    if model == "circle":
        return {"center": None, "radius": None, "failed_because": reason}
    result = {"params": None, "errors": None, "failed_because": reason}
    if model == "nonlinear":
        result.update(gain=None, residual=float("inf"))
    return result


def _skewed_fit(frequencies, iq_counts, *, approx_Qr, normalize, fr_limit_hz, **_):
    """Fit the skewed Lorentzian and return a result dictionary."""
    try:
        params, errors = fit_skewed(
            frequencies,
            iq_counts,
            approx_Qr=approx_Qr,
            normalize=normalize,
            fr_limit_hz=fr_limit_hz,
        )
    except FitFailed as exc:
        return {"params": None, "errors": None, "failed_because": str(exc)}
    return {"params": params, "errors": errors, "failed_because": None}


def _nonlinear_fit(
    frequencies, iq_counts, *, fit_nonlinearity, n_extrema_points, max_residual,
    sweep_direction=None, **_
):
    """Correct for gain, fit the nonlinear model, and return a result dictionary."""
    result = {
        "params": None,
        "errors": None,
        "residual": float("inf"),
        "gain": None,
        "failed_because": None,
    }
    try:
        corrected, gain = remove_gain(
            frequencies, iq_counts, n_extrema_points=n_extrema_points
        )
    except FitFailed as exc:
        result["failed_because"] = str(exc)
        return result

    result["gain"] = gain
    try:
        params, errors, residual = fit_nonlinear_iq(
            frequencies, corrected, fit_nonlinearity=fit_nonlinearity,
            sweep_direction=sweep_direction
        )
    except FitFailed as exc:
        result["failed_because"] = str(exc)
        return result

    result["params"] = params
    result["errors"] = errors
    result["residual"] = residual
    if residual > max_residual:
        # Keep rejected parameters for inspection.
        result["failed_because"] = (
            f"residual {residual:.3g} is above max_residual={max_residual:g}"
        )
    return result


def _circle_fit(frequencies, iq_counts, **_):
    """Fit an algebraic circle and return a result dictionary."""
    xc, yc, radius = circle_fit_pratt(iq_counts.real, iq_counts.imag)
    if xc is None:
        return {
            "center": None,
            "radius": None,
            "failed_because": "the circle fit did not solve; see circle_fit_pratt",
        }
    return {
        "center": complex(xc, yc),
        "radius": float(radius),
        "failed_because": None,
    }


_FITTERS = {
    "skewed": _skewed_fit,
    "nonlinear": _nonlinear_fit,
    "circle": _circle_fit,
}


# ─── The skewed Lorentzian ────────────────────────────────────────────────────


def s21_skewed(f, fr, Qr, Qcre, Qcim, A):
    """Evaluate the skewed Lorentzian magnitude from the hidfmux implementation.

    The asymmetry is determined by the complex coupling
    ``Qe = Qcre + 1j*Qcim``. A multiplicative penalty is applied when the
    effective ``Qc`` is near or below ``Qr``.

    Args:
        f (np.ndarray): Frequencies (Hz).
        fr (float): Resonance frequency (Hz).
        Qr (float): Loaded quality factor.
        Qcre (float): Real part of the complex coupling quality factor.
        Qcim (float): Imaginary part of the complex coupling quality factor.
        A (float): Overall magnitude scale.

    Returns:
        np.ndarray: Modelled ``|S21|``, including the penalty. Values outside
        the accepted parameter domain and non-finite magnitudes are returned
        as ``inf``.
    """
    if Qcre <= 1e-9 or Qr <= 1e-9 or abs(fr) < 1e-12:
        return np.full_like(f, np.inf)

    Qe = Qcre + 1j * Qcim
    Qc_eff = abs(Qe) ** 2 / Qcre

    penalty_factor = 1.0
    if Qc_eff < Qr * 1.05:  # within 5% of the physical boundary
        ratio = Qc_eff / Qr
        if ratio < 0.5:  # far into the unphysical regime
            return np.full_like(f, np.inf)
        elif ratio < 1.0:  # unphysical, but not extreme
            penalty_factor = 1 + 100 * (1 - ratio) ** 2
        else:  # physical, but close enough to discourage
            penalty_factor = 1 + 5 * (1.05 - ratio) ** 2

    x = (f - fr) / fr
    with np.errstate(divide="ignore", invalid="ignore"):
        s21 = A * (1 - (Qr / Qe) / (1 + 2j * Qr * x))

    magnitude = np.abs(s21) * penalty_factor
    magnitude[~np.isfinite(magnitude)] = np.inf
    return magnitude


def fit_skewed(
    frequencies,
    s21,
    *,
    approx_Qr: float = 1e4,
    normalize: bool = True,
    fr_limit_hz: float | None = None,
) -> tuple[dict, dict]:
    """Fit the skewed Lorentzian model to a sweep section's IQ magnitude.

    Args:
        frequencies (np.ndarray): Frequencies (Hz).
        s21 (np.ndarray): Complex IQ data. Only the magnitude is fitted.
        approx_Qr (float): Initial estimate of the loaded quality factor.
        normalize (bool): If True, the IQ data are divided by the last sample
            before fitting.
        fr_limit_hz (float | None): Maximum distance, in Hz, between the fitted
            resonance frequency and the middle frequency sample. If None,
            the limit is 37.5% of the section's frequency span. The bounds
            are restricted to the measured frequency range.

    Returns:
        tuple[dict, dict]: ``(params, errors)``. Both dictionaries contain
        ``fr``, ``Qr``, ``Qc``, ``Qi``, ``Qcre``, ``Qcim``, and ``A``.
        Errors are one-sigma uncertainties. For the derived ``Qc`` and ``Qi``,
        uncertainties are calculated by first-order propagation of the full
        fit covariance, including correlations.

    Notes:
        The uncertainty approximation may be poor near zero internal loss.
        A lossless result is represented by ``Qi = inf`` with infinite
        uncertainty and is not treated as a failed fit.

    Raises:
        FitFailed: The data cannot be fitted or normalized, optimization
            fails, or the fitted parameters or covariance are invalid.
        ValueError: The frequency and IQ arrays have different shapes.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    s21 = np.asarray(s21)
    if frequencies.shape != s21.shape:
        raise ValueError(
            f"frequencies has {frequencies.shape} points and s21 has "
            f"{s21.shape}: these are not the same trace."
        )
    if frequencies.size < 5:
        raise FitFailed(
            f"{frequencies.size} points is too few to fit five parameters"
        )

    if normalize:
        if abs(s21[-1]) < 1e-15:
            raise FitFailed(
                "the last section point is zero, so the trace cannot be "
                "normalized to it"
            )
        s21 = s21 / s21[-1]
    magnitude = np.abs(s21)

    # Centre the frequency bound on the section's middle sample.
    middle = frequencies[frequencies.size // 2]
    if fr_limit_hz is None:
        fr_limit_hz = abs(frequencies[-1] - frequencies[0]) * 0.375
    fr_low = max(frequencies.min(), middle - fr_limit_hz)
    fr_high = min(frequencies.max(), middle + fr_limit_hz)
    if not fr_high > fr_low:
        raise FitFailed(
            f"fr_limit_hz={fr_limit_hz:g} gives empty frequency bounds around "
            f"{middle * 1e-6:.3f} MHz"
        )

    within = np.flatnonzero((frequencies >= fr_low) & (frequencies <= fr_high))
    fr_guess = frequencies[within[np.argmin(magnitude[within])]]
    a_guess = float(np.mean(magnitude[within]))

    # Qcre starts at 1.5 * Qr so the initial guess is on the physical side of
    # the Qc > Qr boundary s21_skewed penalises.
    initial = [fr_guess, approx_Qr, 1.5 * approx_Qr, 0.0, a_guess]
    bounds = (
        [fr_low, 1e2, 1.5e2, -np.inf, 0],
        [fr_high, 1e9, 1e9, np.inf, np.inf],
    )

    try:
        fitted, covariance = curve_fit(
            s21_skewed, frequencies, magnitude, p0=initial, bounds=bounds, maxfev=5000
        )
    except (RuntimeError, ValueError) as exc:
        raise FitFailed(f"Optimization failed: {exc}") from None
    except Exception as exc:  # linalg failures inside curve_fit, mostly
        raise FitFailed(f"Fit failed: {exc}") from None

    if not np.all(np.isfinite(fitted)):
        raise FitFailed("the fit returned non-finite parameters")
    if not np.all(np.isfinite(covariance)):
        raise FitFailed(
            "the covariance matrix is not finite, so the fit did not constrain "
            "the parameters"
        )
    errors = np.sqrt(np.diag(covariance))

    fr, Qr, Qcre, Qcim, A = fitted
    Qe = Qcre + 1j * Qcim
    Qc = abs(Qe) ** 2 / Qcre if Qcre > 1e-9 else np.nan
    if not (Qcre > 1e-9 and Qr > 1e-9 and Qc >= Qr):
        raise FitFailed(
            f"the fit converged on an unphysical resonator: Qc={Qc:.4g} is "
            f"below Qr={Qr:.4g}, which implies negative internal loss"
        )

    with np.errstate(divide="ignore"):
        inverse_Qi = 1.0 / Qr - 1.0 / Qc
    # Qi = inf when the internal loss vanishes, which is a lossless resonator
    # rather than a failed fit.
    Qi = np.inf if inverse_Qi <= 1e-15 else 1.0 / inverse_Qi

    params = dict(
        zip(SKEWED_PARAMS, (float(fr), float(Qr), float(Qc), float(Qi),
                            float(Qcre), float(Qcim), float(A)))
    )
    errors = {
        name: float(err) for name, err in zip(SKEWED_FITTED_PARAMS, errors)
    }
    # Qc = Qcre + Qcim**2 / Qcre; Qi = 1 / (1/Qr - 1/Qc).
    # Gradients are ordered (Qr, Qcre, Qcim), matching the covariance slice.
    qc_gradient = np.array([0.0, 1 - (Qcim / Qcre)**2, 2 * Qcim / Qcre])
    q_covariance = covariance[1:4, 1:4]
    errors["Qc"] = float(np.sqrt(qc_gradient @ q_covariance @ qc_gradient))
    if np.isinf(Qi):
        errors["Qi"] = float("inf")
    else:
        qi_gradient = -(Qi / Qc)**2 * qc_gradient
        qi_gradient[0] = (Qi / Qr)**2
        errors["Qi"] = float(np.sqrt(qi_gradient @ q_covariance @ qi_gradient))
    return params, errors


# ─── The nonlinear resonator model (adapted from citkid) ──────────────────────


def _resolve_sweep_direction(frequencies, sweep_direction: str | None) -> str:
    if sweep_direction is None:
        f = np.asarray(frequencies).reshape(-1)
        sweep_direction = "downward" if len(f) > 1 and f[-1] < f[0] else "upward"
    if sweep_direction not in ("upward", "downward"):
        raise ValueError("sweep_direction must be upward or downward")
    return sweep_direction


def nonlinear_iq(f, fr, Qr, amp, phi, a, i0, q0, *,
                 sweep_direction: str | None = None):
    """Evaluate the complex transmission through a nonlinear resonator::

        S21 = (i0 + 1j*q0) * (1 - amp*exp(1j*phi) / (cos(phi)*(1 + 2j*y)))

    The detuning from the power-shifted resonance, ``y``, is related to the
    generator detuning from the low-power resonance, ``yg``, by
    Swenson et al. 2013 (J. Appl. Phys. 113, 104501), eq. 13::

        y = yg + a / (1 + 4 y^2)      where yg = Qr * (f - fr) / fr

    With increasing stored energy, the resonance shifts to lower frequencies.
    Above :data:`BIFURCATION_A`, multiple solutions are possible. The stable
    solution is selected by :func:`get_y_nonlinear` using the sweep direction.
    The transmission is discontinuous at the end of the selected stable
    branch. Cable delay is not included in this model.

    Args:
        f (np.ndarray): Frequencies (Hz).
        fr (float): Low-power resonance frequency (Hz).
        Qr (float): Loaded quality factor.
        amp (float): ``Qr / Qc``; the physical range is ``0 < amp < 1``.
        phi (float): Rotation due to impedance mismatch between the resonator
            and readout (radians).
        a (float): Nonlinearity parameter. Bifurcation occurs at
            ``4*sqrt(3)/9 ≈ 0.7698``. If zero, the resonator is linear.
        i0 (float): Real part of the complex transmission scale.
        q0 (float): Imaginary part of the complex transmission scale.
        sweep_direction: "upward" or "downward". If None, the direction is
            inferred from the frequency order. The sweep is assumed to start
            outside the bistable interval; an initial state inside that
            interval cannot be specified by direction alone.

    Returns:
        np.ndarray: Complex S21 at each frequency.
    """
    yg = Qr * (f - fr) / fr
    y = get_y_nonlinear(
        yg, a, sweep_direction=_resolve_sweep_direction(f, sweep_direction))
    resonator = 1.0 - (amp / np.cos(phi)) * np.exp(1.0j * phi) / (1.0 + 2.0j * y)
    return (i0 + 1.0j * q0) * resonator


def get_y_nonlinear(yg, a, *, sweep_direction: str = "upward"):
    """Solve for detuning in Swenson et al. 2013, eq. 13::

        y = yg + a / (1 + 4 y^2)

    For positive ``a``, the solution is in ``[yg, yg + a]``. Below bifurcation
    (``a < 4*sqrt(3)/9``), the solution is unique. Above bifurcation, the
    smallest root is selected for upward sweeps and the largest for downward
    sweeps. These are the stable solutions reached by sweeping from outside
    the bistable interval.

    The solution interval is narrowed by 12 bisection steps, followed by four
    Newton steps restricted to that interval. If ``a`` is zero, ``yg`` is
    returned unchanged. The derivative is undefined at a branch jump.

    Args:
        yg (float | np.ndarray): Generator detuning from the low-power
            resonance, ``Qr * (f - fr) / fr``.
        a (float): Nonlinearity parameter.
        sweep_direction: "upward" or "downward".

    Returns:
        float | np.ndarray: Detuning from the power-shifted resonance, in
        units of ``fr / Qr``, with the same shape as ``yg``.
    """
    sweep_direction = _resolve_sweep_direction(yg, sweep_direction)
    if a == 0:
        return yg
    scalar = np.isscalar(yg)
    yg = np.atleast_1d(np.asarray(yg, dtype=np.float64))
    lo = yg.copy()
    hi = yg + a
    if a > BIFURCATION_A:
        # P(y) = (y - yg)(1 + 4y²) - a. Its stationary points
        # bracket the middle root; restrict bisection to the selected outer
        # root wherever three roots exist.
        discriminant = yg * yg - 0.75
        delta = np.sqrt(np.maximum(discriminant, 0))
        left, right = (yg - delta) / 3, (yg + delta) / 3
        if sweep_direction == "upward":
            valid = ((discriminant > 0) & (left > lo) & (left < hi)
                     & ((left - yg) * (1 + 4 * left * left) >= a))
            hi = np.where(valid, left, hi)
        else:
            valid = ((discriminant > 0) & (right > lo) & (right < hi)
                     & ((right - yg) * (1 + 4 * right * right) <= a))
            lo = np.where(valid, right, lo)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        above = mid - a / (1 + 4 * mid * mid) > yg
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    y = 0.5 * (lo + hi)
    for _ in range(4):
        denominator = 1 + 4 * y * y
        residual = y - a / denominator - yg
        slope = 1 + 8 * a * y / (denominator * denominator)
        step = residual / np.where(np.abs(slope) > 1e-12, slope, 1e-12)
        y = np.clip(y - step, lo, hi)
    return float(y[0]) if scalar else y


def remove_gain(frequencies, iq, *, n_extrema_points: int = 5):
    """Estimate and remove readout gain from a sweep section's IQ data.

    The complex gain is estimated by averaging samples from both ends of
    the IQ array. Both ends are assumed to be off resonance.

    Args:
        frequencies (np.ndarray): Frequencies (Hz). Only the array length is used.
        iq (np.ndarray): Complex IQ data.
        n_extrema_points (int): Number of samples to average at each end.
            The number used is
            ``max(1, min(n_extrema_points, len(frequencies) // 4))``.

    Returns:
        tuple[np.ndarray, complex]: ``(corrected_iq, gain)``, where
        ``corrected_iq = iq / gain``.

    Raises:
        FitFailed: The estimated gain magnitude is at most ``1e-10``.
    """
    n_average = max(1, min(n_extrema_points, len(frequencies) // 4))
    gain = complex(
        (np.mean(iq[:n_average]) + np.mean(iq[-n_average:])) / 2.0
    )

    if abs(gain) <= 1e-10:
        raise FitFailed(
            "the estimated endpoint gain is too small to divide out"
        )
    return iq / gain, gain


def guess_p0_nonlinear(f, z) -> list[float]:
    """Estimate initial nonlinear model parameters from gain-corrected IQ data.

    The initial ``Qr`` is estimated from the nearest samples on either side
    of the minimum that are more than 3 dB above it. If either sample is
    missing or their frequencies are equal, ``1e4`` is used. The estimate is
    restricted to ``[1e3, 1e7]`` and is not a measured linewidth.

    Args:
        f (np.ndarray): Frequencies (Hz).
        z (np.ndarray): Gain-corrected complex IQ data.

    Returns:
        list[float]: Initial values of ``[fr, Qr, amp, phi, a, i0, q0]``.
    """
    magnitude = np.abs(z)
    deepest = np.argmin(magnitude)
    fr_guess = f[deepest]

    magnitude_db = 20 * np.log10(magnitude)
    above_3db = magnitude_db > magnitude_db[deepest] + 3
    Qr_guess = 1e4
    left = np.flatnonzero(above_3db[:deepest])
    right = np.flatnonzero(above_3db[deepest + 1:]) + deepest + 1
    if left.size and right.size:
        width_hz = abs(f[right[0]] - f[left[-1]])
        if width_hz > 0:
            Qr_guess = fr_guess / width_hz
    Qr_guess = np.clip(Qr_guess, 1e3, 1e7)

    # amp = Qr/Qc, which is how deep the dip goes.
    off_resonance = np.mean([magnitude[0], magnitude[-1]])
    amp_guess = 0.5
    if off_resonance > 0:
        amp_guess = np.clip(1 - magnitude[deepest] / off_resonance, 0.1, 0.99)

    phase = np.unwrap(np.angle(z))
    phi_guess = np.clip((phase[-1] - phase[0]) / 2, -np.pi / 2, np.pi / 2)

    return [
        fr_guess,
        Qr_guess,
        amp_guess,
        phi_guess,
        0.01,  # Start near the linear regime.
        float(np.real(np.mean(z[[0, -1]]))),
        float(np.imag(np.mean(z[[0, -1]]))),
    ]


def fit_nonlinear_iq(
    frequencies,
    z,
    *,
    fit_nonlinearity: bool = True,
    bounds=None,
    p0=None,
    max_iterations: int = 3,
    sweep_direction: str | None = None,
) -> tuple[dict, dict, float]:
    """Fit the nonlinear resonator model to gain-corrected complex IQ data.

    The real and imaginary parts are fitted together. During optimization,
    ``fr`` is scaled by ``1e-6`` and ``Qr`` by ``1e-4``. Input bounds, initial
    values, and returned parameters are in the original units.

    Args:
        frequencies (np.ndarray): Frequencies (Hz).
        z (np.ndarray): Complex IQ data with readout gain removed: the first
            value returned by :func:`remove_gain`.
        fit_nonlinearity (bool): If False, the nonlinearity parameter ``a`` is
            constrained to ``[-1e-10, 1e-10]`` to approximate a linear
            resonator.
        bounds (tuple[list, list] | None): Lower and upper bounds for
            ``[fr, Qr, amp, phi, a, i0, q0]``. If None, ``fr`` is restricted
            to the measured frequency range. The other default bounds are
            ``Qr: [1e3, 1e7]``, ``amp: [0.01, 0.99]``, ``phi: [-pi/2, pi/2]``,
            ``a: [0, 0.9]``, and ``i0, q0: [-100, 100]``. The bounds on ``a``
            are overridden if ``fit_nonlinearity`` is False.
        p0 (list | None): Initial parameter values in the same order as
            ``bounds``. If None, they are estimated by
            :func:`guess_p0_nonlinear`.
        max_iterations (int): Maximum number of optimization attempts. If the
            residual is below 0.1, the fitted parameters are used as the next
            initial values. Otherwise, the amplitude estimate is reduced.
            Fitting stops if the residual is below ``1e-3`` or an optimizer
            exception is raised.
        sweep_direction: "upward" or "downward". If None, the direction is
            inferred before the frequencies are sorted. The sweep is assumed
            to start outside the bistable interval.

    Returns:
        tuple[dict, dict, float]: ``(params, errors, residual)`` for the attempt
        with the lowest residual. The parameter dictionary contains the seven
        fitted values, plus ``Qc`` and ``Qi`` derived from ``Qr`` and ``amp``
        when ``amp < 1``. The error dictionary contains one-sigma uncertainties
        for the seven fitted parameters. The residual is the complex RMS error
        divided by the mean magnitude of ``z``; see :func:`calculate_residuals`.
        It is compared with ``max_residual`` in :func:`fit_sweeps`.

    Raises:
        FitFailed: No attempt produced a finite residual.
        ValueError: The frequency and IQ arrays have different shapes, or
            the sweep direction is invalid.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    z = np.asarray(z)
    if frequencies.shape != z.shape:
        raise ValueError(
            f"frequencies has {frequencies.shape} points and z has {z.shape}: "
            f"these are not the same trace."
        )

    sweep_direction = _resolve_sweep_direction(frequencies, sweep_direction)
    order = np.argsort(frequencies)
    frequencies = frequencies[order]
    z = z[order]

    p0 = list(guess_p0_nonlinear(frequencies, z) if p0 is None else p0)
    if bounds is None:
        bounds = (
            #  fr,               Qr,  amp,      phi,    a,    i0,    q0
            [frequencies.min(), 1e3, 0.01, -np.pi / 2, 0.0, -1e2, -1e2],
            [frequencies.max(), 1e7, 0.99, np.pi / 2, 0.9, 1e2, 1e2],
        )
    bounds = ([float(b) for b in bounds[0]], [float(b) for b in bounds[1]])

    if not fit_nonlinearity:
        # curve_fit needs a non-degenerate interval, so pin a to a sliver.
        p0[4] = 0.0
        bounds[0][4], bounds[1][4] = -1e-10, 1e-10

    # Scale fr to MHz and Qr to units of 1e4.
    scale = [1e-6, 1e-4, 1, 1, 1, 1, 1]

    def model(f, fr_scaled, Qr_scaled, amp, phi, a, i0, q0):
        modelled = nonlinear_iq(
            f, fr_scaled / scale[0], Qr_scaled / scale[1], amp, phi, a, i0, q0,
            sweep_direction=sweep_direction
        )
        return np.hstack((np.real(modelled), np.imag(modelled)))

    stacked = np.hstack((np.real(z), np.imag(z)))
    current_p0 = [p * s for p, s in zip(p0, scale)]
    scaled_bounds = (
        [b * s for b, s in zip(bounds[0], scale)],
        [b * s for b, s in zip(bounds[1], scale)],
    )

    best, best_errors, best_residual = None, None, np.inf
    failure_reason = "the optimizer did not converge"

    for _ in range(max_iterations):
        try:
            fitted_scaled, covariance = curve_fit(
                model,
                frequencies,
                stacked,
                p0=current_p0,
                bounds=scaled_bounds,
                maxfev=5000,
            )
        except Exception as exc:
            failure_reason = str(exc)
            break

        fitted = [p / s for p, s in zip(fitted_scaled, scale)]
        errors = [e / s for e, s in zip(np.sqrt(np.diag(covariance)), scale)]
        residual = calculate_residuals(z, nonlinear_iq(
            frequencies, *fitted, sweep_direction=sweep_direction))

        if residual < best_residual:
            best, best_errors, best_residual = fitted, errors, residual

        if residual < 1e-3:
            break
        if residual < 0.1:
            current_p0 = list(fitted_scaled)  # good; refine from here
        else:
            # Poor fit: the depth guess is the usual culprit, so shrink it.
            current_p0[2] = max(current_p0[2] * 0.7, scaled_bounds[0][2])

    if best is None:
        raise FitFailed(failure_reason)

    params = {name: float(v) for name, v in zip(NONLINEAR_PARAMS, best)}
    errors = {name: float(e) for name, e in zip(NONLINEAR_PARAMS, best_errors)}

    # Custom bounds may permit amp >= 1; omit derived Qs in that case.
    if params["amp"] < 1:
        Qc = params["Qr"] / params["amp"]
        params["Qc"] = Qc
        params["Qi"] = 1.0 / (1.0 / params["Qr"] - 1.0 / Qc)

    return params, errors, float(best_residual)


def calculate_residuals(measured: np.ndarray, modelled: np.ndarray) -> float:
    """Return the complex RMS error divided by the mean measured magnitude.

    If the mean measured magnitude is zero, the RMS error is returned
    without normalization.
    """
    rms = np.sqrt(np.mean(np.abs(measured - modelled) ** 2))
    mean_magnitude = np.mean(np.abs(measured))
    return float(rms / mean_magnitude if mean_magnitude > 0 else rms)


# ─── The IQ circle ────────────────────────────────────────────────────────────


def circle_fit_pratt(x, y):
    """Fit a circle to IQ data using centred moments and a pseudoinverse.

    An algebraic residual is minimized, rather than the geometric distance
    to the circle. Degenerate point sets are not explicitly rejected.

    Args:
        x (np.ndarray): Real components (I).
        y (np.ndarray): Imaginary components (Q).

    Returns:
        tuple: ``(xc, yc, radius)``. If there are fewer than three points,
        the solve fails, or the result is invalid, ``(None, None, None)``
        is returned.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    if n < 3:
        return None, None, None

    x_mean = np.mean(x)
    y_mean = np.mean(y)
    u = x - x_mean
    v = y - y_mean

    Suu = np.sum(u**2)
    Svv = np.sum(v**2)
    Suv = np.sum(u * v)

    # Solve B @ [xc, yc] = C for the centre relative to the centroid.
    B = np.array([[Suu, Suv], [Suv, Svv]])
    C = np.array(
        [
            0.5 * (np.sum(u**3) + np.sum(u * v**2)),
            0.5 * (np.sum(v**3) + np.sum(u**2 * v)),
        ]
    )
    try:
        # Pseudo-inverse: a sweep that barely curves gives a near-singular B.
        xc_relative, yc_relative = np.linalg.pinv(B) @ C
    except np.linalg.LinAlgError:
        return None, None, None

    radius_squared = xc_relative**2 + yc_relative**2 + (Suu + Svv) / n
    if radius_squared < 0:
        return None, None, None

    xc = xc_relative + x_mean
    yc = yc_relative + y_mean
    radius = np.sqrt(radius_squared)
    if not (np.isfinite(xc) and np.isfinite(yc) and np.isfinite(radius)):
        return None, None, None

    return float(xc), float(yc), float(radius)


def center_resonance_iq_circle(iq):
    """Return IQ data with the fitted circle centre subtracted.

    If the circle fit fails, the original input is returned.
    """
    xc, yc, _ = circle_fit_pratt(np.asarray(iq).real, np.asarray(iq).imag)
    if xc is None:
        return iq
    return iq - complex(xc, yc)
