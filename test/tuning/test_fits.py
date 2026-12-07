"""Test fit storage, selection, failure reporting, and parameter recovery."""

import numpy as np
import pytest

from rfmux.core.resonators import BiasPoint, Resonator, ResonatorCatalog
from rfmux.tuning.fits import (
    FIT_PARAMS,
    MODELS,
    FitFailed,
    centered_iq,
    collect_fit_params,
    fit_nonlinear_iq,
    fit_section,
    fit_skewed,
    fit_sweeps,
    select_sweeps_at_amplitude,
    gain_corrected_iq,
    guess_p0_nonlinear,
    nonlinear_iq,
    nonlinear_model_iq,
    remove_gain,
    skewed_model_magnitude,
)
from rfmux.tuning.multisweep_amplitudes import AmplitudeSchedule
from rfmux.tuning.sweep_results import pack_multisweep

pytestmark = pytest.mark.portable

FR = 1.0e9
QR = 1e4

# The fitters take one module's output, so a schedule built here is indexed out
# of the container the packer returns.
MODULE_ID = "crs0030_rmod2"


def a_resonator(fr=FR, Qr=QR, amp=0.5, a=0.0, npoints=201, noise=0.0, seed=0):
    """A synthetic sweep across one resonator: frequencies and complex IQ.

    Generated from the nonlinear model itself, with ``a=0`` giving the linear
    resonator the skewed Lorentzian is a model of. Gain is a plausible readout
    scale so the traces are in something like counts.
    """
    span = 6 * fr / Qr  # the span this fit likes, per fit_nonlinear_iq
    frequencies = np.linspace(fr - span / 2, fr + span / 2, npoints)
    iq = nonlinear_iq(frequencies, fr, Qr, amp, 0.1, a, 1.2e5, 0.4e5)
    if noise:
        rng = np.random.default_rng(seed)
        iq = iq + (rng.normal(0, noise, npoints) + 1j * rng.normal(0, noise, npoints))
    return frequencies, iq


def a_sweep(amplitude=1e-3, **kwargs):
    """One sweep entry, shaped the way multisweep returns them."""
    frequencies, iq = a_resonator(**kwargs)
    return {
        "channel": 1,
        "frequencies": frequencies,
        "iq_counts": iq,
        "iq_volts": iq * 1e-6,
        "original_center_frequency": kwargs.get("fr", FR),
        "sweep_direction": "upward",
        "sweep_amplitude": amplitude,
    }


def a_catalog():
    """Two resonators a megahertz apart, at different bias amplitudes."""
    return ResonatorCatalog(
        [
            Resonator(name="R0001", channel=1,
                      bias=BiasPoint(frequency_hz=FR, amplitude=2e-3)),
            Resonator(name="R0002", channel=2,
                      bias=BiasPoint(frequency_hz=FR + 1e6, amplitude=4e-3)),
        ],
        module=2,
    )


def a_multisweep(sections=None, direction="upward"):
    """One module's worth of a single multisweep return.

    Through the real packer, so these tests cannot drift from the shape a macro
    actually produces.
    """
    if sections is None:
        sections = {"R0001": a_sweep()}
    return pack_multisweep(
        {0: {direction: sections}},
        module_id=MODULE_ID,
        module=2,
        amp_schedule=AmplitudeSchedule(),
        directions=(direction,),
        span_hz=600e3,
        npoints_per_sweep=201,
        nsamps=10,
        catalog=a_catalog(),
    )[MODULE_ID]


def a_schedule(directions=("upward", "downward")):
    """A packed multisweep result over three amplitude steps."""
    catalog = a_catalog()
    schedule = AmplitudeSchedule.ramp(1e-3, 4e-3, 3)
    steps = schedule.resolve_steps(catalog)
    sweeps = {
        step.step: {
            direction: {
                name: a_sweep(
                    fr=FR if name == "R0001" else FR + 1e6,
                    amplitude=step.amplitudes[name],
                )
                for name in ("R0001", "R0002")
            }
            for direction in directions
        }
        for step in steps
    }
    return pack_multisweep(
        sweeps,
        module_id=MODULE_ID,
        module=2,
        amp_schedule=schedule,
        directions=directions,
        span_hz=600e3,
        npoints_per_sweep=201,
        nsamps=10,
        catalog=catalog,
    )[MODULE_ID]


# ─── the fits go beside the sweep they describe ───────────────────────────────


def test_a_fit_lands_under_the_entrys_fits_subdict_keyed_by_model():
    entry = a_sweep()
    fit_section(entry)

    assert set(entry["fits"]) == set(MODELS)
    assert entry["fits"]["skewed"]["failed_because"] is None


def test_the_entry_is_written_in_place_and_keeps_what_it_measured():
    entry = a_sweep()
    before = dict(entry)

    returned = fit_section(entry)

    assert returned is entry["fits"]
    for key in ("channel", "frequencies", "iq_counts", "sweep_amplitude"):
        assert entry[key] is before[key]


def test_fitting_one_model_leaves_another_models_results_alone():
    entry = a_sweep()
    fit_section(entry, models=("skewed",))
    skewed = entry["fits"]["skewed"]

    fit_section(entry, models=("nonlinear",))

    assert entry["fits"]["skewed"] is skewed
    assert set(entry["fits"]) == {"skewed", "nonlinear"}


def test_nothing_derivable_from_the_stored_numbers_is_stored():
    """The model curves, the gain-corrected trace and the centred loop are all
    functions of what is stored plus arrays the entry already has. Storing them
    is how a file comes to disagree with itself."""
    entry = a_sweep()
    fit_section(entry)

    assert set(entry["fits"]["skewed"]) == {"params", "errors", "failed_because", "normalized"}
    assert set(entry["fits"]["nonlinear"]) == {
        "params", "errors", "residual", "gain", "failed_because"
    }
    assert set(entry["fits"]["circle"]) == {"center", "radius", "failed_because"}


def test_batch_fitting_returns_none_and_stores_normalization():
    sweeps = a_multisweep()
    assert fit_sweeps(sweeps, models=("skewed",), normalize=False) is None
    fit = sweeps["results"][0]["upward"]["R0001"]["fits"]["skewed"]
    assert fit["normalized"] is False
    assert "settings" not in fit


# ─── the fitters find what was planted ────────────────────────────────────────


def test_the_skewed_fit_recovers_a_planted_resonator():
    frequencies, iq = a_resonator(noise=1e-3)

    params, errors = fit_skewed(frequencies, iq)

    assert params["fr"] == pytest.approx(FR, rel=1e-6)
    assert params["Qr"] == pytest.approx(QR, rel=0.05)
    assert params["Qc"] >= params["Qr"]  # or the resonator would be unphysical
    assert set(errors) == set(params)
    assert all(np.isfinite(error) and error > 0 for error in errors.values())


@pytest.mark.parametrize("qcim", [0.0, 5000.0, -5000.0])
def test_skewed_derived_errors_include_parameter_correlations(monkeypatch, qcim):
    fitted = np.array([FR, QR, 20000.0, qcim, 1.0])
    factor = np.array([[20., 0., 0.], [10., 30., 0.], [-5., 8., 15.]])
    covariance = np.eye(5)
    covariance[1:4, 1:4] = factor @ factor.T
    monkeypatch.setattr(
        "rfmux.tuning.fits.curve_fit", lambda *a, **kw: (fitted, covariance)
    )
    frequencies, iq = a_resonator()
    params, errors = fit_skewed(frequencies, iq)

    def derived(qs):
        qr, real, imag = qs
        qc = (real**2 + imag**2) / real
        return np.array([qc, 1 / (1 / qr - 1 / qc)])

    qs = fitted[1:4]
    jacobian = np.column_stack([
        (derived(qs + delta) - derived(qs - delta)) / 0.02
        for delta in np.eye(3) * 0.01
    ])
    expected = np.sqrt(np.diag(jacobian @ covariance[1:4, 1:4] @ jacobian.T))
    assert [params["Qc"], params["Qi"]] == pytest.approx(derived(qs))
    assert [errors["Qc"], errors["Qi"]] == pytest.approx(expected)


def test_skewed_lossless_qi_has_infinite_uncertainty(monkeypatch):
    monkeypatch.setattr(
        "rfmux.tuning.fits.curve_fit",
        lambda *a, **kw: (np.array([FR, QR, QR, 0., 1.]), np.eye(5)),
    )
    params, errors = fit_skewed(*a_resonator())

    assert params["Qi"] == np.inf
    assert errors["Qi"] == np.inf
    assert errors["Qc"] == pytest.approx(1.0)


def test_the_nonlinear_fit_recovers_a_planted_resonator_and_its_nonlinearity():
    frequencies, iq = a_resonator(a=0.3, noise=1e-3)
    corrected, _ = remove_gain(frequencies, iq)

    params, _, residual = fit_nonlinear_iq(frequencies, corrected)

    assert params["fr"] == pytest.approx(FR, rel=1e-6)
    assert params["Qr"] == pytest.approx(QR, rel=0.05)
    assert params["a"] == pytest.approx(0.3, abs=0.05)
    assert residual < 0.1


def test_pinning_the_nonlinearity_fits_a_linear_resonator():
    frequencies, iq = a_resonator(a=0.3)
    corrected, _ = remove_gain(frequencies, iq)

    params, _, _ = fit_nonlinear_iq(frequencies, corrected, fit_nonlinearity=False)

    assert params["a"] == pytest.approx(0.0, abs=1e-9)


def test_the_circle_fit_finds_the_loop_centre():
    entry = a_sweep()
    fit_section(entry, models=("circle",))

    circle = entry["fits"]["circle"]
    distances = np.abs(np.asarray(entry["iq_counts"]) - circle["center"])
    assert distances.max() == pytest.approx(circle["radius"], rel=0.05)


def test_the_gain_the_nonlinear_fit_removed_is_the_off_resonance_level():
    entry = a_sweep()
    fit_section(entry, models=("nonlinear",))

    gain = entry["fits"]["nonlinear"]["gain"]
    off_resonance = np.mean(np.abs(entry["iq_counts"][[0, -1]]))
    assert abs(gain) == pytest.approx(off_resonance, rel=0.05)


# ─── a fit that fails says why ────────────────────────────────────────────────


def test_too_few_points_to_fit_is_a_reason_not_a_traceback():
    entry = {
        "frequencies": np.linspace(FR, FR + 1e3, 3),
        "iq_counts": np.ones(3, dtype=complex),
    }
    fits = fit_section(entry, models=("skewed",))

    assert fits["skewed"]["params"] is None
    assert "too few" in fits["skewed"]["failed_because"]


def test_the_single_trace_fitters_raise_rather_than_returning_a_sentinel():
    with pytest.raises(FitFailed, match="too few"):
        fit_skewed(np.linspace(FR, FR + 1e3, 3), np.ones(3, dtype=complex))


def test_a_dead_channel_has_no_gain_to_divide_out():
    frequencies = np.linspace(FR, FR + 1e3, 101)
    with pytest.raises(FitFailed, match="endpoint gain is too small"):
        remove_gain(frequencies, np.zeros(101, dtype=complex))


def test_a_converged_fit_above_max_residual_keeps_its_parameters_and_says_so():
    entry = a_sweep()
    fits = fit_section(entry, models=("nonlinear",), max_residual=1e-12)

    assert fits["nonlinear"]["params"] is not None  # it converged
    assert "max_residual" in fits["nonlinear"]["failed_because"]


def test_one_malformed_entry_does_not_throw_away_the_rest_of_the_batch():
    sweeps = a_multisweep(
        {"good": a_sweep(), "bad": {"frequencies": None, "iq_counts": None}}
    )
    fit_sweeps(sweeps, models=("circle",))
    entries = sweeps["results"][0]["upward"]
    assert entries["good"]["fits"]["circle"]["failed_because"] is None
    assert "nothing to fit" in entries["bad"]["fits"]["circle"]["failed_because"]


def test_mismatched_arrays_are_the_callers_mistake_and_raise():
    with pytest.raises(ValueError, match="not the same trace"):
        fit_skewed(np.linspace(FR, FR + 1e3, 10), np.ones(9, dtype=complex))


# ─── reading the fits back ────────────────────────────────────────────────────


def test_the_skewed_model_tracks_the_normalized_measurement():
    entry = a_sweep(noise=1e-3)
    fit_section(entry, models=("skewed",))

    model = skewed_model_magnitude(entry)
    measured = np.abs(entry["iq_counts"] / entry["iq_counts"][-1])

    assert model.shape == measured.shape
    assert np.allclose(model, measured, atol=0.02)


def test_the_nonlinear_model_is_returned_in_counts_beside_the_measurement():
    entry = a_sweep(noise=1e-3)
    fit_section(entry, models=("nonlinear",))

    model = nonlinear_model_iq(entry)

    assert np.allclose(model, entry["iq_counts"], rtol=0, atol=0.02 * np.abs(entry["iq_counts"]).mean())


def test_the_gain_corrected_trace_is_rebuilt_from_the_stored_gain():
    entry = a_sweep()
    fit_section(entry, models=("nonlinear",))

    assert np.allclose(
        gain_corrected_iq(entry),
        entry["iq_counts"] / entry["fits"]["nonlinear"]["gain"],
    )


def test_the_centred_loop_is_rebuilt_from_the_stored_circle_centre():
    entry = a_sweep()
    fit_section(entry, models=("circle",))

    assert np.allclose(
        centered_iq(entry),
        entry["iq_counts"] - entry["fits"]["circle"]["center"],
    )


def test_reading_a_model_that_was_never_run_says_how_to_run_it():
    entry = a_sweep()
    fit_section(entry, models=("circle",))

    with pytest.raises(ValueError, match="no skewed fit"):
        skewed_model_magnitude(entry)


def test_reading_a_model_that_did_not_converge_gives_the_reason():
    entry = {
        "frequencies": np.linspace(FR, FR + 1e3, 3),
        "iq_counts": np.ones(3, dtype=complex),
    }
    fit_section(entry, models=("skewed",))

    with pytest.raises(ValueError, match="did not converge.*too few"):
        skewed_model_magnitude(entry)


# ─── the fits of a whole array ────────────────────────────────────────────────


def test_every_fitted_sweep_is_one_row_with_where_and_what_it_was_driven_at():
    sweeps = a_schedule()
    fit_sweeps(sweeps, models=("skewed",))

    rows = collect_fit_params(sweeps, "skewed")

    assert len(rows) == 12  # 3 steps x 2 directions x 2 resonators
    assert {(r["name"], r["iteration"], r["direction"]) for r in rows} == {
        (name, step, direction)
        for name in ("R0001", "R0002")
        for step in (0, 1, 2)
        for direction in ("upward", "downward")
    }
    row = rows[0]
    assert row["amplitude"] == sweeps["results"][row["iteration"]][row["direction"]][row["name"]]["sweep_amplitude"]
    assert set(FIT_PARAMS["skewed"]) <= set(row["params"])
    assert set(row["errors"]) == set(row["params"])
    assert all(np.isfinite(row["errors"][q]) for q in ("Qc", "Qi"))


def test_a_sweep_with_no_fit_for_that_model_is_not_a_row():
    sweeps = a_schedule()
    fit_sweeps(sweeps, models=("skewed",), iterations=0)

    rows = collect_fit_params(sweeps, "skewed")

    assert {r["iteration"] for r in rows} == {0}


def test_the_selection_arguments_narrow_the_rows():
    sweeps = a_schedule()
    fit_sweeps(sweeps, models=("nonlinear",))

    rows = collect_fit_params(sweeps, "nonlinear",
                              names="R0002", iterations=1, directions="upward")

    assert len(rows) == 1
    assert (rows[0]["name"], rows[0]["iteration"], rows[0]["direction"]) == \
        ("R0002", 1, "upward")


def test_a_fit_that_converged_but_was_rejected_is_a_row_carrying_the_reason():
    sweeps = a_multisweep()
    fit_sweeps(sweeps, models=("nonlinear",), max_residual=0.0)

    rows = collect_fit_params(sweeps, "nonlinear")

    assert len(rows) == 1
    assert "max_residual" in rows[0]["failed_because"]
    assert rows[0]["params"]["fr"] == pytest.approx(FR, rel=1e-3)


def test_a_fit_that_did_not_converge_is_not_a_row():
    sweeps = a_multisweep(sections={"R0001": {
        "frequencies": np.linspace(FR, FR + 1e3, 3),
        "iq_counts": np.ones(3, dtype=complex),
        "sweep_amplitude": 1e-3,
    }})
    fit_sweeps(sweeps, models=("skewed",))

    assert collect_fit_params(sweeps, "skewed") == []


def test_asking_for_the_circle_fits_parameters_says_it_has_none():
    sweeps = a_multisweep()
    fit_sweeps(sweeps, models=("circle",))

    with pytest.raises(ValueError, match="centre and a radius"):
        collect_fit_params(sweeps, "circle")


# ─── what gets fitted ─────────────────────────────────────────────────────────


def fitted_coordinates(sweeps):
    return {
        (step, direction, name, model)
        for step, directions in sweeps["results"].items()
        for direction, entries in directions.items()
        for name, entry in entries.items()
        for model in entry.get("fits", {})
    }


def test_a_single_multisweep_is_fitted_as_one_iteration():
    sweeps = a_multisweep({"R0001": a_sweep(), "R0002": a_sweep()}, direction="downward")
    fit_sweeps(sweeps, models=("circle",))
    assert fitted_coordinates(sweeps) == {(0, "downward", name, "circle") for name in ("R0001", "R0002")}


def test_a_packed_schedule_is_fitted_across_every_iteration_and_direction():
    sweeps = a_schedule()
    fit_sweeps(sweeps, models=("circle",))
    assert fitted_coordinates(sweeps) == {
        (step, direction, name, "circle")
        for step in range(3) for direction in ("upward", "downward")
        for name in ("R0001", "R0002")
    }


def test_the_selection_arguments_narrow_what_is_fitted():
    sweeps = a_schedule()
    fit_sweeps(sweeps, models=("circle",), names="R0001", iterations=1, directions="upward")
    assert fitted_coordinates(sweeps) == {(1, "upward", "R0001", "circle")}


def test_a_single_name_is_one_name_and_not_a_sequence_of_characters():
    sweeps = a_schedule(directions=("upward",))
    fit_sweeps(sweeps, models=("circle",), names="R0001")
    assert fitted_coordinates(sweeps) == {(i, "upward", "R0001", "circle") for i in range(3)}


def test_a_name_that_was_not_swept_says_which_ones_were():
    with pytest.raises(ValueError, match=r"R9999.*R0001"):
        fit_sweeps(a_schedule(), names="R9999")


def test_a_filter_that_selects_nothing_says_what_there_was():
    with pytest.raises(ValueError, match=r"iterations=99.*\[0, 1, 2\]"):
        fit_sweeps(a_schedule(), iterations=99)


def test_iteration_zero_selects_the_one_sweep_a_multisweep_has():
    sweeps = a_multisweep()
    fit_sweeps(sweeps, models=("circle",), iterations=0)
    assert fitted_coordinates(sweeps) == {(0, "upward", "R0001", "circle")}


def test_an_iteration_a_single_sweep_does_not_have_says_what_it_has():
    with pytest.raises(ValueError, match=r"iterations=99.*\[0\]"):
        fit_sweeps(a_multisweep(), models=("circle",), iterations=99)


def test_the_whole_container_is_refused_with_the_subscript_to_use():
    whole = pack_multisweep(
        {0: {"upward": {"R0001": a_sweep()}}},
        module_id=MODULE_ID,
        module=2,
        amp_schedule=AmplitudeSchedule(),
        directions=("upward",),
        span_hz=600e3,
        npoints_per_sweep=201,
        nsamps=10,
        catalog=a_catalog(),
    )

    with pytest.raises(TypeError, match="keyed by module"):
        fit_sweeps(whole)


def test_something_that_is_not_a_sweep_result_says_so():
    with pytest.raises(KeyError, match="results"):
        fit_sweeps({"R0001": a_sweep()})


def test_a_model_name_string_selects_one_model():
    entry = a_sweep()
    fit_sweeps(a_multisweep({"R0001": entry}), models="skewed", save=False)
    assert set(entry["fits"]) == {"skewed"}
    assert entry["fits"]["skewed"]["failed_because"] is None

    entry = a_sweep()
    fits = fit_section(entry, models="skewed")
    assert set(fits) == {"skewed"}
    assert fits["skewed"]["failed_because"] is None


def test_an_unknown_model_names_the_ones_that_exist():
    with pytest.raises(ValueError, match="Unknown model"):
        fit_sweeps(a_multisweep(), models=("lorentzian",))


# ─── fitting where each resonator is biased ───────────────────────────────────


def test_fitting_at_the_bias_amplitude_picks_one_iteration_per_resonator():
    sweeps = a_schedule(directions=("upward",))
    selected = select_sweeps_at_amplitude(sweeps)
    assert fit_sweeps(sweeps, sections=selected, models=("circle",)) is None
    assert fitted_coordinates(sweeps) == {
        (1, "upward", "R0001", "circle"), (2, "upward", "R0002", "circle")
    }


def test_at_bias_fits_each_resonators_matched_step_in_both_directions():
    sweeps = a_schedule()
    fit_sweeps(sweeps, at_bias=True, models=("circle",))
    assert fitted_coordinates(sweeps) == {
        (step, direction, name, "circle")
        for name, step in (("R0001", 1), ("R0002", 2))
        for direction in ("upward", "downward")
    }


def test_at_bias_respects_other_fit_filters():
    sweeps = a_schedule()
    fit_sweeps(sweeps, at_bias=True, models=("circle",),
               names="R0001", directions="downward")
    assert fitted_coordinates(sweeps) == {(1, "downward", "R0001", "circle")}


def test_an_explicit_amplitude_overrides_the_catalogs_bias_amplitudes():
    sweeps = a_schedule(directions=("upward",))
    selected = select_sweeps_at_amplitude(sweeps, amplitude=1e-3)
    fit_sweeps(sweeps, sections=selected, models=("circle",))
    assert fitted_coordinates(sweeps) == {(0, "upward", name, "circle") for name in ("R0001", "R0002")}


def test_a_single_multisweep_matches_the_one_iteration_it_has():
    sweeps = a_multisweep()
    selected = select_sweeps_at_amplitude(sweeps)
    fit_sweeps(sweeps, sections=selected, models=("circle",))
    assert fitted_coordinates(sweeps) == {(0, "upward", "R0001", "circle")}


# ─── stored results ───────────────────────────────────────────────────────────────


def test_each_selected_model_is_stored():
    sweeps = a_schedule(directions=("upward",))
    fit_sweeps(sweeps, models=("skewed", "circle"))
    assert fitted_coordinates(sweeps) == {
        (step, "upward", name, model) for step in range(3)
        for name in ("R0001", "R0002") for model in ("skewed", "circle")
    }


def test_malformed_section_records_failure_and_normalization():
    sweeps = a_multisweep({"R0001": {"frequencies": None, "iq_counts": None}})
    fit_sweeps(sweeps, models=("skewed",), normalize=False)
    fit = sweeps["results"][0]["upward"]["R0001"]["fits"]["skewed"]
    assert "nothing to fit" in fit["failed_because"]
    assert fit["normalized"] is False


def test_selection_fits_both_directions():
    sweeps = a_schedule()
    fit_sweeps(sweeps, models=("circle",), names="R0001", iterations=2)
    assert fitted_coordinates(sweeps) == {
        (2, direction, "R0001", "circle") for direction in ("upward", "downward")
    }


def test_progress_is_reported_per_sweep_and_not_per_fit():
    sweeps = a_schedule(directions=("upward",))
    ticks = []

    fit_sweeps(
        sweeps,
        models=("skewed", "circle"),
        progress_callback=lambda done, total: ticks.append((done, total)),
    )

    assert ticks == [(i, 6) for i in range(1, 7)]


# ─── Persistence ──────────────────────────────────────────────────────────────


def test_subset_fits_keep_their_own_normalization():
    sweeps = a_schedule(directions=("upward",))
    fit_sweeps(sweeps, models=("skewed",), iterations=0, normalize=False)
    fit_sweeps(sweeps, models=("skewed",), iterations=1, normalize=True)
    for name in ("R0001", "R0002"):
        assert sweeps["results"][0]["upward"][name]["fits"]["skewed"]["normalized"] is False
        assert sweeps["results"][1]["upward"][name]["fits"]["skewed"]["normalized"] is True
        assert "fits" not in sweeps["results"][2]["upward"][name]


def test_refitting_replaces_only_the_selected_models_metadata():
    entry = a_sweep()
    fit_section(entry, models=("skewed",), normalize=False)
    fit_section(entry, models=("circle",))
    assert entry["fits"]["skewed"]["normalized"] is False
    fit_section(entry, models=("skewed",), normalize=True)
    assert entry["fits"]["skewed"]["normalized"] is True
    assert "circle" in entry["fits"]


def test_collecting_an_empty_selection_returns_no_rows():
    sweeps = a_multisweep()
    for results in (sweeps["results"], {}):
        sweeps["results"] = results
        assert collect_fit_params(sweeps, "skewed", iterations=999) == []
        with pytest.raises(ValueError):
            fit_sweeps(sweeps, iterations=999, save=False)


def test_fitting_saves_the_sweeps_over_the_file_they_came_from(tmp_path):
    """The fits went into the entries, so the sweep is what changed on disk."""
    from rfmux.tuning import store

    store.set_output_directory(tmp_path)
    try:
        sweeps = a_multisweep()
        first = store.save(sweeps, "multisweep", label="cooldown3")

        selected = select_sweeps_at_amplitude(sweeps)
        fit_sweeps(sweeps, sections=selected, models=("circle", "skewed"),
                   normalize=False, save=True)

        assert list(first.parent.glob("*.pkl")) == [first]
        entry = store.load(first)["results"][0]["upward"]["R0001"]
        assert entry["fits"]["skewed"]["normalized"] is False
        assert "circle" in entry["fits"]
        errors = entry["fits"]["skewed"]["errors"]
        assert errors == sweeps["results"][0]["upward"]["R0001"]["fits"]["skewed"]["errors"]
        assert all(np.isfinite(errors[q]) for q in ("Qc", "Qi"))
    finally:
        store.set_output_directory(None)


@pytest.mark.parametrize("model", MODELS)
def test_malformed_refit_replaces_stored_success(model):
    entry = a_sweep()
    fit_section(entry, models=(model,))
    assert entry["fits"][model]["failed_because"] is None
    entry["frequencies"] = None

    fit_sweeps(a_multisweep({"R0001": entry}), models=(model,), save=False)

    stored = entry["fits"][model]
    assert stored["failed_because"] is not None
    assert stored["center" if model == "circle" else "params"] is None


def test_model_exception_preserves_other_model_outcomes(monkeypatch):
    from rfmux.tuning import fits

    def fail(*args, **kwargs):
        raise ValueError("invalid model input")

    entry = a_sweep()
    monkeypatch.setitem(fits._FITTERS, "nonlinear", fail)
    fit_sweeps(a_multisweep({"R0001": entry}), save=False)

    assert entry["fits"]["skewed"]["failed_because"] is None
    assert entry["fits"]["circle"]["failed_because"] is None
    assert entry["fits"]["nonlinear"]["params"] is None
    assert entry["fits"]["nonlinear"]["failed_because"] == "ValueError: invalid model input"


def test_nonlinear_q_guess_uses_crossings_adjacent_to_dip():
    frequencies = 1e9 + np.arange(-4, 5) * 1e4
    iq = np.array([1, 1, 1, .6, .5, .6, 1, 1, 1], dtype=complex)
    assert guess_p0_nonlinear(frequencies, iq)[1] == pytest.approx(25000)


def test_nonlinear_q_guess_defaults_when_one_crossing_is_missing():
    frequencies = 1e9 + np.arange(5) * 1e4
    iq = np.array([.5, .6, 1, 1, 1], dtype=complex)
    assert guess_p0_nonlinear(frequencies, iq)[1] == 1e4


def test_gain_cancellation_reports_small_estimate_not_zero_endpoints():
    with pytest.raises(FitFailed, match="endpoint gain is too small"):
        remove_gain(np.arange(4), np.array([1, 1, -1, -1], dtype=complex))


def test_amplitude_selection_returns_shared_unfitted_sections():
    sweeps = a_schedule()
    selected = select_sweeps_at_amplitude(
        sweeps, names="R0001", directions="downward")
    assert len(selected) == 1
    assert selected[0] is sweeps["results"][1]["downward"]["R0001"]
    assert fitted_coordinates(sweeps) == set()


def test_explicit_sections_accumulate_fits_and_deduplicate_progress():
    sweeps = a_schedule()
    first = sweeps["results"][0]["upward"]["R0001"]
    second = sweeps["results"][2]["downward"]["R0002"]
    ticks = []
    fit_sweeps(sweeps, sections=[second, first, second], models=("circle",),
               progress_callback=lambda done, total: ticks.append((done, total)))
    fit_sweeps(sweeps, sections=[first], models=("skewed",))
    assert fitted_coordinates(sweeps) == {
        (0, "upward", "R0001", "circle"),
        (0, "upward", "R0001", "skewed"),
        (2, "downward", "R0002", "circle"),
    }
    assert ticks == [(1, 2), (2, 2)]


def test_explicit_sections_intersect_with_other_filters():
    sweeps = a_schedule()
    selected = select_sweeps_at_amplitude(sweeps)
    fit_sweeps(sweeps, sections=selected, names="R0001", iterations=1,
               directions="upward", models=("circle",))
    assert fitted_coordinates(sweeps) == {(1, "upward", "R0001", "circle")}
    with pytest.raises(ValueError, match="Nothing to fit"):
        fit_sweeps(sweeps, sections=selected, iterations=0)


def test_empty_explicit_selection_does_not_fit_everything():
    sweeps = a_schedule()
    with pytest.raises(ValueError, match="sections is empty"):
        fit_sweeps(sweeps, sections=[])
    assert fitted_coordinates(sweeps) == set()


def test_foreign_sections_are_rejected_before_fitting():
    sweeps = a_multisweep()
    own = sweeps["results"][0]["upward"]["R0001"]
    with pytest.raises(ValueError, match="original sweep entries"):
        fit_sweeps(sweeps, sections=[own, dict(own)])
    assert fitted_coordinates(sweeps) == set()
