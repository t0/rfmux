"""Demo axes must state the units of the displayed measurement."""

import importlib.util
import inspect
from pathlib import Path
import re
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from rfmux.core.resonators import BiasPoint, Resonator, ResonatorCatalog
from rfmux.core.transferfunctions import VOLTS_PER_ROC, convert_dacunits_to_dbm, convert_roc_to_dbm
from rfmux.tuning import (
    BiasReport, bifurcated_by_derivative,
    normalized_arc_speed, hysteresis_separation,
)
from rfmux.tuning.bias import BiasFinding, BifurcationCheck

pytestmark = pytest.mark.portable
DEMOS = Path(__file__).parents[2] / "rfmux/reference-notebooks/Demos"


@pytest.fixture
def plotters(monkeypatch):
    monkeypatch.syspath_prepend(str(DEMOS))
    monkeypatch.setattr(plt, "show", lambda: None)
    modules = {}
    for name in ("multisweep", "bias", "fits", "netanal", "noise"):
        spec = importlib.util.spec_from_file_location(
            name, DEMOS / f"example_plotting_{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    yield SimpleNamespace(**modules)
    plt.close("all")


def test_multisweep_plotters_name_the_module_output_consistently(plotters):
    functions = (
        plotters.multisweep.section_names,
        plotters.multisweep.plot_magnitude_panels,
        plotters.multisweep.plot_iq_panels,
        plotters.bias.plot_bias_points,
        plotters.bias.plot_bifurcation_checks,
        plotters.bias.plot_hysteresis_checks,
        plotters.bias.plot_arc_speed_panels,
        plotters.fits.plot_fit_panels,
        plotters.fits.plot_fitted_parameters,
    )

    assert {
        next(iter(inspect.signature(function).parameters))
        for function in functions
    } == {"ms_module_output"}
    noise_parameters = inspect.signature(plotters.noise.plot_iq_panels).parameters
    assert "ms_module_output" in noise_parameters
    assert "sweeps" not in noise_parameters


def measurement(scale: float = 0.0) -> dict:
    # A 50-ohm system with voltage transmission 0.5, 0.25, 0.5.
    full_scale_peak_volts = np.sqrt(2 * 50 * 1e-3 * 10 ** (scale / 10))
    results = {}
    for step, amplitude in enumerate((0.01, 0.1)):
        volts = full_scale_peak_volts * amplitude * np.array([0.5, 0.25, 0.5])
        results[step] = {"upward": {"R1": {
            "frequencies": np.array([599.99e6, 600e6, 600.01e6]),
            "original_center_frequency": 600e6,
            "sweep_amplitude": amplitude,
            "iq_counts": volts.astype(complex) / VOLTS_PER_ROC,
            "iq_volts": volts.astype(complex),
        }}}
    return {"results": results, "dac_scale_dbm": scale}


def measurement_with_catalog(
    *, frequency_hz: float = 600.003e6, amplitude: float = 0.01,
) -> dict:
    block = measurement()
    catalog = ResonatorCatalog([
        Resonator(
            "R1", 1,
            BiasPoint(
                frequency_hz, amplitude, bias_frequency_quantized=False,
            ),
        ),
    ], module=1)
    block["call_params"] = {"catalog": catalog.to_dict()}
    return block


def measurement_with_bias_report(
    *, original_frequency_hz: float = 600.003e6,
    original_amplitude: float = 0.01,
    bias_frequency_hz: float = 600.005e6,
    bias_amplitude: float = 0.1,
) -> dict:
    block = measurement_with_catalog(
        frequency_hz=original_frequency_hz, amplitude=original_amplitude,
    )
    catalog = ResonatorCatalog([
        Resonator(
            "R1", 1,
            BiasPoint(
                bias_frequency_hz, bias_amplitude,
                bias_frequency_quantized=False,
            ),
        ),
    ], module=1)
    block["bias_report"] = BiasReport(
        catalog=catalog, findings=[], settings={},
    ).to_dict()
    return block


@pytest.mark.parametrize("scale", [0.0, -12.0])
def test_multisweep_transmission_uses_drive_power(plotters, scale):
    plotters.multisweep.plot_magnitude_panels(measurement(scale))
    panel = plt.gcf().axes[0]
    for line in panel.lines:
        np.testing.assert_allclose(line.get_ydata(), [-6.0206, -12.0412, -6.0206], atol=1e-4)
    assert panel.get_ylabel() == "|S21| [dB, drive-referenced]"


def test_multisweep_received_power_without_normalization(plotters):
    plotters.multisweep.plot_magnitude_panels(measurement(), normalize=False)
    panel = plt.gcf().axes[0]
    for line, drive_dbm in zip(panel.lines, [-40, -20]):
        np.testing.assert_allclose(
            line.get_ydata(), np.array([-6.0206, -12.0412, -6.0206]) + drive_dbm,
            atol=1e-4,
        )
    assert panel.get_ylabel() == "received power [dBm]"


def test_multisweep_missing_scale_requires_received_power_view(plotters):
    block = measurement()
    block["dac_scale_dbm"] = None
    with pytest.raises(ValueError, match="normalize=False"):
        plotters.multisweep.plot_magnitude_panels(block)
    plotters.multisweep.plot_magnitude_panels(block, normalize=False)
    assert plt.gcf().axes[0].get_ylabel() == "received power [dBm]"


def test_multisweep_zero_drive_cannot_be_a_reference(plotters):
    block = measurement()
    block["results"][0]["upward"]["R1"]["sweep_amplitude"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        plotters.multisweep.plot_magnitude_panels(block)


def test_multisweep_magnitude_marks_reported_bias_point_and_amplitude(plotters):
    block = measurement_with_bias_report()
    plotters.multisweep.plot_magnitude_panels(block)
    panel = plt.gcf().axes[0]

    sweep_lines = [line for line in panel.lines if len(line.get_xdata()) == 3]
    bias_lines = [line for line in panel.lines if len(line.get_xdata()) == 2]
    assert [line.get_linewidth() for line in sweep_lines] == [1.5, 3.5]
    assert [line.get_zorder() for line in sweep_lines] == [1, 2]
    assert len(bias_lines) == 1
    np.testing.assert_allclose(bias_lines[0].get_xdata(), [5, 5])
    assert bias_lines[0].get_linestyle() == "--"


def test_multisweep_bias_amplitude_requires_a_close_match(plotters):
    plotters.multisweep.plot_magnitude_panels(
        measurement_with_bias_report(bias_amplitude=0.1 * (1 + 2e-6)),
    )
    panel = plt.gcf().axes[0]
    sweep_lines = [line for line in panel.lines if len(line.get_xdata()) == 3]
    assert [line.get_linewidth() for line in sweep_lines] == [1.5, 1.5]


def test_multisweep_bias_frequency_can_be_hidden(plotters):
    plotters.multisweep.plot_magnitude_panels(
        measurement_with_bias_report(), show_bias_frequency=False,
    )
    panel = plt.gcf().axes[0]
    assert len(panel.lines) == 2
    assert [line.get_linewidth() for line in panel.lines] == [1.5, 3.5]


def test_multisweep_bias_amplitude_highlight_can_be_hidden(plotters):
    plotters.multisweep.plot_magnitude_panels(
        measurement_with_bias_report(), highlight_bias_amplitude=False,
    )
    panel = plt.gcf().axes[0]
    assert len(panel.lines) == 3
    assert [line.get_linewidth() for line in panel.lines[:2]] == [1.5, 1.5]


def test_multisweep_does_not_mark_the_input_catalog_before_bias_finding(plotters):
    plotters.multisweep.plot_magnitude_panels(measurement_with_catalog())
    panel = plt.gcf().axes[0]
    assert len(panel.lines) == 2
    assert [line.get_linewidth() for line in panel.lines] == [1.5, 1.5]


def biased_measurement() -> dict:
    block = measurement()
    finding = BiasFinding(
        name="R1", iteration=0, amplitude=0.01, frequency_hz=600e6,
        dI_df=0.0, dQ_df=0.0, bifurcated_at=0.1,
        checks={
            0: BifurcationCheck("hysteresis", False, {"separation": 0.2}, 0.5),
            1: BifurcationCheck("hysteresis", True, {"separation": 0.8}, 0.5),
        },
    )
    block["bias_report"] = BiasReport(
        catalog=ResonatorCatalog([], module=1), findings=[finding],
        settings={"direction": "upward", "amplitude_method": "hysteresis"},
    ).to_dict()
    return block


def test_bias_magnitude_is_received_power(plotters):
    plotters.bias.plot_bias_points(biased_measurement())
    panel = plt.gcf().axes[0]
    np.testing.assert_allclose(
        panel.lines[0].get_ydata(), [-46.0206, -52.0412, -46.0206], atol=1e-4,
    )
    np.testing.assert_allclose(panel.lines[1].get_xdata(), [0, 0])
    assert panel.get_ylabel() == "received power [dBm]"


@pytest.mark.parametrize("projection", ["magnitude", "iq"])
def test_bias_plot_shows_fitted_nonlinearity_with_readable_text(plotters, projection):
    block = biased_measurement()
    block["results"][0]["upward"]["R1"]["fits"] = {
        "nonlinear": {"params": {"a": 0.731}, "failed_because": None},
    }
    plotters.bias.plot_bias_points(block, projection=projection)
    note = plt.gcf().axes[0].texts[0]
    assert "a = 0.731" in note.get_text()
    assert note.get_fontsize() == 16


def test_bias_plot_omits_nonlinearity_without_a_parameter(plotters):
    block = biased_measurement()
    block["results"][0]["upward"]["R1"]["fits"] = {
        "nonlinear": {"params": None, "failed_because": "fit did not converge"},
    }
    plotters.bias.plot_bias_points(block)
    assert "a =" not in plt.gcf().axes[0].texts[0].get_text()


def test_bias_plot_labels_rejected_nonlinear_fit(plotters):
    block = biased_measurement()
    block["results"][0]["upward"]["R1"]["fits"] = {
        "nonlinear": {"params": {"a": 0.84}, "failed_because": "high residual"},
    }
    plotters.bias.plot_bias_points(block)
    assert "a = 0.840 (fit rejected)" in plt.gcf().axes[0].texts[0].get_text()


@pytest.mark.parametrize("noise_gate_factor", [0.0, 50.0])
def test_bifurcation_plot_matches_periscope_quantity(plotters, noise_gate_factor):
    block = biased_measurement()
    block["bias_report"]["settings"].update(
        spike_prominence_factor=0.3, noise_gate_factor=noise_gate_factor,
    )
    frequencies = 600e6 + np.arange(8) * 1000
    iq = np.array([0, 1, 3, 4, 4.4, 4.7, 8, 9]) + 1j * np.array(
        [0, 0.4, 1, 2, 2.4, 2.6, 3, 4],
    )
    # Three steps, including one beyond the report's recorded checks.
    for step in range(3):
        block["results"][step] = {}
        for direction in ("upward", "downward"):
            order = slice(None) if direction == "upward" else slice(None, None, -1)
            block["results"][step][direction] = {"R1": {
                "frequencies": frequencies[order], "iq_counts": iq[order] * (step + 1),
                "original_center_frequency": 600e6,
                "sweep_amplitude": 0.01 * (step + 1),
            }}
    plotters.bias.plot_bifurcation_checks(block)
    panel = plt.gcf().axes[0]
    for direction in ("upward", "downward"):
        checks = [bifurcated_by_derivative(
            {direction: block["results"][step][direction]["R1"]},
            spike_prominence_factor=0.3, noise_gate_factor=noise_gate_factor,
        ) for step in range(3)]
        for label, expected in (
            ("Pair strength", [c.metric["pair_strength"] for c in checks]),
            ("Shape threshold", [c.diagnostics["shape_threshold"] for c in checks]),
            ("Noise threshold", [c.diagnostics["noise_threshold"] for c in checks]),
        ):
            line = next(line for line in panel.lines
                        if line.get_label() == f"{label} ({direction})")
            np.testing.assert_allclose(line.get_xdata(), [0.01, 0.02, 0.03])
            np.testing.assert_allclose(line.get_ydata(), expected)
            assert line.get_linestyle() == ("-" if direction == "upward" else "--")
    assert len(panel.lines) == 7  # six curves and the selected amplitude
    assert panel.get_xlabel() == "Drive amplitude [DAC fraction]"
    assert panel.get_ylabel() == "Prominence [1/Hz]"


def test_bifurcation_plot_skips_unusable_traces(plotters):
    # Flat Q and fewer than four samples cannot provide derivative thresholds.
    plotters.bias.plot_bifurcation_checks(biased_measurement())
    panel = plt.gcf().axes[0]
    assert any(text.get_text() == "no usable derivative traces" for text in panel.texts)
    assert not panel.lines


@pytest.mark.parametrize("function", ["plot_bias_points", "plot_bifurcation_checks", "plot_hysteresis_checks"])
def test_bias_plot_requires_embedded_report(plotters, function):
    with pytest.raises(ValueError, match="run find_bias_points"):
        getattr(plotters.bias, function)(measurement())


@pytest.mark.parametrize("function", ["plot_bias_points", "plot_bifurcation_checks", "plot_hysteresis_checks"])
def test_bias_plot_rejects_separate_report(plotters, function):
    block = biased_measurement()
    report = BiasReport.from_dict(block["bias_report"])
    with pytest.raises(TypeError, match="positional argument"):
        getattr(plotters.bias, function)(report, block)


def test_notebook_bias_plot_reads_embedded_report(plotters):
    source = (DEMOS / "bias_finding.md").read_text()
    cell = next(cell for cell in re.findall(r"```python\n(.*?)```", source, re.S)
                if cell.startswith("biasplots.plot_bias_points("))
    module_output = re.match(r"biasplots\.plot_bias_points\((\w+)", cell).group(1)
    namespace = {"biasplots": plotters.bias, module_output: biased_measurement()}
    exec(compile(cell, str(DEMOS / "bias_finding.md"), "exec"), namespace)
    panel = plt.gcf().axes[0]
    np.testing.assert_allclose(
        panel.lines[0].get_ydata(), [-46.0206, -52.0412, -46.0206], atol=1e-4,
    )
    np.testing.assert_allclose(panel.lines[1].get_xdata(), [0, 0])


def smooth_biased_measurement() -> dict:
    """biased_measurement with eight-point sweeps, enough to differentiate."""
    block = biased_measurement()
    frequencies = 600e6 + np.arange(-4, 4) * 1000
    iq = np.array([0, 1, 3, 4, 4.4, 4.7, 8, 9]) + 1j * np.array(
        [0, 0.4, 1, 2, 2.4, 2.6, 3, 4],
    )
    for step in block["results"]:
        block["results"][step]["upward"]["R1"].update(
            frequencies=frequencies, iq_counts=iq * (step + 1),
        )
    return block


@pytest.mark.parametrize("module, function, block", [
    ("multisweep", "plot_magnitude_panels", measurement),
    ("bias", "plot_bias_points", biased_measurement),
    ("bias", "plot_hysteresis_checks", biased_measurement),
    ("bias", "plot_arc_speed_panels", smooth_biased_measurement),
])
def test_panel_plotters_show_the_requested_frequency_range(
    plotters, module, function, block,
):
    getattr(getattr(plotters, module), function)(block(), xlim_khz=(-2.0, 1.5))
    assert plt.gcf().axes[0].get_xlim() == (-2.0, 1.5)


def test_iq_bias_points_have_no_frequency_range_to_set(plotters):
    with pytest.raises(ValueError, match="no frequency axis|has none"):
        plotters.bias.plot_bias_points(
            biased_measurement(), projection="iq", xlim_khz=(-2.0, 1.5),
        )


def test_normalized_iq_retains_count_units(plotters):
    plotters.multisweep.plot_iq_panels(measurement())
    panel = plt.gcf().axes[0]
    assert panel.get_xlabel() == "I [counts / DAC amplitude]"
    assert panel.get_ylabel() == "Q [counts / DAC amplitude]"


def netanal_measurement(scale: float = 0.0, step: int = 0) -> dict:
    na_module_output = measurement(scale)
    na_module_output["measurement"] = "netanal"
    na_module_output["results"] = na_module_output["results"][step]["upward"]["R1"]
    na_module_output["results"]["sweep_amplitude_dbm"] = convert_dacunits_to_dbm(
        na_module_output["results"]["sweep_amplitude"], scale
    )
    trace = na_module_output["results"]
    trace["magnitude_db"] = (
        convert_roc_to_dbm(np.abs(trace["iq_counts"])) - trace["sweep_amplitude_dbm"])
    return na_module_output


def test_netanal_transmission_uses_each_modules_drive_power(plotters):
    modules = {
        "crs0001_rmod1": netanal_measurement(),
        "crs0001_rmod2": netanal_measurement(-12.0, 1),
    }
    plotters.netanal.plot_netanal(modules)
    for number in plt.get_fignums():
        panel = plt.figure(number).axes[0]
        np.testing.assert_allclose(
            panel.lines[0].get_ydata(), [-6.0206, -12.0412, -6.0206], atol=1e-4,
        )
        assert panel.get_ylabel() == "|S21| [dB, drive-referenced]"


def test_netanal_received_power_needs_no_dac_scale(plotters):
    na_module_output = netanal_measurement()
    na_module_output["dac_scale_dbm"] = None
    plotters.netanal.plot_netanal(na_module_output, phase=False, normalize=False)
    panel = plt.gcf().axes[0]
    np.testing.assert_allclose(
        panel.lines[0].get_ydata(), [-46.0206, -52.0412, -46.0206], atol=1e-4,
    )
    assert panel.get_ylabel() == "received power [dBm]"


def test_netanal_missing_magnitude_requires_received_power_view(plotters):
    na_module_output = netanal_measurement()
    na_module_output["dac_scale_dbm"] = None
    na_module_output["results"]["magnitude_db"] = None
    with pytest.raises(ValueError, match="normalize=False"):
        plotters.netanal.plot_netanal(na_module_output)


def test_netanal_plot_uses_stored_magnitude(plotters):
    na_module_output = netanal_measurement()
    na_module_output["results"]["magnitude_db"] = np.array([-3., -9., -3.])
    plotters.netanal.plot_netanal(na_module_output)
    np.testing.assert_array_equal(
        plt.gcf().axes[0].lines[0].get_ydata(), [-3., -9., -3.])


def test_netanal_phase_is_unchanged_by_power_normalization(plotters):
    na_module_output = netanal_measurement()
    na_module_output["results"]["iq_counts"] *= np.exp(1j * np.deg2rad([30, -60, 90]))
    plotters.netanal.plot_netanal(na_module_output)
    np.testing.assert_allclose(plt.gcf().axes[1].lines[0].get_ydata(), [30, -60, 90])


def test_netanal_notebook_transmission_matches_module(plotters):
    na_module_output = netanal_measurement(-12.0, 1)
    trace = na_module_output["results"]
    namespace = {
        "np": np, "plt": plt, "na_module_output": na_module_output,
        "netanal_results": trace, "netanal_iq_counts": trace["iq_counts"],
        "netanal_frequencies": trace["frequencies"],
    }
    path = DEMOS / "network_analysis_find_resonances.md"
    cell = next(cell for cell in re.findall(r"```python\n(.*?)```", path.read_text(), re.S)
                if "magnitude_panel.plot(" in cell)
    exec(compile(cell, str(path), "exec"), namespace)
    panel = plt.gcf().axes[0]
    np.testing.assert_allclose(
        panel.lines[0].get_ydata(), [-6.0206, -12.0412, -6.0206], atol=1e-4,
    )
    assert panel.get_ylabel() == "|S21| [dB, drive-referenced]"


def test_bias_notebook_transmission_matches_module(plotters):
    source = (DEMOS / "bias_finding.md").read_text()
    cell = next(cell for cell in re.findall(r"```python\n(.*?)```", source, re.S)
                if cell.startswith("msplots.plot_magnitude_panels(coarse_multisweep_module_outputs,"))
    exec(compile(cell, str(DEMOS / "bias_finding.md"), "exec"),
         {"msplots": plotters.multisweep, "coarse_multisweep_module_outputs": measurement()})
    panel = plt.gcf().axes[0]
    for line in panel.lines:
        if len(line.get_ydata()):
            np.testing.assert_allclose(
                line.get_ydata(), [-6.0206, -12.0412, -6.0206], atol=1e-4,
            )
    assert panel.get_ylabel() == "|S21| [dB, drive-referenced]"


@pytest.mark.parametrize("compare", ["magnitude", "iq"])
@pytest.mark.parametrize("limit", [0.1, 0.0])
def test_hysteresis_plot_uses_saved_settings(plotters, compare, limit):
    block = biased_measurement()
    block["bias_report"]["settings"].update(compare=compare, max_discrepancy=limit)
    for pair in block["results"].values():
        up = pair["upward"]["R1"]
        pair["downward"] = {"R1": dict(up, iq_counts=up["iq_counts"] * 0.8)}
    plotters.bias.plot_hysteresis_checks(block)
    panel = plt.gcf().axes[0]
    assert len(panel.lines) == 3
    for line, pair in zip(panel.lines, block["results"].values()):
        entries = {direction: sections["R1"] for direction, sections in pair.items()}
        frequencies, separation = hysteresis_separation(entries, compare=compare)
        np.testing.assert_allclose(line.get_xdata(), (frequencies - 600e6) / 1e3)
        np.testing.assert_allclose(line.get_ydata(), separation / (limit or 1))
    np.testing.assert_allclose(panel.lines[-1].get_ydata(), [1, 1] if limit else [0, 0])
    assert panel.lines[0].get_linewidth() > panel.lines[1].get_linewidth()
    assert panel.get_yscale() == ("log" if limit else "linear")


def test_hysteresis_plot_explains_missing_pairs(plotters):
    plotters.bias.plot_hysteresis_checks(biased_measurement())
    panel = plt.gcf().axes[0]
    assert any(text.get_text() == "no usable up/down pairs" for text in panel.texts)
    assert len(panel.lines) == 1  # the threshold remains visible


def noise_measurement() -> dict:
    sweep = dict(measurement()["results"][0]["upward"]["R1"], sweep_direction="upward")
    catalog = ResonatorCatalog([
        Resonator("R1", 7, BiasPoint(600e6, .01, bias_sweep={
            key: sweep[key] for key in BiasPoint.BIAS_SWEEP_KEYS if key in sweep})),
    ], module=1)
    axes = dict(freq_iq=np.arange(5.), freq_dsb=np.arange(-2., 3.))
    data = dict(iq_counts=np.array([2+3j, 3+4j, 4+5j]),
                psd_i=np.arange(5.) - 100, psd_q=np.arange(5.) - 90,
                psd_dual_sideband=np.arange(5.) - 80)
    return dict(measurement="noise", module=1,
                call_params=dict(catalog=catalog.to_dict()),
                results=dict(
                    info=dict(iq_units="adc_counts", spectrum_units="dBm/Hz",
                              slow_sample_rate_hz=2.),
                    shared_slow=axes, shared_pfb=dict(time_s=np.arange(3.) / 100),
                    resonators={"R1": dict(channel=7, bias_amplitude=.01,
                                           bias_frequency_hz=600e6,
                                           slow_data=data,
                                           pfb_data=dict(data, **axes))}))


@pytest.mark.parametrize("units", ["volts", "counts"])
@pytest.mark.parametrize("explicit", [True, False])
def test_noise_iq_overlay_uses_same_units_and_measured_tone(plotters, units, explicit):
    block = noise_measurement()
    if explicit:
        block["results"]["info"]["iq_units"] = "volts"
        for stream in ("slow", "pfb"):
            data = block["results"]["resonators"]["R1"][f"{stream}_data"]
            data["iq_volts"] = data.pop("iq_counts") * VOLTS_PER_ROC
    ms_module_output = (
        dict(measurement(), measurement="multisweep", module=1)
        if explicit else None
    )
    figures = plotters.noise.plot_iq_panels(
        block, units=units, ms_module_output=ms_module_output
    )
    panel = figures[0].axes[0]
    factor = VOLTS_PER_ROC if units == "volts" else 1.
    sweep = measurement()["results"][0]["upward"]["R1"]
    np.testing.assert_allclose(panel.lines[0].get_xdata(), sweep["iq_counts"].real * factor)
    np.testing.assert_allclose(panel.collections[0].get_offsets(),
                               np.array([[2, 3], [3, 4], [4, 5]]) * factor)
    np.testing.assert_allclose(panel.lines[-1].get_xdata(), sweep["iq_counts"][1].real * factor)
    assert panel.get_xlabel() == f"I [{units}]"


def test_noise_iq_refuses_nearest_sweep_at_wrong_drive(plotters):
    block = noise_measurement()
    block["results"]["resonators"]["R1"]["bias_amplitude"] = .03
    ms_module_output = dict(measurement(), measurement="multisweep", module=1)
    with pytest.raises(ValueError, match="amplitudes must match"):
        plotters.noise.plot_iq_panels(
            block, ms_module_output=ms_module_output
        )


@pytest.mark.parametrize("stream", ["slow", "pfb"])
@pytest.mark.parametrize("demean", [False, True])
@pytest.mark.parametrize("units", ["volts", "counts"])
def test_noise_timestream_units_and_spacing(plotters, stream, demean, units):
    block = noise_measurement()
    figures = plotters.noise.plot_timestreams(block, stream=stream, demean=demean, units=units)
    panel = figures[0].axes[0]
    factor = VOLTS_PER_ROC if units == "volts" else 1.
    expected = np.array([2., 3., 4.])
    if demean:
        expected -= expected.mean()
    np.testing.assert_allclose(panel.lines[0].get_ydata(), expected * factor, atol=1e-12 * factor)
    np.testing.assert_allclose(panel.lines[0].get_xdata(),
                               np.arange(3.) / (2 if stream == "slow" else 100))
    assert units in panel.get_ylabel()
    np.testing.assert_array_equal(
        block["results"]["resonators"]["R1"][f"{stream}_data"]["iq_counts"],
                                  [2+3j, 3+4j, 4+5j])


@pytest.mark.parametrize("stream", ["slow", "pfb"])
@pytest.mark.parametrize("dual_sideband", [False, True])
@pytest.mark.parametrize("units", ["dBm/Hz", "dBc/Hz"])
def test_noise_psd_preserves_signed_offsets_units_and_saved_bins(plotters, stream, dual_sideband, units):
    block = noise_measurement()
    block["results"]["info"]["spectrum_units"] = units
    figures = plotters.noise.plot_psds(block, stream=stream, dual_sideband=dual_sideband)
    panel = figures[0].axes[0]
    expected_x = [-2, 2] if dual_sideband else [2, 3, 4]
    expected_y = [-80, -76] if dual_sideband else [-98, -97, -96]
    valid = np.isfinite(panel.lines[0].get_ydata())
    np.testing.assert_array_equal(panel.lines[0].get_xdata()[valid], expected_x)
    np.testing.assert_array_equal(panel.lines[0].get_ydata()[valid], expected_y)
    if dual_sideband:
        assert not valid[2]  # The plotted line must not bridge the omitted carrier.
    assert panel.get_ylabel() == f"PSD [{units}]"
    assert panel.get_xscale() == ("symlog" if dual_sideband else "log")
    assert len(block["results"]["resonators"]["R1"][f"{stream}_data"]["psd_i"]) == 5


def test_noise_plots_explain_missing_pfb(plotters):
    block = noise_measurement()
    del block["results"]["resonators"]["R1"]["pfb_data"]
    with pytest.raises(ValueError, match="no pfb capture"):
        plotters.noise.plot_psds(block, stream="pfb")


def test_noise_iq_explicit_channels_need_supplied_sweep(plotters):
    block = noise_measurement()
    block["call_params"]["catalog"] = None
    with pytest.raises(ValueError, match="supply ms_module_output="):
        plotters.noise.plot_iq_panels(block)


def test_noise_psd_explains_capture_with_only_carrier_bin(plotters):
    block = noise_measurement()
    block["results"]["shared_slow"]["freq_dsb"] = np.array([0.])
    block["results"]["resonators"]["R1"]["slow_data"] \
        ["psd_dual_sideband"] = np.array([0.])
    figures = plotters.noise.plot_psds(block, dual_sideband=True)
    assert "no bins beyond" in figures[0].axes[0].texts[0].get_text()


def test_speed_change_plot_marks_pairs_without_threshold_lines(plotters):
    block = smooth_biased_measurement()
    plotters.bias.plot_arc_speed_panels(block, quantity="spikes")
    panel = plt.gcf().axes[0]
    for step in block["results"]:
        entry = block["results"][step]["upward"]["R1"]
        pair = bifurcated_by_derivative({"upward": entry}).diagnostics["pair"]
        if pair is not None:
            frequencies, speed = normalized_arc_speed(entry)
            indices = [pair["positive_index"], pair["negative_index"]]
            expected = np.diff(speed)[indices]
            assert any(np.allclose(line.get_ydata(), expected)
                       for line in panel.lines if line.get_marker() == "o")
    assert all(line.get_transform() == panel.transData for line in panel.lines)


def test_workbook_fit_crosscheck_draws_measurements_and_a_title(plotters):
    source = (DEMOS / "bias_finding.md").read_text()
    cell = next(cell for cell in re.findall(r"```python\n(.*?)```", source, re.S)
                if cell.startswith("import matplotlib.pyplot as plt"))
    block = biased_measurement()
    namespace = {"refined_multisweep_module_outputs": block,
                 "refined_bias_report": BiasReport.from_dict(block["bias_report"])}
    exec(compile(cell, str(DEMOS / "bias_finding.md"), "exec"), namespace)
    panel = plt.gcf().axes[0]
    assert panel.get_title().startswith("R1: step 0, ")
    assert any(len(line.get_xdata()) == 3 for line in panel.lines)


@pytest.mark.parametrize("descending", [False, True])
def test_search_plotters_use_measurement_arrays(plotters, descending):
    from rfmux.tuning import find_resonances_in_netanal
    na_module_output = netanal_measurement()
    trace = na_module_output["results"]
    trace["frequencies"] = np.linspace(1e9, 1.001e9, 101)
    trace["magnitude_db"] = -8 / (1 + ((np.arange(101) - 35) / 3)**2)
    if descending:
        trace["frequencies"] = trace["frequencies"][::-1]
        trace["magnitude_db"] = trace["magnitude_db"][::-1]
    search = find_resonances_in_netanal(na_module_output, min_Q=None, save=False)
    assert len(search) == 1
    plotters.netanal.plot_resonance_search(na_module_output)
    np.testing.assert_array_equal(
        plt.gcf().axes[0].lines[0].get_ydata(), trace["magnitude_db"])
    plotters.netanal.plot_candidate_details(na_module_output)
    line = plt.gcf().axes[0].lines[0]
    assert np.min(line.get_ydata()) == np.min(trace["magnitude_db"])
