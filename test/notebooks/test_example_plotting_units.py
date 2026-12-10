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
        plotters.bias.plot_bifurcation_checks,
        plotters.bias.plot_hysteresis_checks,
        plotters.bias.plot_arc_speed_panels,
        plotters.fits.plot_fit_panels,
        plotters.fits.plot_fit_histograms,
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


@pytest.mark.parametrize("function", ["plot_bifurcation_checks", "plot_hysteresis_checks"])
def test_bias_plot_requires_embedded_report(plotters, function):
    with pytest.raises(ValueError, match="run find_bias_points"):
        getattr(plotters.bias, function)(measurement())


@pytest.mark.parametrize("function", ["plot_bifurcation_checks", "plot_hysteresis_checks"])
def test_bias_plot_rejects_separate_report(plotters, function):
    block = biased_measurement()
    report = BiasReport.from_dict(block["bias_report"])
    with pytest.raises(TypeError, match="positional argument"):
        getattr(plotters.bias, function)(report, block)


def test_notebook_bias_plot_reads_embedded_report(plotters):
    source = (DEMOS / "bias_finding.md").read_text()
    cell = next(cell for cell in re.findall(r"```python\n(.*?)```", source, re.S)
                if cell.startswith("msplots.plot_magnitude_panels(") and 'iterations="bias"' in cell)
    module_output = re.match(r"msplots\.plot_magnitude_panels\((\w+)", cell).group(1)
    namespace = {"msplots": plotters.multisweep, module_output: measurement_with_bias_report(
        bias_frequency_hz=600e6, bias_amplitude=.01)}
    exec(compile(cell, str(DEMOS / "bias_finding.md"), "exec"), namespace)
    panel = plt.gcf().axes[0]
    np.testing.assert_allclose(
        panel.lines[0].get_ydata(), [-6.0206, -12.0412, -6.0206], atol=1e-4,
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
    ("bias", "plot_hysteresis_checks", biased_measurement),
    ("bias", "plot_arc_speed_panels", smooth_biased_measurement),
])
def test_panel_plotters_show_the_requested_frequency_range(
    plotters, module, function, block,
):
    getattr(getattr(plotters, module), function)(block(), xlim_khz=(-2.0, 1.5))
    assert plt.gcf().axes[0].get_xlim() == (-2.0, 1.5)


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
    for module_output in modules.values():
        plotters.netanal.plot_netanal(module_output)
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


def test_mini_netanal_shows_stored_drive_referenced_magnitude(plotters):
    block = netanal_measurement()
    block["results"]["magnitude_db"] = np.array([-3., -9., -3.])
    plotters.netanal.plot_mini_netanal(block)
    fig = plt.gcf()
    assert len(fig.axes) == 1
    assert tuple(fig.get_size_inches()) == (8.0, 4.0)
    np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), [-3., -9., -3.])
    assert fig.axes[0].get_ylabel() == "|S21| [dB, drive-referenced]"


def test_mini_netanal_can_show_received_power_dbm(plotters):
    block = netanal_measurement()
    block["dac_scale_dbm"] = None
    plotters.netanal.plot_mini_netanal(block, normalize=False)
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


def test_search_plot_marks_saved_frequency_bounds(plotters):
    from rfmux.tuning import find_resonances_in_netanal

    block = netanal_measurement()
    trace = block["results"]
    trace["frequencies"] = np.linspace(1e9, 1.001e9, 101)
    trace["magnitude_db"] = -8 / (1 + ((np.arange(101) - 50) / 3)**2)
    find_resonances_in_netanal(
        block, min_Q=None, fmin=1.0003e9,
        fmax=1.0007e9, save=False,
    )
    assert trace["resonance_search"]["settings"]["fmin"] == 1.0003e9
    assert trace["resonance_search"]["settings"]["fmax"] == 1.0007e9

    plotters.netanal.plot_resonance_search(block)
    panel = plt.gcf().axes[0]
    assert len(panel.patches) == 2
    np.testing.assert_allclose(
        [(patch.get_x(), patch.get_x() + patch.get_width())
         for patch in panel.patches],
        [(1000.0, 1000.3), (1000.7, 1001.0)],
    )
    assert [line.get_xdata()[0] for line in panel.lines[1:]] == pytest.approx(
        [1000.3, 1000.7])
    labels = [text.get_text() for text in panel.get_legend().get_texts()]
    assert "outside search range" in labels
    assert "search min: 1000.300 MHz" in labels
    assert "search max: 1000.700 MHz" in labels


def test_search_plot_omits_bounds_that_do_not_limit_the_span(plotters):
    from rfmux.tuning import find_resonances_in_netanal

    block = netanal_measurement()
    trace = block["results"]
    trace["frequencies"] = np.linspace(1e9, 1.001e9, 101)
    trace["magnitude_db"] = -8 / (1 + ((np.arange(101) - 50) / 3)**2)
    find_resonances_in_netanal(
        block, min_Q=None, fmin=1e9,
        fmax=1.001e9, save=False,
    )

    plotters.netanal.plot_resonance_search(block)
    panel = plt.gcf().axes[0]
    assert not panel.patches
    assert len(panel.lines) == 1


def test_search_plot_reads_previous_saved_frequency_keys(plotters):
    from rfmux.tuning import find_resonances_in_netanal

    block = netanal_measurement()
    find_resonances_in_netanal(block, min_Q=None, save=False)
    saved_settings = block["results"]["resonance_search"]["settings"]
    saved_settings.pop("fmin")
    saved_settings.pop("fmax")
    saved_settings.update({
        "min_frequency_hz": 599.995e6,
        "max_frequency_hz": 600.005e6,
    })

    plotters.netanal.plot_resonance_search(block)
    assert len(plt.gcf().axes[0].patches) == 2


@pytest.mark.parametrize("function", ["plot_magnitude_panels", "plot_iq_panels"])
@pytest.mark.parametrize("color_unit", ["normalized", "dbm"])
def test_multisweep_batches_keep_selection_colours_and_filename(plotters, function, color_unit):
    block = measurement(-12.)
    block["file_metadata"] = {"path": "/measurements/sweep.pkl"}
    for step in block["results"]:
        up = block["results"][step]["upward"]
        up["R2"] = dict(up["R1"])
        block["results"][step]["downward"] = dict(up)
    getattr(plotters.multisweep, function)(
        block, names=["R2", "R1"], iterations=[0, 1],
        directions="downward", batchlen=1, color_unit=color_unit,
    )
    figures = [plt.figure(number) for number in plt.get_fignums()]
    assert len(figures) == 2
    for index, fig in enumerate(figures):
        assert fig._suptitle.get_text() == "sweep.pkl"
        panel = fig.axes[0]
        assert panel.get_title().startswith(["R2", "R1"][index])
        assert len(panel.lines) == 2
        assert all(line.get_linestyle() == "--" for line in panel.lines)
        bar = fig.axes[-1]
        np.testing.assert_allclose(bar.get_ylim(),
                                   [-52, -32] if color_unit == "dbm" else [.01, .1])
        assert ("dBm" if color_unit == "dbm" else "normalized") in bar.get_ylabel()
    for index in range(2):
        np.testing.assert_allclose(figures[0].axes[0].lines[index].get_color(),
                                   figures[1].axes[0].lines[index].get_color())
    cmap = plotters.multisweep.AMPLITUDE_CMAP
    np.testing.assert_allclose(cmap(0.), plt.get_cmap("gnuplot")(.15))
    np.testing.assert_allclose(cmap(1.), plt.get_cmap("gnuplot")(.85))


def test_multisweep_step_selection_and_unsaved_title(plotters):
    plotters.multisweep.plot_iq_panels(measurement(), iterations=1, directions=None)
    fig = plt.gcf()
    assert fig._suptitle.get_text() == "Unsaved multisweep"
    assert len(fig.axes[0].lines) == 1


@pytest.mark.parametrize("color_unit", ["dbm", "invalid"])
def test_multisweep_colour_validation(plotters, color_unit):
    block = measurement()
    block["dac_scale_dbm"] = None
    with pytest.raises(ValueError, match="color_unit"):
        plotters.multisweep.plot_iq_panels(block, color_unit=color_unit)


@pytest.mark.parametrize("function", ["plot_netanal", "plot_mini_netanal", "plot_resonance_search", "plot_candidate_details"])
@pytest.mark.parametrize("path, title, expected", [
    ("/data/netanal.pkl", None, "netanal.pkl"),
    (None, None, "Unsaved network analysis"),
    ("/data/netanal.pkl", "My scan", "My scan"),
])
def test_netanal_plot_titles(plotters, function, path, title, expected):
    from rfmux.tuning import find_resonances_in_netanal
    block = netanal_measurement()
    trace = block["results"]
    trace["frequencies"] = np.linspace(1e9, 1.001e9, 101)
    trace["magnitude_db"] = -8 / (1 + ((np.arange(101) - 35) / 3)**2)
    trace["iq_counts"] = np.ones(101, dtype=complex)
    if path is not None:
        block["file_metadata"] = {"path": path}
    find_resonances_in_netanal(block, min_Q=None, save=False)
    getattr(plotters.netanal, function)(block, title=title)
    assert plt.gcf()._suptitle.get_text() == expected


@pytest.mark.parametrize("function", ["plot_netanal", "plot_mini_netanal", "plot_resonance_search", "plot_candidate_details"])
def test_netanal_plotters_require_one_module(plotters, function):
    with pytest.raises(TypeError, match="one module's output"):
        getattr(plotters.netanal, function)({"crs0001_rmod1": netanal_measurement()})


def test_netanal_candidate_batches_preserve_markers_and_rejection_reason(plotters, monkeypatch):
    block = netanal_measurement()
    block["file_metadata"] = {"path": "/data/netanal.pkl"}
    accepted = SimpleNamespace(index=1, frequency_hz=600e6, width_hz=2000.,
                               depth_db=6., rejected_because=None)
    rejected = SimpleNamespace(index=2, frequency_hz=600.01e6, width_hz=1000.,
                               depth_db=2., rejected_because="Too shallow")
    search = SimpleNamespace(candidates=[accepted], rejected=[rejected])
    monkeypatch.setattr(plotters.netanal, "load_resonance_search", lambda block: search)
    plotters.netanal.plot_candidate_details(block, include_rejected=True, batchlen=1)
    figures = [plt.figure(number) for number in plt.get_fignums()]
    assert len(figures) == 2
    for fig, candidate in zip(figures, [accepted, rejected]):
        assert fig._suptitle.get_text() == "netanal.pkl"
        panel = fig.axes[0]
        floor = block["results"]["magnitude_db"][candidate.index]
        np.testing.assert_allclose(panel.collections[0].get_segments()[0],
                                   [[0, floor], [0, floor + candidate.depth_db]])
        np.testing.assert_allclose(panel.collections[1].get_segments()[0],
                                   [[-candidate.width_hz / 2000, floor + candidate.depth_db / 2],
                                    [candidate.width_hz / 2000, floor + candidate.depth_db / 2]])
    assert "Too shallow" in figures[1].axes[0].texts[0].get_text()


def fitted_measurement(model: str = "skewed", skewed_normalized: bool = True,
                       scale: float = 0.) -> dict:
    from rfmux.tuning.fits import s21_skewed, nonlinear_iq
    block = measurement(scale)
    block["file_metadata"] = {"path": "/data/fitted_sweep.pkl"}
    for step in block["results"]:
        sweep = block["results"][step]["upward"]["R1"]
        frequencies = np.linspace(599.8e6, 600.2e6, 101)
        sweep["frequencies"] = frequencies
        amplitude = sweep["sweep_amplitude"]
        gain = amplitude * 10**(scale / 20) * 10000
        if model == "skewed":
            params = dict(fr=600e6, Qr=10000., Qcre=20000., Qcim=1000., A=gain)
            iq = s21_skewed(frequencies, **params).astype(complex)
            if skewed_normalized:
                params["A"] /= abs(iq[-1])
            fit = dict(params=params, failed_because=None, normalized=skewed_normalized)
        else:
            params = dict(fr=600e6, Qr=10000., amp=.5, phi=.1, a=0., i0=1., q0=.3)
            iq = gain * nonlinear_iq(frequencies, **params)
            fit = dict(params=params, gain=gain, failed_because=None)
        sweep["iq_counts"] = iq
        sweep["fits"] = {model: fit}
    return block


@pytest.mark.parametrize("model, skewed_normalized", [("skewed", True), ("skewed", False), ("nonlinear", True)])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("scale", [0., -12.])
def test_fit_curves_and_measurements_share_power_units(plotters, model, skewed_normalized, normalize, scale):
    block = fitted_measurement(model, skewed_normalized, scale)
    plotters.fits.plot_fit_panels(block, model=model, oversample=1,
                                 normalize=normalize)
    panel = plt.gcf().axes[0]
    for step in block["results"]:
        sweep = block["results"][step]["upward"]["R1"]
        expected = convert_roc_to_dbm(abs(sweep["iq_counts"]))
        if normalize:
            expected -= convert_dacunits_to_dbm(sweep["sweep_amplitude"], scale)
        np.testing.assert_allclose(panel.lines[2*step].get_ydata(), expected)
        np.testing.assert_allclose(panel.lines[2*step+1].get_ydata(), expected)
    assert panel.get_ylabel() == ("|S21| [dB, drive-referenced]" if normalize else "received power [dBm]")


def test_fit_received_power_needs_no_dac_scale(plotters):
    block = fitted_measurement()
    block["dac_scale_dbm"] = None
    with pytest.raises(ValueError, match="normalize=False"):
        plotters.fits.plot_fit_panels(block)
    plotters.fits.plot_fit_panels(block, normalize=False)
    assert plt.gcf().axes[0].get_ylabel() == "received power [dBm]"


def test_fit_zero_drive_cannot_be_reference(plotters):
    block = fitted_measurement()
    block["results"][0]["upward"]["R1"]["sweep_amplitude"] = 0.
    with pytest.raises(ValueError, match="positive"):
        plotters.fits.plot_fit_panels(block)


def test_failed_fit_keeps_measured_data_and_reason(plotters):
    block = fitted_measurement()
    sweep = block["results"][0]["upward"]["R1"]
    sweep["fits"]["skewed"] = dict(params=None, failed_because="No convergence")
    plotters.fits.plot_fit_panels(block, iterations=0)
    panel = plt.gcf().axes[0]
    assert len(panel.lines) == 1
    assert "No convergence" in panel.texts[0].get_text()


def test_circle_fit_stays_in_counts_without_dac_scale(plotters):
    block = measurement()
    block["dac_scale_dbm"] = None
    sweep = block["results"][0]["upward"]["R1"]
    sweep["fits"] = {"circle": dict(center=2+3j, radius=4., failed_because=None)}
    plotters.fits.plot_fit_panels(block, model="circle", iterations=0)
    panel = plt.gcf().axes[0]
    np.testing.assert_allclose(panel.lines[0].get_xdata(), sweep["iq_counts"].real)
    curve = panel.lines[1].get_xdata() + 1j*panel.lines[1].get_ydata()
    np.testing.assert_allclose(abs(curve - (2+3j)), 4.)
    assert panel.get_ylabel() == "Q [counts]"


def test_fit_panels_at_bias_selects_a_different_step_per_resonator(plotters):
    block = measurement()
    catalog = ResonatorCatalog([
        Resonator(name, channel, BiasPoint(600e6, amplitude))
        for name, channel, amplitude in (("R1", 1, 0.01), ("R2", 2, 0.1))
    ], module=1)
    block["call_params"] = {"catalog": catalog.to_dict()}
    for step in block["results"]:
        sweeps = block["results"][step]["upward"]
        sweeps["R2"] = dict(sweeps["R1"])
        for sweep in sweeps.values():
            sweep["fits"] = {"circle": dict(center=0j, radius=1.,
                                             failed_because=None)}
    del block["results"][0]["upward"]["R2"]["fits"]
    del block["results"][1]["upward"]["R1"]["fits"]

    plotters.fits.plot_fit_panels(block, model="circle", at_bias=True,
                                  batchlen=None)
    panels = plt.gcf().axes
    assert len(panels) == 2
    for panel, name, step in zip(panels, ("R1", "R2"), (0, 1)):
        assert len(panel.lines) == 3
        np.testing.assert_allclose(
            panel.lines[0].get_xdata(),
            block["results"][step]["upward"][name]["iq_counts"].real,
        )


def test_fit_plot_batches_use_filename(plotters):
    block = fitted_measurement()
    for step in block["results"]:
        sweeps = block["results"][step]["upward"]
        sweeps["R2"] = dict(sweeps["R1"])
    plotters.fits.plot_fit_panels(block, names=["R2", "R1"], batchlen=1)
    figures = [plt.figure(number) for number in plt.get_fignums()]
    assert len(figures) == 2
    assert all(fig._suptitle.get_text() == "fitted_sweep.pkl" for fig in figures)


def test_fit_histograms_show_frequency_and_medians(plotters):
    block = measurement()
    block["file_metadata"] = {"path": "/data/fitted_sweep.pkl"}
    rows = block["results"][0]["upward"]
    for name, frequency, qr in (("R1", 600e6, 10000.),
                                ("R2", 601e6, 20000.),
                                ("R3", 602e6, 30000.)):
        rows[name] = dict(rows["R1"])
        rows[name]["fits"] = {"skewed": dict(
            params=dict(fr=frequency, Qr=qr, Qc=2 * qr, Qi=3 * qr),
            failed_because=None,
        )}
    summaries = plotters.fits.plot_fit_histograms(block, iterations=0)
    fig = plt.gcf()
    assert fig._suptitle.get_text() == "fitted_sweep.pkl"
    panels = [ax for ax in fig.axes if ax.get_title()]
    assert [ax.get_title() for ax in panels] == ["Resonant frequency", "Qr", "Qc", "Qi"]
    np.testing.assert_allclose(panels[0].collections[-1].get_offsets()[:, 1],
                               [600, 601, 602])
    assert panels[0].collections[-1].norm.vmin == 1e3
    assert panels[0].collections[-1].norm.vmax == 1e6
    for panel, median in zip(panels[1:], (20000., 40000., 60000.)):
        assert sum(panel.patches[0].get_data().values) == 3
        assert panel.lines[0].get_xdata()[0] == median
        assert panel.get_xlim() == (1e3, 1e6)
        assert f"median: {median:.1e}\nstd:" in panel.get_legend().get_texts()[0].get_text()
        assert "std:" in panel.get_legend().get_texts()[0].get_text()
        assert panel.get_legend().get_texts()[0].get_text().endswith("\nN=3")
    assert summaries["Qr"] == {
        "median": 20000., "spread": np.std([10000., 20000., 30000.]),
        "spread_kind": "stddev",
        "n": 3, "total": 3,
    }


def test_fit_histogram_percentiles_exclude_rejected_and_unplaceable(plotters):
    block = measurement()
    rows = block["results"][0]["upward"]
    for name, qr, reason in (("R1", 10000., None),
                             ("R2", 20000., None),
                             ("R3", -5000., None),
                             ("R4", 40000., "rejected")):
        rows[name] = dict(rows["R1"])
        rows[name]["fits"] = {"skewed": dict(
            params=dict(fr=600e6 + qr, Qr=qr, Qc=30000., Qi=50000.),
            failed_because=reason,
        )}
    summaries = plotters.fits.plot_fit_histograms(
        block, iterations=0, spread="percentile", percentiles=(25, 75),
    )
    qr_panel = next(ax for ax in plt.gcf().axes if ax.get_title() == "Qr")
    assert sum(qr_panel.patches[0].get_data().values) == 2
    assert "median: 1.5e+04\nP25–P75: 1.2e+04–1.8e+04" in qr_panel.get_legend().get_texts()[0].get_text()
    assert "N=2 (of total 3)" in qr_panel.get_legend().get_texts()[0].get_text()
    assert summaries["Qr"] == {
        "median": 15000., "spread": (12500., 17500.),
        "spread_kind": "percentile", "n": 2, "total": 3,
    }
    plural = plotters.fits.plot_fit_histograms(
        block, iterations=0, spread="percentiles",
    )
    assert plural["Qr"]["spread_kind"] == "percentile"


def test_fit_histogram_limits_clip_bins_and_qr_colour_scale(plotters):
    block = measurement()
    rows = block["results"][0]["upward"]
    for name, qr in (("R1", 1000.), ("R2", 2000.), ("R3", 3000.),
                     ("R4", 9000.)):
        rows[name] = dict(rows["R1"])
        rows[name]["fits"] = {"skewed": dict(
            params=dict(fr=600e6 + qr, Qr=qr, Qc=2 * qr, Qi=3 * qr),
            failed_because=None,
        )}
    summaries = plotters.fits.plot_fit_histograms(block, iterations=0,
                                                  x_limits=(1500., 5000.))
    panels = [ax for ax in plt.gcf().axes if ax.get_title()]
    scatter = panels[0].collections[-1]
    assert (scatter.norm.vmin, scatter.norm.vmax) == (1500., 5000.)
    assert scatter.norm(1000.) == 0 and scatter.norm(9000.) == 1
    qr_panel = panels[1]
    assert qr_panel.get_xlim() == (1500., 5000.)
    assert sum(qr_panel.patches[0].get_data().values) == 2
    assert qr_panel.lines[0].get_xdata()[0] == 2500.
    assert "N=2 (of total 4)" in qr_panel.get_legend().get_texts()[0].get_text()
    assert summaries["Qr"] == {
        "median": 2500., "spread": 500., "spread_kind": "stddev",
        "n": 2, "total": 4,
    }
    empty = plotters.fits.plot_fit_histograms(block, iterations=0,
                                               x_limits=(1e7, 1e8))
    assert empty["Qr"] == {"median": None, "spread": None,
                           "spread_kind": "stddev", "n": 0, "total": 4}


def test_fit_histogram_selects_iterations_and_directions(plotters):
    block = measurement()
    for step in block["results"]:
        upward = block["results"][step]["upward"]["R1"]
        upward["fits"] = {"skewed": dict(
            params=dict(fr=600e6, Qr=10000. + step, Qc=20000., Qi=30000.),
            failed_because=None,
        )}
        downward = dict(upward)
        downward["fits"] = {"skewed": dict(
            params=dict(fr=601e6, Qr=40000. + step, Qc=50000., Qi=60000.),
            failed_because=None,
        )}
        block["results"][step]["downward"] = {"R1": downward}
    plotters.fits.plot_fit_histograms(block, iterations=[1], directions="downward")
    qr_panel = next(ax for ax in plt.gcf().axes if ax.get_title() == "Qr")
    assert qr_panel.lines[0].get_xdata()[0] == 40001.
    plotters.fits.plot_fit_histograms(block, iterations=0,
                                     directions=["upward", "downward"])
    qr_panel = next(ax for ax in plt.gcf().axes if ax.get_title() == "Qr")
    assert sum(qr_panel.patches[0].get_data().values) == 2


def test_nonlinear_fit_histograms_include_a_and_available_quality_factors(plotters):
    from rfmux.tuning.fits import BIFURCATION_A

    block = measurement()
    rows = block["results"][0]["upward"]
    for name, qr, a, amp in (("R1", 10000., 0.1, 0.5),
                             ("R2", 20000., 0.4, 0.8),
                             ("R3", 30000., 0.9, 1.1)):
        params = dict(fr=600e6 + qr, Qr=qr, a=a, amp=amp)
        if amp < 1:
            params["Qc"] = qr / amp
            params["Qi"] = qr / (1 - amp)
        rows[name] = dict(rows["R1"])
        rows[name]["fits"] = {"nonlinear": dict(
            params=params, failed_because=None,
        )}

    summaries = plotters.fits.plot_fit_histograms(
        block, model="nonlinear", iterations=0,
    )
    panels = [ax for ax in plt.gcf().axes if ax.get_title()]
    assert [ax.get_title() for ax in panels] == [
        "Resonant frequency", "Qr", "Qc", "Qi", "a",
    ]
    assert summaries["Qr"]["n"] == 3
    assert summaries["Qc"]["n"] == summaries["Qi"]["n"] == 2
    assert summaries["a"]["median"] == 0.4
    assert summaries["a"]["n"] == 3
    assert panels[-1].get_xlim() == (0., 1.)
    assert panels[-1].get_xscale() == "linear"
    np.testing.assert_allclose(panels[-1].patches[0].get_data().edges,
                               np.linspace(0., 1., 31))
    assert panels[-1].lines[0].get_xdata()[0] == BIFURCATION_A
    assert panels[-1].lines[0].get_linestyle() == "--"
    assert panels[-1].lines[0].get_color() == "C2"
    assert "Bifurcation limit" in panels[-1].get_legend().get_texts()[0].get_text()


def test_nonlinear_a_histogram_shows_small_values_and_counts_zero(plotters):
    block = measurement()
    rows = block["results"][0]["upward"]
    for name, a in (("R1", 0.), ("R2", 1e-5), ("R3", 1e-3)):
        rows[name] = dict(rows["R1"])
        rows[name]["fits"] = {"nonlinear": dict(
            params=dict(fr=600e6, Qr=10000., a=a), failed_because=None,
        )}

    summaries = plotters.fits.plot_fit_histograms(block, model="nonlinear")
    panel = next(ax for ax in plt.gcf().axes if ax.get_title() == "a")
    assert panel.get_xlim() == (0., 1.)
    assert sum(panel.patches[0].get_data().values) == 3
    assert summaries["a"]["n"] == 3
    assert summaries["a"]["total"] == 3
    assert "N=3" in panel.get_legend().get_texts()[1].get_text()


@pytest.mark.parametrize("function", ["plot_magnitude_panels", "plot_iq_panels"])
@pytest.mark.parametrize("directions", [None, "downward"])
def test_multisweep_bias_selection_uses_each_resonators_amplitude(plotters, function, directions):
    block = measurement_with_bias_report()
    catalog = block["bias_report"]["catalog"]["resonators"]
    catalog["R2"] = dict(catalog["R1"], channel=2, bias=dict(catalog["R1"]["bias"], amplitude=.01))
    for step in block["results"]:
        up = block["results"][step]["upward"]
        up["R2"] = dict(up["R1"])
        block["results"][step]["downward"] = dict(up)
    getattr(plotters.multisweep, function)(
        block, iterations="bias", directions=directions,
        names=["R2", "R1"], batchlen=1, normalize=False,
    )
    figures = [plt.figure(number) for number in plt.get_fignums()]
    assert len(figures) == 2
    for index, step in enumerate([0, 1]):
        panel = figures[index].axes[0]
        traces = [line for line in panel.lines if len(line.get_xdata()) == 3]
        assert len(traces) == (2 if directions is None else 1)
        sweep = block["results"][step]["upward"]["R1"]
        if function == "plot_magnitude_panels":
            np.testing.assert_allclose(traces[0].get_ydata(), convert_roc_to_dbm(abs(sweep["iq_counts"])))
        else:
            np.testing.assert_allclose(traces[0].get_xdata(), sweep["iq_counts"].real)
        if directions == "downward":
            assert traces[0].get_linestyle() == "--"


@pytest.mark.parametrize("problem, message", [
    ("no_report", "requires a bias_report"),
    ("missing_bias", "no reported bias amplitude"),
    ("unmatched", "no sweep matching"),
])
def test_multisweep_bias_selection_requires_a_matching_reported_amplitude(plotters, problem, message):
    block = measurement_with_bias_report()
    if problem == "no_report":
        del block["bias_report"]
    elif problem == "missing_bias":
        block["bias_report"]["catalog"]["resonators"]["R1"]["bias"] = None
    else:
        block["bias_report"]["catalog"]["resonators"]["R1"]["bias"]["amplitude"] = .09
    with pytest.raises(ValueError, match=message):
        plotters.multisweep.plot_magnitude_panels(block, iterations="bias")


def test_multisweep_bias_selection_tolerates_amplitude_roundoff(plotters):
    block = measurement_with_bias_report(bias_amplitude=.1 * (1 + 5e-7))
    plotters.multisweep.plot_magnitude_panels(block, iterations="bias")
    traces = [line for line in plt.gcf().axes[0].lines if len(line.get_xdata()) == 3]
    assert len(traces) == 1
    assert traces[0].get_linewidth() == 3.5
