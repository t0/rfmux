"""Calibrate configured tones using one sweep section per tone.

This supports tones configured manually or by the simulator, allowing
measured IQ changes to be converted to frequency shifts in Hz.
"""

from __future__ import annotations

from ...core.hardware_map import macro
from ...core.resonators import BiasPoint, Resonator, ResonatorCatalog
from ...core.schema import CRS
from ...resonator_names import syllabic_names_from_frequency
from ...tuning.bias import calibrated_at
from .channel_selection import get_biased_channels


@macro(CRS, register=True)
async def empirically_calibrate_df(
    crs,
    module: int,
    *,
    span_hz: float = 20e3,
    npoints_per_sweep: int = 41,
    nsamps: int = 10,
    save: bool | None = None,
    progress_callback=None,
) -> ResonatorCatalog:
    """Return a calibrated catalog of the tones configured on one module.

    Each biased channel is represented by a resonator at its configured
    frequency and amplitude, with a name derived from the frequency. An
    upward sweep section of ``span_hz`` is measured around each tone at its
    configured amplitude. IQ slopes at the tone frequency, the sweep section
    and its fits, and the measured power are stored in the bias point.

    The tones are then restored with ``crs.apply_bias``. If ``save`` is True,
    the catalog is saved as a ``bias_catalog`` file. If False, it is not
    saved. If None, saving is controlled by the autosave setting.

    If no channels are biased, an empty catalog is returned.
    """
    channels = await get_biased_channels(crs, module)
    if not channels:
        return ResonatorCatalog([], module=module)
    nco = await crs.get_nco_frequency(module=module)
    async with crs.tuber_context() as ctx:
        for channel in channels:
            ctx.get_frequency(channel=channel, module=module)
            ctx.get_amplitude(channel=channel, module=module)
        values = await ctx()
    tones = [(channel, nco + values[2 * i], values[2 * i + 1])
             for i, channel in enumerate(channels)]
    names = syllabic_names_from_frequency([f for _, f, _ in tones])
    # Use the configured frequencies without rounding to the tone grid.
    catalog = ResonatorCatalog(
        [Resonator(name=name, channel=channel,
                   bias=BiasPoint(frequency_hz=f, amplitude=a,
                                  bias_frequency_quantized=False))
         for name, (channel, f, a) in zip(names, tones)],
        module=module)

    sweeps = await crs.multisweep(
        catalog, span_hz=span_hz, npoints_per_sweep=npoints_per_sweep,
        nsamps=nsamps, save=False, progress_callback=progress_callback)
    swept = sweeps[crs.module[module].index()]["results"][0]["upward"]
    for r in catalog:
        r.bias = calibrated_at(swept[r.name], r.bias)

    await crs.apply_bias(catalog, save=save, label="empirical_df")
    return catalog
