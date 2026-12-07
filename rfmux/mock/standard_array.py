"""Build a reproducible simulated array for tests and notebooks.

:func:`standard_array` uses a fixed seed and a warmer bath so resonances are
resolved by the default sweep grids. Pass ``overrides`` to change the config.
The server uses RPC only; it does not stream UDP.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..core import resonators as _resonators
from ..core.schema import CRS
from ..core.session import load_session
from ..resonator_names import syllabic_names_from_frequency
from . import config as _config

__all__ = ["STANDARD_ARRAY", "STANDARD_MODULE", "SESSION", "standard_array"]

#: The module the array is served on. One number, so a test never has to ask.
STANDARD_MODULE = 1

#: Overrides on ``rfmux.mock.config.MOCK_DEFAULTS``. Everything not named here
#: is the simulator's default, noise included: the array is meant to look like
#: a board, and a test that wants it quiet turns the noise off itself.
STANDARD_ARRAY: dict[str, Any] = {
    "num_resonances": 8,
    # A 100 MHz band, so one NCO setting covers the whole array and a netanal
    # over it is quick. Eight resonators in it are well separated.
    "freq_start": 1.00e9,
    "freq_end": 1.10e9,
    "resonator_random_seed": 42,      # the same eight resonators every time
    "auto_bias_kids": True,           # the simulator biases each one
    # The bath temperature sets Q through the quasiparticle density. The
    # default 0.12 K gives Q near 3e5, a 4 kHz linewidth that a 1 kHz sweep
    # grid barely resolves; 0.23 K gives Q near 5e4 and a 20 kHz linewidth,
    # so multisweep's default 100 kHz span holds five linewidths with twenty
    # points across each, and a netanal on a few-kHz grid cannot miss one.
    "T": 0.23,
}

#: The hardware map for a simulated board served over RPC.
SESSION = """
!HardwareMap
- !flavour "rfmux.mock"
- !CRS { serial: "0000", hostname: "127.0.0.1" }
"""


async def standard_array(
    overrides: Mapping[str, Any] | None = None,
    *,
    module: int = STANDARD_MODULE,
) -> tuple[CRS, _resonators.ResonatorCatalog]:
    """Create the standard simulated array and return its board and catalog.

    The catalog contains one resonator per channel at the simulator's initial
    bias frequency and amplitude. Names are derived from frequency for
    reproducibility with the same configuration.

    Args:
        overrides: Configuration values that override ``STANDARD_ARRAY``.
        module: Module on which to generate the array.

    Returns:
        tuple: ``(crs, catalog)`` after the board is resolved and the
        resonators are generated. UDP streaming is not started.
    """
    cfg = dict(STANDARD_ARRAY)
    if overrides:
        cfg.update(overrides)
    cfg = _config.apply_overrides(cfg)

    session = load_session(SESSION)
    try:
        crs = session.query(CRS).one()
        await crs.resolve()
        await crs.generate_resonators(cfg)

        nco = await crs.get_nco_frequency(module=module)
        tones = [
            nco + await crs.get_frequency(channel=channel, module=module)
            for channel in range(1, cfg["num_resonances"] + 1)
        ]
        # Named from the frequencies, so the same resonator has the same name in
        # every run and a test can say catalog["..."] and mean one of them.
        catalog = _resonators.ResonatorCatalog.from_frequencies(
            tones, module=module, amplitude=float(cfg["bias_amplitude"]),
            names=syllabic_names_from_frequency,
        )
        return crs, catalog
    except BaseException:
        session.close()
        raise
