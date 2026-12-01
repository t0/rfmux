"""Firmware-dependent usable bandwidth."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rfmux.algorithms.bandwidth import allowed_nco_bandwidth_hz

pytestmark = [pytest.mark.portable, pytest.mark.asyncio]


@pytest.mark.parametrize("version, expected", [
    ("1.6.9", 500e6), ("r1.7.0", 500e6), ("1.7.0", 500e6),
    ("1.7.1", 2e9), ("r1.10.0", 2e9), ("v2.0.0", 2e9),
    ("1.8.0rc1", 500e6), ("1.8.0-rc.1", 500e6),
    ("v1.8.0-2ghz-rc2", 2e9),
    ("MOCK.1.0.0", 500e6), (None, 500e6),
])
@pytest.mark.parametrize("as_namespace", [False, True])
async def test_release_bandwidth(version, expected, as_namespace):
    release = {"version": version}
    if as_namespace:
        release = SimpleNamespace(**release)
    crs = SimpleNamespace(get_firmware_release=AsyncMock(return_value=release))
    assert await allowed_nco_bandwidth_hz(crs) == expected


@pytest.fixture
def board():
    from unittest.mock import Mock

    ctx = AsyncMock()
    ctx.__aenter__.return_value = ctx
    ctx.set_frequency = Mock()
    ctx.set_amplitude = Mock()
    return SimpleNamespace(
        get_firmware_release=AsyncMock(),
        get_dac_scale=AsyncMock(return_value=1.0),
        get_decimation=AsyncMock(return_value=6),
        get_samples=AsyncMock(return_value=SimpleNamespace(
            mean=SimpleNamespace(i=[1., 1.], q=[0., 0.]))),
        set_nco_frequency=AsyncMock(),
        tuber_context=lambda: ctx,
        module={1: SimpleNamespace(index=lambda: "crs0000_rmod1")},
    )


async def measure(board, driver, **kwargs):
    from rfmux.algorithms.measurement.multisweep import multisweep
    from rfmux.algorithms.measurement.take_netanal import take_netanal

    if driver == "multisweep":
        return await multisweep.__wrapped__(
            board, center_frequencies=[1e9, 1.6e9],
            npoints_per_sweep=2, amp=0.001, module=1, save=False, **kwargs)
    return await take_netanal.__wrapped__(
        board, fmin=1e9, fmax=1.6e9, npoints=4, max_chans=2,
        module=1, save=False, **kwargs)


@pytest.mark.parametrize("driver", ["multisweep", "netanal"])
@pytest.mark.parametrize("version, bandwidth", [
    ("1.7.0", 500e6), ("1.7.1", 2e9), ("v1.8.0-2ghz-rc2", 2e9),
])
async def test_measurement_regions_use_firmware_bandwidth(
    board, driver, version, bandwidth,
):
    board.get_firmware_release.return_value = {"version": version}
    result = await measure(board, driver)
    ncos = {call.args[0] for call in board.set_nco_frequency.call_args_list}
    assert len(ncos) == (2 if bandwidth == 500e6 else 1)
    for call in board.tuber_context().set_frequency.call_args_list:
        assert abs(call.args[0]) <= bandwidth / 2
    if driver == "netanal":
        assert result["crs0000_rmod1"]["call_params"]["max_span"] == bandwidth


@pytest.mark.parametrize("driver", ["multisweep", "netanal"])
@pytest.mark.parametrize("version, span", [
    ("1.7.0", 600e6), ("v1.8.0-2ghz-rc2", 2.1e9),
])
async def test_oversized_sweep_is_rejected_before_programming(
    board, driver, version, span,
):
    board.get_firmware_release.return_value = {"version": version}
    kwargs = {"span_hz" if driver == "multisweep" else "max_span": span}
    with pytest.raises(ValueError, match="usable NCO bandwidth"):
        await measure(board, driver, **kwargs)
    board.set_nco_frequency.assert_not_called()
    board.tuber_context().set_frequency.assert_not_called()
    board.tuber_context().set_amplitude.assert_not_called()


async def test_netanal_preserves_explicit_smaller_span(board):
    board.get_firmware_release.return_value = {"version": "v1.8.0-2ghz-rc2"}
    result = await measure(board, "netanal", max_span=500e6)
    assert result["crs0000_rmod1"]["call_params"]["max_span"] == 500e6
    assert len({c.args[0] for c in board.set_nco_frequency.call_args_list}) == 2
