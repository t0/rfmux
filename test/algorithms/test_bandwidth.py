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
    ("MOCK.1.0.0", 500e6), (None, 500e6),
])
@pytest.mark.parametrize("as_namespace", [False, True])
async def test_release_bandwidth(version, expected, as_namespace):
    release = {"version": version}
    if as_namespace:
        release = SimpleNamespace(**release)
    crs = SimpleNamespace(get_firmware_release=AsyncMock(return_value=release))
    assert await allowed_nco_bandwidth_hz(crs) == expected
