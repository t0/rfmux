"""py_get_pfb_samples needs nothing of a board but its remote calls."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

import rfmux

pytestmark = pytest.mark.portable


def _returns(value):
    async def call(*args, **kwargs):
        return value
    return call


def test_it_runs_on_a_thread_that_did_not_load_the_board():
    s = rfmux.HardwareMap()
    s.add(rfmux.CRS(serial="0024"))
    s.commit()
    crs = s.query(rfmux.CRS).one()
    i, q = np.random.default_rng(0).normal(size=(2, 2000))
    crs.get_nco_frequency = _returns(500e6)
    crs.get_frequency = _returns(1e6)
    crs.get_pfb_samples = _returns(SimpleNamespace(i=i, q=q))

    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(lambda: asyncio.run(
            crs.py_get_pfb_samples(2000, channel=1, module=1))).result()
    assert len(result.i) == 2000
