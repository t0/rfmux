"""Building a hardware map from the network."""

import pytest

import rfmux
from rfmux.core import discovery

pytestmark = pytest.mark.portable


def _serials(hwm):
    return [d.serial for d in hwm.query(rfmux.CRS).order_by(rfmux.CRS.serial)]


@pytest.mark.parametrize("present, serials", [
    ([], []),
    (["0061", "0246"], ["0061", "0246"]),
    (["0061", "0061"], ["0061"]),   # advertised twice after a restart
])
def test_discover_maps_the_boards_present(monkeypatch, present, serials):
    monkeypatch.setattr(discovery, "boards", lambda wait: [
        discovery.Board(s, f"rfmux{s}.local", "192.0.2.1") for s in present])
    assert _serials(rfmux.HardwareMap.discover()) == serials


def test_localhost_is_one_board_at_localhost():
    crs = rfmux.HardwareMap.localhost().query(rfmux.CRS).one()
    assert crs.tuber_hostname == "localhost"
