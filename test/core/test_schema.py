#!/usr/bin/env -S PYTHONPATH=.. pytest-3 -v

"""
Schema tests.

This test script can be invoked in two ways:

- By itself, in your PC's current Python environment:

      ./test_schema.py

- As part of a complete regression test environment (exercising all test
  scripts and in a variety of different Python environments), without relying
  on a running CRS board:

      ~/rfmux$ ./test.sh
"""

import rfmux
import pytest
import sys
import textwrap
import types


@pytest.mark.portable
def test_hardware_map_with_single_board():
    s = rfmux.load_session(
        """
        !HardwareMap
        - !CRS { serial: "0024" }
        """
    )
    d = s.query(rfmux.CRS).one()
    assert d.serial == "0024"


@pytest.mark.portable
def test_hardware_map_with_single_crate():
    s = rfmux.load_session(
        """
        !HardwareMap
        - !Crate { serial: "001" }
        """
    )
    d = s.query(rfmux.Crate).one()
    assert d.serial == "001"


@pytest.mark.xfail(
    strict=True,
    reason="Crate slot indexing is unsupported. "
           "SimpleTuberObject.__getattr__ in the tuber-client package "
           "intercepts _items, so len() and "
           "iteration on a Dfmux proxy raise instead of reaching the "
           "mapping. A settled limitation, not a flake — strict=True so "
           "that fixing it fails here instead of quietly becoming an XPASS "
           "nobody notices.")
@pytest.mark.portable
def test_hardware_map_with_crate_slots_indexed_by_list():
    s = rfmux.load_session(
        """
        !HardwareMap
        - !Crate
          serial: "001"
          slots:
            - !CRS { serial: "0024" }
            - !CRS { serial: "0025" }
            - !CRS { serial: "0026" }
        """
    )

    c = s.query(rfmux.Crate).one()
    (d1, d2, d3) = s.query(rfmux.CRS).all()

    # Slots are 1-indexed, so there's some fixup to avoid starting at 0 like a
    # Python array naturally would.
    assert set(c.slots.slot) == {1, 2, 3}
    assert c.slot[1].serial == "0024"
    assert c.slot[2].serial == "0025"
    assert c.slot[3].serial == "0026"

    # Ensure dfmux objects have the expected serial numbers
    assert {d1.serial, d2.serial, d3.serial} == {"0024", "0025", "0026"}

    # Repeat test, but retrieve the serials at ORM level
    assert set(s.query(rfmux.CRS).serial) == {"0024", "0025", "0026"}

    # Ensure everyone agrees on crate serials
    assert {c.serial, d1.crate.serial, d2.crate.serial, d3.crate.serial} == {"001"}


@pytest.mark.portable
def test_hardware_map_with_wafer_and_resonator_csv(tmp_path):
    csvfile = tmp_path / "test.csv"

    # Create a CSV file describing a few Resonators. We'll load this below in
    # the HWM.
    csvfile.write_text(
        textwrap.dedent(
            f"""
                name\tbias_freq\tbias_amplitude
                steve\t100e6\t0.1
                nancy\t101e6\t0.2
            """
        ).strip()
    )

    s = rfmux.load_session(
        f"""
        !HardwareMap
        - !Wafer
          name: some_wafer
          resonators: !Resonators "{csvfile.as_posix()}"
        """
    )

    # Query the resonators, sorted by bias amplitude.
    r1, r2 = s.query(rfmux.Resonator).order_by(rfmux.Resonator.bias_amplitude).all()

    # Ensure we picked them up with the correct values. Note that type
    # conversion happens implicitly here - the CSV is just a bunch of strings.
    assert r1.name == "steve"
    assert r1.bias_freq == 100e6
    assert r1.bias_amplitude == 0.1
    assert r1.wafer.name == "some_wafer"

    assert r2.name == "nancy"
    assert r2.bias_freq == 101e6
    assert r2.bias_amplitude == 0.2
    assert r2.wafer.name == "some_wafer"


@pytest.mark.portable
def test_channels_know_the_resonators_mapped_to_them(tmp_path):
    """The mappings are loaded after the channels they concern."""
    (tmp_path / "resonators.csv").write_text("name\tbias_freq\nsteve\t100e6")
    (tmp_path / "mappings.csv").write_text(
        "resonator\treadout_channel\nw/steve\t0024/1/5")

    s = rfmux.load_session(
        f"""
        !HardwareMap
        - !CRS {{ serial: "0024" }}
        - !Wafer
          name: w
          resonators: !Resonators "{(tmp_path / 'resonators.csv').as_posix()}"
        - !ChannelMappings "{(tmp_path / 'mappings.csv').as_posix()}"
        """
    )
    channels = s.query(rfmux.CRS).one().module[1].channel
    assert channels[5].resonator.name == "steve"
    assert channels[6].resonator is None


@pytest.mark.portable
def test_a_flavour_hook_runs_for_its_own_document_alone(monkeypatch):
    """The mock's hook redirects every board of the map it is given."""
    given = []
    flavour = types.ModuleType("a_flavour")
    flavour.CRS = rfmux.CRS
    flavour.yaml_hook = given.append
    monkeypatch.setitem(sys.modules, "a_flavour", flavour)

    board = '- !CRS { serial: "0024" }'
    flavoured = f'!HardwareMap\n- !flavour "a_flavour"\n{board}'
    first = rfmux.load_session(flavoured)
    rfmux.load_session(f"!HardwareMap\n{board}")
    second = rfmux.load_session(flavoured)
    assert given == [first, second]


@pytest.mark.portable
def test_a_module_has_every_channel_unless_told_which():
    s = rfmux.HardwareMap()
    s.add(rfmux.CRS(serial="0024"))
    s.add(rfmux.CRS(serial="0025", modules=[
        rfmux.ReadoutModule(module=1, channels=[rfmux.ReadoutChannel(channel=7)])]))
    s.commit()

    every, one = s.query(rfmux.CRS).order_by(rfmux.CRS.serial)
    assert sorted(every.module) == list(range(1, 9))
    for module in every.modules:
        assert sorted(module.channel) == list(range(1, 1025))
    assert repr(every.module[2].channel[7]) == (
        "CRS(0024).ReadoutModule(2).ReadoutChannel(7)")
    assert list(one.module[1].channel) == [7]


if __name__ == "__main__":
    pytest.main([__file__])
