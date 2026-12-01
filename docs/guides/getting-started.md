# Getting Started with rfmux

This guide will walk you through basic usage patterns for rfmux.

## Hardware Map Sessions

rfmux models your hardware setup using SQLAlchemy ORM objects. You create a session from YAML configuration:

```python
import rfmux

# Load hardware map from YAML
s = rfmux.load_session('!HardwareMap [ !CRS { serial: "0033" } ]')

# Query for CRS board
crs = s.query(rfmux.CRS).one()

# Resolve remote connection (async)
await crs.resolve()
```

## Mock Mode for Offline Development

Mock mode emulates CRS hardware and KID arrays without physical hardware:

```python
s = rfmux.load_session("""
!HardwareMap
- !flavour "rfmux.mock"
- !CRS { serial: "MOCK0001" }
""")

crs = s.query(rfmux.CRS).one()
await crs.resolve()
```

For an interactive session, use the helper instead. It builds the session,
resolves it, configures simulated resonators and starts streaming in one call:

```python
from rfmux.mock.helpers import create_mock_crs

crs = await create_mock_crs(module=1, config={"num_resonances": 10})
```

Start one simulation per machine: a second `create_mock_crs()` is a second,
unrelated simulation streaming to the same UDP port. Attach to a running one
by hostname.

Mock mode emulates:
- KID non-linear inductance
- Tuning algorithms
- Signal processing at baseband
- Real-time visualization

## Hardware Hierarchy

rfmux models hardware with SQLAlchemy ORM:

```python
Crate                    # Physical crate containing CRS boards
└── CRS                  # Control and Readout System board (identified by serial number)
    └── ReadoutModule    # Module on a CRS board (1-4 per board)
        └── ReadoutChannel  # Individual channel (1-1024 per module)

Wafer                    # Detector wafer
└── HWMResonator         # Individual KID resonator (hardware-map row)
    └── ChannelMapping   # Maps resonators to readout channels
```

Query examples:

```python
# Get a specific CRS board
crs = s.query(rfmux.CRS).filter_by(serial="0033").one()

# Get all modules on a CRS
modules = s.query(rfmux.ReadoutModule).filter_by(crs=crs).all()

# Get one channel, or a set of them
channel = s.query(rfmux.ReadoutChannel).filter_by(
    module=modules[0], channel=1
).one()

channels = s.query(rfmux.ReadoutChannel).filter(
    rfmux.ReadoutChannel.module == modules[0],
    rfmux.ReadoutChannel.channel.in_([1, 2, 3]),
).all()
```

## Common Operations

### Network Analysis

Most measurement algorithms are registered on the CRS object, so you call them
as methods rather than importing them. `module` is keyword-only:

```python
# Sweep 600 MHz - 1.1 GHz
netanal = await crs.take_netanal(
    amp=0.001, fmin=0.6e9, fmax=1.1e9, npoints=50000, module=1
)

# Keyed by module, one entry per module swept, the way every measurement
# algorithm returns its results. Under each module's output is what it measured.
trace = netanal[crs.module[1].index()]["results"]
frequencies, iq_counts = trace["frequencies"], trace["iq_counts"]
```

### Acquiring Samples

```python
# Get time-domain samples
samples = await crs.get_samples(num_samples=1000, channel=1, module=1)

# Python-based UDP receiver (platform-independent)
samples = await crs.py_get_samples(num_samples=1000, channel=1, module=1)
```

### Biasing KIDs

Bias finding works on a catalog of resonators: find the dips in a network
analysis, sweep each resonator at several readout powers, and let
`find_bias_points` choose each one's bias. `crs.apply_bias` sets the tones and
saves a `bias_catalog` file of what it applied.

```python
from rfmux.tuning import (AmplitudeSchedule, BiasReport, find_bias_points,
                          find_resonances_in_netanal)

module_id = crs.module[1].index()
catalog = find_resonances_in_netanal(netanal[module_id]).to_catalog(
    module=1, amplitude=0.001)

sweeps = await crs.multisweep(
    catalog, span_hz=100e3, npoints_per_sweep=201,
    amp=AmplitudeSchedule.ramp(0.002, 0.032, 5),
    sweep_direction=("upward", "downward"),
)
find_bias_points(sweeps[module_id])
report = BiasReport.from_dict(sweeps[module_id]["bias_report"])
bias_path = await crs.apply_bias(report.catalog)

# Each bias point: frequency_hz, amplitude, bias_power_dbm, dI_df and dQ_df,
# and the sweep it was read from with that sweep's fits.
```

The amplitudes above are normalized DAC values. To give them in dBm, use
`amp_units=crs.UNITS.DBM` with `take_netanal` or `multisweep`, or
`AmplitudeSchedule.ramp(-60, -40, 5, units="dbm")`. The algorithm converts dBm
with the DAC scale that it reads from the board when it starts.

The full sequence (network analysis, find resonances, multisweep, bias finding,
apply, measure noise) is documented and runnable in
`rfmux/reference-notebooks/Demos/simplified_tuning_flow.md`, and step by step
in `network_analysis_find_resonances.md`, `multisweep.md` and `bias_finding.md`.

## IPython Integration

rfmux depends on the `awaitless` package, which lets you call coroutines in
IPython and Jupyter without writing `await`. `import rfmux` loads it for you
whenever it detects an IPython session. There is nothing to enable:

```python
# In IPython/Jupyter, these are equivalent:
await crs.resolve()
crs.resolve()  # awaitless supplies the await

# In a plain .py script neither applies: use asyncio.run() around an async main().
```

## YAML Configuration Tags

Custom YAML tags define hardware:

```yaml
!HardwareMap
- !CRS
  serial: "0033"
  hostname: "rfmux0033.local"

- !Wafer
  name: "test_wafer"
  hwm_resonators: !HWMResonators
    csv_file: "resonators.csv"

- !ChannelMappings
  csv_file: "mappings.csv"
```

Common tags:
- `!HardwareMap` - Top-level hardware configuration
- `!CRS` - CRS board definition
- `!Wafer` - Detector wafer
- `!HWMResonators` - Bulk import of resonators from CSV
- `!ChannelMappings` - Channel-to-resonator mappings from CSV
- `!flavour "rfmux.mock"` - Enable mock mode

## Board Power and Thermal Monitor

`rfmux monitor` serves a web page that loads a CRS board and records its
temperatures, voltages, currents and rail power:

```bash
rfmux monitor              # then open http://localhost:8765
rfmux monitor --browser    # open the page in the default browser
rfmux monitor --port 8766  # use a different port
```

Enter a serial or the board's IP address and press Start. The monitor
reads `dump_housekeeping()` at the Update rate (default 2 Hz) until Stop.
Export CSV saves every sample; the Calls tab lists each board call.

The Mode is Read only by default: the monitor only reads, and the board is
not changed. Stress test also sets, on each enabled module (buttons 1-4),
the NCO (default 500 MHz), the maximum DAC scale and 1024 small tones at
random frequencies across NCO ± 250 MHz.

**A stress test clears the tones on every module, enabled or not, and sets
the NCO of each module it does not enable to 0 Hz. Stop and Ctrl+C clear
every module and set its NCO to 0 Hz; only the DAC scale is restored.** Do
not run a stress test on a board that is in use.

`rfmux/tools/monitor.py` needs only the Python standard library, so a copy
of that one file also runs on a machine without rfmux: `python monitor.py`.

## Network Configuration

For reliable data streaming, you may need to increase UDP receive buffer sizes and configure multicast. See the [Networking Guide](networking.md) for platform-specific instructions.

## Next Steps

- Launch Periscope for real-time visualization: `uv run periscope` (or
  `periscope`; `periscope MOCK` runs it on a simulated board)
- [Configure networking](networking.md) for optimal data streaming
- [Flash firmware](firmware.md) to update CRS boards
- [Capture detector pulses](pulse-capture.md) in Periscope or from a script
- Work through the runnable reference notebooks in
  `rfmux/reference-notebooks/Demos/` (`simplified_tuning_flow.md`,
  `pulse_capture.md`); `rfmux/reference-notebooks/README.md` says how to
  open them.
