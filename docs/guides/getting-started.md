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

# Call it
await crs.get_firmware_release()
```

A board is "resolved" when it is first used: its methods and constants are
retrieved from it. Awaiting a call does this without blocking, so boards that
are called in parallel (`await s.query(rfmux.CRS).get_firmware_release()`)
resolve in parallel, and a board that is not used is not contacted. If the
first use is a constant (`crs.UNITS.VOLTS`), Python blocks until the board
answers. Tab completion also resolves a board, and waits up to a second for
its names.

To resolve ahead of time, `await crs.resolve()`. Until a board resolves,
`hasattr(crs, ...)` is true of any name.

A session can also be made of the boards found on the local network (see
[CRS Board Discovery](networking.md#crs-board-discovery)):

```python
s = rfmux.HardwareMap.discover()
await s.query(rfmux.CRS).get_firmware_release()   # one for each board
```

It holds every board present at that moment, including any that somebody else
is using: name the serials in a script that changes settings.

On the board itself, `rfmux.HardwareMap.localhost()` is a session holding just
that board, with no need to know its serial.

## Mock Mode for Offline Development

Mock mode emulates CRS hardware and KID arrays without physical hardware:

```python
s = rfmux.load_session("""
!HardwareMap
- !flavour "rfmux.mock"
- !CRS { serial: "MOCK0001" }
""")

crs = s.query(rfmux.CRS).one()
```

For an interactive session, use the helper instead. It builds the session,
configures simulated resonators and starts streaming in one call:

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
└── Resonator            # Individual KID resonator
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
# Sweep 600 MHz - 1.1 GHz and return frequencies, iq_complex, phase_degrees
result = await crs.take_netanal(
    amp=0.001, fmin=0.6e9, fmax=1.1e9, npoints=50000, module=1
)
```

### Acquiring Samples

```python
# Get time-domain samples
samples = await crs.get_samples(num_samples=1000, channel=1, module=1)

# Python-based UDP receiver (platform-independent)
samples = await crs.py_get_samples(num_samples=1000, channel=1, module=1)
```

### Biasing KIDs

`bias_kids` takes multisweep results and biases each detector. It is not
registered on `CRS`: import it and pass `crs`.

```python
from rfmux.algorithms.measurement.bias_kids import bias_kids

sweeps = await crs.multisweep(
    center_frequencies=resonance_frequencies,
    span_hz=500e3, npoints_per_sweep=500, amp=0.001, module=1,
)
bias_results = await bias_kids(crs=crs, multisweep_results=sweeps, module=1)

# {detector_index: {"bias_frequency": ..., "df_calibration": ..., ...}}
```

The full sequence (sweep, unwrap cable delay, find resonances, multisweep, fit,
bias, measure noise) is documented and runnable in
`rfmux/reference-notebooks/Demos/simplified_tuning_flow.md`.

## IPython Integration

rfmux depends on the `awaitless` package, which lets you call coroutines in
IPython and Jupyter without writing `await`. `import rfmux` loads it for you
whenever it detects an IPython session. There is nothing to enable:

```python
# In IPython/Jupyter, these are equivalent:
await crs.get_firmware_release()
crs.get_firmware_release()  # awaitless supplies the await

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
  resonators: !Resonators
    csv_file: "resonators.csv"

- !ChannelMappings
  csv_file: "mappings.csv"
```

Common tags:
- `!HardwareMap` - Top-level hardware configuration
- `!CRS` - CRS board definition
- `!Wafer` - Detector wafer
- `!Resonator` - Individual resonator
- `!Resonators` - Bulk import from CSV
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
