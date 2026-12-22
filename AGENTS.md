# rfmux Project Reference

## Project Overview

**rfmux** is the Python API for the t0.technology Control and Readout System (CRS), used to operate Kinetic Inductance Detectors (KIDs) for astrophysics and particle physics applications.

### Core Components
- **Python API** (`rfmux/core/`): Hardware abstraction for CRS boards
- **Algorithms** (`rfmux/algorithms/`): KID measurement algorithms (network analysis, multisweep, df calibration, streamer configuration, one-shot `trigger_capture`)
- **Pulse capture** (`rfmux/pulse_capture/`): the trigger engine, its compiled per-sample walk (`walk.py`), the stream sources, the dual-stream session, coincidence events (`events.py`), the HDF5 record, and fastrx recordings read offline (`overlay.py`, and `recording_file.py` with numpy alone)
- **Periscope** (`rfmux/tools/periscope/`): Real-time PyQt6 GUI for data visualization
- **Streamer** (`rfmux/streamer/`): C++ extension for high-performance packet reception
- **Mock System** (`rfmux/mock/`): Physics-based CRS simulator with Numba JIT

## Development Setup

```bash
# Requires Python 3.10+, Git LFS
uv pip install -e .   # rebuilds the C++ extension

# Linux: Required for Periscope GUI
sudo apt-get install libxcb-cursor0

# Optional: Increase UDP buffer for long captures
sudo sysctl net.core.rmem_max=268435456
```

## After every change: the review pass

Every feature, bug fix or improvement gets this pass before it is
reported, without being asked. It is what the explicit review passes on
this project have kept asking for.

- **Claims against the code, not the summary.** Every statement in
  prose, comments, tooltips, docs and figures is checked against the
  source it describes: units, defaults, which stream, which attribute.
  A stale or wrong statement is a bug.
- **Measure, don't assert.** A performance or behaviour claim comes
  with a number from a run, before and after. The report says what was
  not verified and why (a port held, no board).
- **Net code.** Prefer deletion and simplification. If a change is
  growing a lot of new code, stop and say so. Never re-create what an
  existing path does (the toolchain, a helper, a kernel): call it.
- **Where code lives.** Orchestration and anything that can run
  headlessly lives in `rfmux/algorithms` or `rfmux/mock`; Periscope is
  a thin caller. A mock property is not a Periscope property. The one
  exception is Control mode's tone read and write in `tasks.py`: GUI
  only, kept as plain coroutines tested against the mock.
- **Comments say what and why**, never the history of how it got there
  ("used to", "previously"). Narrative belongs in the commit message.
  Minimal docstrings. The release note is a how-to, not a changelog.
- **Tests pin contracts, not re-enactments.** Assert what a caller
  relies on, one behaviour per test; incidental details (packet
  boundaries, dispatch counts) are not contracts unless stated. Every
  bug fix carries the test that fails without it.
- **No unnecessary dialogs or warnings.** Routine outcomes go to the
  status line or the console; a dialog is for a failure the user must
  act on. No artificial caps: use the system's value and warn if it is
  too low.
- **Defaults and docs move together.** Changing a default updates every
  example, tooltip, validation message and figure that cites it. Test
  counts and runtimes are deliberately rough (exact ones are
  merge-conflict magnets): never adjust them, and don't add exact ones.
- **Judgement calls are listed** in the report with the choice made, so
  they can be overruled.
- **Commit hygiene.** No attribution trailers. Stage explicit paths.
  Gate a commit on its test run in one command. Do not push unless
  asked.
- **The report** leads with what changed and what was measured, states
  what was left out and why, and shows test failures verbatim.

## Code Style & Conventions

### Python Style
- **4 spaces** indentation (vim modeline: `sts=4 ts=4 sw=4 tw=78 smarttab expandtab`)
- **Type annotations** on function signatures
- **snake_case** for functions/variables, **CamelCase** for classes
- **Leading underscore** for private/internal methods (`_helper_method`)
- Minimal docstrings; prefer self-documenting code

### Periscope GUI Patterns

**Panels** inherit from `QWidget + ScreenshotMixin`:
```python
class MyPanel(QtWidgets.QWidget, ScreenshotMixin):
    def __init__(self, parent=None, *, crs=None, dark_mode=False):
        super().__init__(parent)
        self._setup_ui()  # Calls _setup_toolbar(), _setup_plot_area()
```

**Toolbars**: Plain `QWidget` with `FlowLayout` from `layouts.py` (not
QToolBar), so controls wrap on a laptop screen; `grouped`/`labelled` there
keep a label with its control

**Tasks**: `QThread` subclasses with signal objects:
```python
class MyTaskSignals(QObject):
    progress = pyqtSignal(int, float)
    completed = pyqtSignal(dict)
    error = pyqtSignal(str)

class MyTask(QThread):
    def run(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        # ... async CRS operations
```

**Thread safety**:
- UI updates only in GUI thread (via signals)
- Use `queue.Queue` for GUI → worker thread data
- Use `pyqtSignal` for worker → GUI thread events

**File dialogs**: Use non-modal `dlg.open()` (not `exec()`) to prevent Linux hangs

### Naming Conventions
- `*Panel` - Dockable widget
- `*Dialog` - Modal configuration window
- `*Task` - Background QThread worker
- `*Signals` - Signal container for tasks
- `*Mixin` - Composable functionality

### Plot Colors (utils.py)
- `IQ_COLORS`: I="#3366CC" (blue), Q="#CC6633" (orange)
- `TABLEAU10_COLORS`: Default series colors
- `AMPLITUDE_COLORMAP_THRESHOLD = 3`: Use distinct colors if ≤3 amplitudes

## Key Architecture Patterns

### Data Flow
```
CRS Hardware → UDP Multicast → Streamer (C++) → Python API → Periscope
                                                    ↓
                                              Algorithms (async macros)
```

### Algorithm Registration (@macro decorator)
```python
from rfmux.core.hardware_map import macro

@macro(CRS, register=True)
async def my_algorithm(crs, module, channels, **params):
    # Called as: await crs.my_algorithm(module=1, channels=[1,2])
```
Without `register=True` the function is not attached to `CRS`: import it
and call `await my_algorithm(crs, module=1, channels=[1,2])`.

### Results Data Structure
`results_by_detector`: `{detector_id: {iteration_index: {data + amplitude, direction}}}`

**Critical**: Dictionary keys are indices, not frequencies. Extract actual values:
```python
# WRONG: freq = list(results.keys())[0]  # This is an index!
# CORRECT: freq = results[idx]['bias_frequency']
```

### Unit Conversion (UnitConverter class)
- Raw ADC counts ↔ Volts ↔ dBm
- Use `convert_amplitude()` with `unit_mode` parameter
- Normalization at display time, preserve raw data

### Session System
```python
# Export path in session folder
path = session_mgr.get_export_path("category", "label", ".pkl")
# Auto-appears in Session Browser panel
```

## Important Technical Notes

### MockCRS Physics
- `jit_physics.py` requires Numba; no Python fallback
- `compute_s21_parallel()` handles attenuation internally: do not apply it again
- Single convergence loop: `converged_lekid_parameters()`, run by
  `converge_tones()` for every tone of an evaluation at once, each seeded
  with the currents its resonators last had under it (the model's state
  memory) and stepped adaptively, so a bifurcated resonance is
  hysteretic: currents are a small fraction of Istar (a linewidth of
  shift is a 1e-4 change in Lk)
- `envelope_parameters()` gives each resonator's Kerr-resonator
  parameters (omega_r, kappa, K, D, c) from its linear response;
  `rfmux/mock/kerr.py` linearises about a driven state (rates, probe
  response, idler, gain); with `envelope_dynamics` on, a pulsed
  resonator's current rings down to each new steady state and the
  transient reaches the stream (visible at dec 0 and on PFB)
- Tones sharing a resonator each shift the resonance the others see:
  each tone's solve adds twice the other tones' |I|^2 per resonator
  (cross-phase modulation of an instantaneous nonlinearity), from the
  states they last left
- Reproducibility requires concrete `resonator_random_seed` in config
- Every generated resonator lies inside [`freq_start`, `freq_end`]
  (`RANGE_PAD`, `RANGE_REDRAWS` in `resonator_model.py`); a test array that
  needs resolvable neighbours in a narrow range sets a small `C_variation`
- The K0 and I0 fits in `jit_physics.py` are Abramowitz and Stegun, within
  2e-7 for every argument; resonators above 5 GHz build
- One pulse schedule serves the stream and `get_samples`, and it ignores
  any time at or before the latest it has seen; a read follows the stream's
  clock while one runs (`MockCRS._physics_time`)
- A mock server shuts down when the process that started it is gone
  (`PARENT_POLL_S` in `rfmux/mock/server.py`), so a crashed client leaves
  none behind

### Streaming
- Slow stream: ~38 kHz at dec=0, halving per stage, port 9876, `ReadoutPacket`
- PFB stream: ~2.44 MHz, port 9877, `PFBPacket`
- CIC1 stream (100 GbE): the slow stream at dec=0, group 239.192.0.4, port 9878, `ReadoutPacket`, from the board's eth1 (so not source-filtered by hostname: `parser -i IFACE --cic1`)
- `get_multicast_socket()` receives only the group it joins (Linux `IP_MULTICAST_ALL` off): the 100 GbE channel stream shares port 9876
- The C++ receiver hands Periscope and the PFB source one demuxed array per queue read (`pop_readout_batch`, `pop_pfb_batch`); the per-packet conversions remain the reference
- `get_multicast_socket()` uses `SO_REUSEPORT`, so several listeners can share the port
- Mock slow stream is generated a ~50 ms block of frames at a time (one
  physics call, one packet per frame); 100 tones run at real time
- Mock slow stream carries every module 1-4 with a configured channel
  (frequency, amplitude or phase set), module 1 if none; the mock PFB
  stream carries the module passed to `set_pfb_streamer`
- Mock streams to the same multicast group as hardware, with TTL 0 so it
  cannot leave the host. If multicast does not work on the machine it
  falls back to loopback unicast and prints which step failed
  (`check_multicast_loopback()` in `rfmux/streamer`)
- A mock module with a tone but no NCO set streams with the NCO read as 0 Hz

### Threading
- Periscope: Qt event loop + asyncio integration
- Long operations: `QThread` with own asyncio loop
- h5py is not thread-safe: write from one thread
- A hardware map may be used from any thread: each has its own session on the
  same data, and its own objects from it. An object belongs to the thread that
  queried it, and raises `RuntimeError` if it has to load anything on another
- The exception is a `CRS`, which another thread may be given to make remote
  calls with. Give it anything else it needs as plain values, or have it query
  the hardware map
- Do not lean on the GIL: state that two threads write needs a lock, a queue
  or a signal

## File Structure

```
rfmux/
├── core/           # CRS, session, hardware_map, schema
├── algorithms/     # measurement/ (fitting, multisweep, streamer config)
├── pulse_capture/  # detection engine, walk, sources, session, hdf5
├── tools/
│   └── periscope/  # GUI panels, dialogs, tasks, utils
├── mock/           # MockCRS, resonator physics
├── streamer/       # C++ packet receiver
└── mr_resonator/   # Numba physics (subset of external lib)
```

## Testing

Sizes and times below are deliberately rough orders of magnitude, with
room to grow. They never need adjusting when tests are added or removed.

```bash
pytest --tier=quick                 # Edit loop: > 1000 tests; ~1 minute
pytest --tier=portable              # No CRS, no GUI: > 100 tests; ~10 seconds
pytest --tier=full                  # All that run without a board: > 1000 tests; ~5 minutes
pytest --tier=acquisition           # MockCRS server + real UDP (inside full): > 10 tests; ~3 minutes
pytest --tier=hardware --serial 0024  # Needs a real CRS: > 50 tests
pytest test/pulse_capture/          # One subsystem
python -m rfmux.tools.periscope     # Launch Periscope
```

`--tier` (defined in the root `conftest.py`) names an invocation; every tier
but `hardware`/`all` excludes the board tests; on Linux with fastrx built and
the test group installed they report zero skips.
Markers tag tests: `portable`, `slow_acquisition`, `hardware`; the last is
applied automatically to anything using the `crs`/`live_session`/`serial`
fixtures, so don't add it by hand. A bare `pytest` runs the quick tier plus
~75 hardware skips: `addopts` in `pyproject.toml` deselects the acquisition
tests.
`full` contains `acquisition`; running both pays the slow set twice.

`test/` is organized into subdirectories mirroring the package under test
(`core/`, `streamer/`, `mock/`, `algorithms/`, `periscope/`, `notebooks/`),
plus `pulse_capture/` for the subsystem that spans algorithms and Periscope.
See `test/README.md` for the layout, markers, and Qt/notebook conventions.

Mock mode: `periscope MOCK`, or the mock connection in the startup dialog

## Common Tasks

### Add a new Periscope panel
1. Create `rfmux/tools/periscope/my_panel.py`
2. Inherit from `QWidget, ScreenshotMixin`
3. Implement `_setup_ui()`, `apply_theme()`
4. Add menu entry in `app.py`
5. Register with dock manager

### Add a new CRS algorithm
1. Create function in `rfmux/algorithms/measurement/`
2. Decorate with `@macro(CRS, register=True)`
3. Add to `__all__` in `algorithms/__init__.py`

### Debug pulse capture
- `pytest test/pulse_capture/` (assertions) or
  `pytest --tier=acquisition` (end to end, real UDP)
- Check `threshold_sigma` (default 5.0; 3-5 typical)
- Verify noise estimation with `estimate_noise_stats()`
