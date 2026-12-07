# rfmux Project Reference

## Project Overview

**rfmux** is the Python API for the t0.technology Control and Readout System (CRS), used to operate Kinetic Inductance Detectors (KIDs) for astrophysics and particle physics applications.

### Core Components
- **Python API** (`rfmux/core/`): Hardware abstraction for CRS boards
- **Tuning** (`rfmux/tuning/`): headless tuning: resonator catalogs, finding resonances, fits, bias finding, and `store`, which saves measurements
- **Algorithms** (`rfmux/algorithms/`): measurements on the board (network analysis, multisweep, noise, `empirically_calibrate_df`, streamer configuration, one-shot `trigger_capture`) and `apply_bias`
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
  example, tooltip, validation message and figure that cites it, and
  the tier counts when tests are added.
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

### Docstrings, Comments, and Messages

- Use consistent, precise names for concepts. Describe common inputs in
  ordinary language, such as "sweep section dictionaries."
- State what the function does, including whether inputs are modified in
  place. Use imperative wording for instructions to the caller.
- Use active or passive voice according to what reads naturally. Avoid
  making data or code concepts sound like actors. Prefer "If the residual
  exceeds the limit, the fitted parameters are retained" to "Fits that
  exceed the limit retain their parameters."
- Explain options with conditions: "If False, it is constrained near zero"
  rather than "False constrains it near zero."
- Keep the opening focused on purpose and important effects. Put failure
  details in notes or `Raises`. Error messages should identify the problem
  and, where useful, explain how to correct it.
- Prefer familiar words and complete explanations over compressed technical
  phrasing. Concision means reducing the reader's effort, not merely the
  word count. Remove decorative headers and comments that add no information.
- Check descriptions against the implementation: units, defaults, affected
  models, selection rules, ordering, and replacement behavior. For example,
  distinguish a middle frequency sample from the midpoint of a frequency range.
- Treat API changes separately from wording edits. Do not narrow supported
  inputs just to simplify a type annotation; document common forms clearly.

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
Every driver returns the same container: `{module_id: module_output}`, one output
per module, keyed by the board-and-module identifier `crs.module[m].index()`
returns. Each module output carries `schema_version`, `measurement`, `module`,
`dac_scale_dbm`, `call_params` and `results`.

A multisweep's `results` is `{step: {direction: {name: sweep}}}`: amplitude
step, sweep direction, resonator name. Use **sweep section** for one
resonator's measurement at one amplitude in one direction; **sweep** alone
can refer to a broader measurement, such as a full network analysis.
Each sweep section holds what was measured:

```python
{'channel', 'frequencies', 'iq_counts', 'iq_volts',
 'original_center_frequency', 'sweep_direction', 'sweep_amplitude',
 'sweep_amplitude_dbm'}
```

No phase (it is `np.angle(iq_counts)` where it is wanted) and no bias
frequency. Fit and Find Bias add the sweep's fits under `entry["fits"]`. Read it through the accessors rather than walking the nesting:

```python
from rfmux.tuning import collect_amplitude_iterations_for, find_iteration_matching_amplitude

sweeps = collect_amplitude_iterations_for(ms_module_output, "BOTA")   # {step: {direction: sweep}}
at_bias, step = find_iteration_matching_amplitude(ms_module_output, "BOTA")
```

Resonators are named, and the array a sweep was taken from is in the file:
`ResonatorCatalog.from_dict(ms_module_output["call_params"]["catalog"])`. The measurement
schedule is `AmplitudeSchedule.from_dict(ms_module_output["call_params"]["amp_schedule"])`.
A schedule can be in dBm (`units="dbm"`). For the normalized amplitudes, use
`schedule.resolve_steps(catalog, ms_module_output["dac_scale_dbm"])`. Each sweep also
records `sweep_amplitude` (normalized) and `sweep_amplitude_dbm`.
`take_netanal` and `multisweep` take `amp_units` (`"normalized"` or `"dbm"`,
in any case) and convert dBm with the DAC scale they read at the start.

An amplitude is a fraction of DAC full scale, and `module_output["dac_scale_dbm"]` is
what full scale was worth at the output on that module when the board was
asked: the setting less `BALUN_LOSS_DB`. That pair states a drive as a power
or a voltage, through
`convert_dacunits_to_dbm` / `convert_dacunits_to_volts` in
`core/transferfunctions.py`, which `BiasPoint.power_dbm` and every label in
Periscope go through. None where the board reported none.

### Unit Conversion (UnitConverter class)
- Raw ADC counts ↔ Volts ↔ dBm
- Use `convert_amplitude()` with `unit_mode` parameter
- Normalization at display time, preserve raw data. Normalizing states a
  trace against the drive it was taken at (divide by it, or subtract it in
  dBm), so traces at different amplitudes can be compared.
  Counts need only the drive; volts and dB need the module's DAC scale as well, so ask
  `UnitConverter.can_normalize()` for both the data and the axis label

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
  `converge_tones()` with each tone's previous currents to preserve hysteresis.
  `_tone_states` holds each tone's currents, cached solves and transient field.
  Off/clear commands immediately discard its state under the physics lock;
  array regeneration clears all states and tones before optional auto-bias.
- `envelope_dynamics` enables pulse ring-down; `rfmux/mock/kerr.py` supplies
  the driven resonator's linearized dynamics. Tones on the same module
  contribute twice the other tones' squared currents to each other's solve.
- Generated resonators stay inside `freq_start`/`freq_end`. Sample reads use
  the stream's clock while streaming, so they do not advance the pulse
  schedule beyond the stream. The mock's parent watcher also handles a
  blocked RPC when the parent dies (`rfmux/mock/server.py`).
- Reproducibility requires concrete `resonator_random_seed` in config

### Streaming
- Slow stream: ~38 kHz at dec=0, halving per stage, port 9876, `ReadoutPacket`
- PFB stream: ~2.44 MHz, port 9877, `PFBPacket`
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

### Threading
- Periscope: Qt event loop + asyncio integration
- Long operations: `QThread` with own asyncio loop
- h5py is not thread-safe: write from one thread

## File Structure

```
rfmux/
├── core/           # CRS, session, hardware_map, schema, resonators
├── tuning/         # catalogs, find resonances, fits, bias finding, store
├── algorithms/     # measurement/ (netanal, multisweep, noise, streamer
│                   #   config, trigger_capture), operation/ (apply_bias)
├── pulse_capture/  # detection engine, walk, sources, session, hdf5
├── tools/
│   └── periscope/  # GUI panels, dialogs, tasks, utils
├── mock/           # MockCRS, resonator physics
├── resonator_names/  # generated resonator names (syllables, R0001...)
├── streamer/       # C++ packet receiver
└── mr_resonator/   # Numba physics (subset of external lib)
```

## Testing

```bash
pytest --tier=quick                 # Edit loop: 2636 tests, ~6.5 min
pytest --tier=portable              # No CRS, no GUI: 1048 tests, ~13 s
pytest --tier=full                  # All 2674 that run without a board, ~16 min
pytest --tier=acquisition           # MockCRS server + real UDP: 38 tests, ~9.5 min (inside full)
pytest --tier=hardware --serial 0024  # 75 tests, needs a real CRS
pytest test/pulse_capture/          # One subsystem
python -m rfmux.tools.periscope     # Launch Periscope
```

`--tier` (defined in the root `conftest.py`) names an invocation; every tier
but `hardware`/`all` excludes the board tests. Optional capture and recording
checks require the fastrx extension and pygetdata as well as the test group.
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
