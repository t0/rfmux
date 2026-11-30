"""CRS board power and thermal monitor. Needs Python 3.8+ only.

    rfmux monitor [--port 8765] [--browser]
    python monitor.py [--port 8765] [--browser]    (a copy on its own)

Open http://localhost:8765, enter a serial (or the board's IP address or
hostname), press Start. The server records dump_housekeeping() at the
page's update rate until Stop.

Read only (the default) changes nothing on the board. Stress test also
sets, on each enabled module, a non-zero NCO, the maximum DAC scale
current and N_TONES small tones at random frequencies across
BANDWIDTH_HZ. A disabled module has no tones, its NCO at 0 Hz and the
DAC scale it had at Start; Stop, and Ctrl+C here, disable every module.

The board is driven with tuber calls (JSON over HTTP), the protocol rfmux
uses; the Calls tab lists them.
"""

import argparse
import csv
import http.server
import io
import json
import math
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

MODULES = (1, 2, 3, 4)
N_TONES = 1024
BANDWIDTH_HZ = 500e6
SEED = 0
PEAK_FRACTION = 0.5
CREST_FACTOR = 3.5  # rfmux.core.transferfunctions.CREST_FACTOR
# Same estimate as rfmux's take_netanal: peak = CREST_FACTOR * amp * sqrt(N / 2).
TONE_AMPLITUDE = PEAK_FRACTION / (CREST_FACTOR * math.sqrt(N_TONES / 2))
_rng = random.Random(SEED)
TONE_FREQS_HZ = [[_rng.uniform(-BANDWIDTH_HZ / 2, BANDWIDTH_HZ / 2)
                  for _ in range(N_TONES)] for _ in MODULES]
DAC_SCALE_MAX_A = 40.5e-3  # set_dac_scale's upper limit (crs-mkids crs_rfdc.cpp)


class BoardError(Exception):
    pass


class Board:
    """Tuber calls on a CRS: each call is {object, method, args, kwargs}."""

    def __init__(self, host: str):
        self.host = host
        self.url = f"http://{host}/tuber"

    def calls(self, calls, timeout: float = 60) -> list:
        body = json.dumps([{"object": "Dfmux", "method": m, "args": list(a),
                            "kwargs": k} for m, a, k in calls]).encode()
        req = urllib.request.Request(self.url, body, {
            "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
        except (urllib.error.URLError, OSError) as e:
            raise BoardError(f"Cannot reach {self.host}: {e}") from e
        if isinstance(out, dict):
            raise BoardError((out.get("error") or {}).get("message", str(out)))
        results = []
        for (m, _, _), r in zip(calls, out):
            if r.get("error"):
                raise BoardError(f"{m}: {r['error'].get('message', 'unknown error')}")
            results.append(r.get("result"))
        return results

    def __getattr__(self, method: str):
        return lambda *a, **k: self.calls([(method, a, k)])[0]


state = {"board": None, "thread": None, "halt": threading.Event(), "rows": [],
         "meta": {}, "error": None, "enabled": set(), "dac_scale_start_dbm": {},
         "rate_hz": 2.0, "stress": False, "nco_hz": None}
board_lock = threading.Lock()


def _flatten(hk: dict) -> dict:
    row = {"time": time.time(),
           "modules_on": "+".join(map(str, sorted(state["enabled"]))) or "none"}
    for group, prefix in (("temperatures", "T"), ("voltages", "V"),
                          ("currents", "I")):
        for name, value in hk[group].items():
            row[f"{prefix}:{name}"] = value
    # The board computes each current as power / voltage on the same rail.
    for name, amps in hk["currents"].items():
        row[f"P:{name}"] = amps * hk["voltages"][name]
    return row


def _poll(board: Board, halt: threading.Event):
    while not halt.is_set():
        t0 = time.monotonic()
        try:
            state["rows"].append(_flatten(board.dump_housekeeping()))
            state["error"] = None
        except Exception as e:
            state["error"] = str(e)
        halt.wait(max(0.0, 1 / state["rate_hz"] - (time.monotonic() - t0)))


def _stop_poll():
    if state["thread"]:
        state["halt"].set()
        state["thread"].join()
        state["thread"] = None


def _set_module(m: int, on: bool):
    b = state["board"]
    calls = [("clear_channels", (), {"module": m}),
             ("set_nco_frequency", (state["nco_hz"] if on else 0,), {"module": m})]
    if on:
        calls.append(("set_dac_scale", (DAC_SCALE_MAX_A, "AMPS"), {"module": m}))
        for ch, f in enumerate(TONE_FREQS_HZ[m - 1], start=1):
            calls.append(("set_frequency", (f,), {"channel": ch, "module": m}))
            calls.append(("set_amplitude", (TONE_AMPLITUDE,), {"channel": ch, "module": m}))
    else:
        calls.append(("set_dac_scale", (state["dac_scale_start_dbm"][m], "DBM"), {"module": m}))
    b.calls(calls)
    (state["enabled"].add if on else state["enabled"].discard)(m)


def _apply(enabled):
    for m in MODULES:
        _set_module(m, m in enabled)


def _set_rate(hz):
    hz = float(hz)
    if not hz > 0:
        raise ValueError("Update rate must be above 0 Hz")
    state["rate_hz"] = hz


def start(body: dict) -> dict:
    entry, stress = str(body["serial"]).strip(), bool(body.get("stress"))
    nco = float(body["nco_hz"]) if stress else None
    if stress and nco == 0:
        raise ValueError("NCO must be non-zero")
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", entry):
        raise ValueError("Serial, IP address or hostname only")
    _set_rate(body["rate_hz"])
    _stop_poll()
    if state["stress"]:
        _apply(set())
    # Digits only is a serial; anything else is an IP address or hostname.
    b = Board(f"rfmux{entry}.local" if entry.isdigit() else entry)
    firmware = b.get_firmware_release()["version"]
    starts = b.calls([("get_dac_scale", ("DBM",), {"module": m}) for m in MODULES])
    state.update(board=b, rows=[], error=None, nco_hz=nco,
                 dac_scale_start_dbm=dict(zip(MODULES, starts)),
                 stress=stress, enabled=set())
    attenuators = b.calls([("get_adc_attenuator", (), {"module": m}) for m in MODULES])
    state["meta"] = {
        "serial": entry,
        "host": b.host,
        "firmware": firmware,
        "mode": "stress test" if stress else "read only",
        "dac_scale_dbm": starts,
        "adc_attenuator_db": attenuators,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if stress:
        _apply(set(body["modules"]))
        on = sorted(state["enabled"])
        state["meta"].update(_stress_meta(b, nco, on))
    state["halt"] = threading.Event()
    state["thread"] = threading.Thread(target=_poll, args=(b, state["halt"]), daemon=True)
    state["thread"].start()
    return state["meta"]


def _stress_meta(b: Board, nco: float, on: list) -> dict:
    return {
        "nco_hz": nco,
        "tones_per_module": N_TONES,
        "tone_band_hz": [nco - BANDWIDTH_HZ / 2, nco + BANDWIDTH_HZ / 2],
        "tone_amplitude": TONE_AMPLITUDE,
        "tone_seed": SEED,
        "estimated_peak_fraction": PEAK_FRACTION,
        "dac_scale_on_amps": DAC_SCALE_MAX_A,
        "dac_scale_on_dbm": b.get_dac_scale("DBM", module=on[0]) if on else None,
    }


def modules(body: dict):
    if not state["stress"]:
        raise ValueError("Modules change the board in Stress test mode only: "
                         "choose it and press Start")
    _apply(set(body["modules"]))
    return sorted(state["enabled"])


def stop(body: dict):
    _stop_poll()
    if state["stress"]:
        _apply(set())
        state["stress"] = False
    return {"stopped": True}


def rate(body: dict):
    _set_rate(body["rate_hz"])
    return {"rate_hz": state["rate_hz"]}


def export_csv() -> bytes:
    buf = io.StringIO()
    for k, v in state["meta"].items():
        buf.write(f"# {k}: {v}\n")
    rows = list(state["rows"])
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue().encode()


POSTS = {"/api/start": start, "/api/stop": stop, "/api/modules": modules,
         "/api/rate": rate}


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str, extra: dict = {}):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        self._send(200, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/":
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/data":
            since = int(urllib.parse.parse_qs(url.query).get("since", ["0"])[0])
            self._json({"rows": state["rows"][since:], "meta": state["meta"],
                        "running": state["thread"] is not None,
                        "error": state["error"], "enabled": sorted(state["enabled"])})
        elif url.path == "/api/csv":
            name = (f"power_{state['meta'].get('serial', 'none').replace(':', '_')}_"
                    f"{time.strftime('%Y%m%d_%H%M%S')}.csv")
            self._send(200, export_csv(), "text/csv", {
                "Content-Disposition": f'attachment; filename="{name}"'})
        else:
            self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        handler = POSTS.get(self.path)
        if handler is None:
            return self._send(404, b"Not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            with board_lock:
                self._json(handler(body))
        except (ValueError, KeyError) as e:
            self._send(400, str(e).encode(), "text/plain")
        except BoardError as e:
            self._send(502, str(e).encode(), "text/plain")

    def log_message(self, *args):
        pass


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--browser", action="store_true",
                   help="open the page in the default browser")
    args = p.parse_args(argv)
    try:
        server = http.server.ThreadingHTTPServer(("", args.port), Handler)
    except OSError as e:
        raise SystemExit(f"Cannot use port {args.port} ({e}). "
                         f"Is the monitor already running? Try --port {args.port + 1}.")
    url = f"http://localhost:{args.port}"
    print(f"{url}  (Ctrl+C to stop; this also disables every module)")
    if args.browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state["stress"]:
            print("Disabling every module...")
            try:
                with board_lock:
                    stop({})
            except BoardError as e:
                print(e)


HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CRS Power Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>
:root { --bg:#fafafa; --fg:#1d1d1f; --muted:#6e6e73; --card:#fff; --line:#e3e3e6; --accent:#3366CC; --bad:#c0392b; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#151517; --fg:#ececf0; --muted:#9a9aa2; --card:#1f1f23; --line:#2e2e34; --accent:#6f9cf0; --bad:#ef6b5b; }
}
* { box-sizing: border-box; }
body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, sans-serif; }
header { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:12px; }
h1 { font-size:18px; margin:0 16px 0 0; }
input { width:7em; padding:6px; background:var(--card); color:var(--fg); border:1px solid var(--line); border-radius:6px; }
button { padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--fg); cursor:pointer; }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
#status { color:var(--muted); width:100%; }
#status.err { color:var(--bad); }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:8px; margin-bottom:12px; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px; }
.tile .k { color:var(--muted); font-size:12px; }
.tile .v { font-size:22px; font-variant-numeric:tabular-nums; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 560px), 1fr)); gap:8px; }
.plot { background:var(--card); border:1px solid var(--line); border-radius:8px; height:420px; }
.mods { display:flex; align-items:center; gap:0; }
.mods button { border-radius:0; margin-left:-1px; }
.mods button:first-of-type { border-radius:6px 0 0 6px; }
.mods button:last-of-type { border-radius:0 6px 6px 0; }
.mods button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
nav { display:flex; gap:4px; margin-bottom:12px; border-bottom:1px solid var(--line); }
nav button { border:none; border-bottom:2px solid transparent; border-radius:0; background:none; }
nav button.on { border-bottom-color:var(--accent); color:var(--accent); }
#calls { max-width:960px; }
#calls h2 { font-size:15px; margin:20px 0 6px; }
#calls table { border-collapse:collapse; width:100%; margin-bottom:8px; }
#calls td, #calls th { text-align:left; vertical-align:top; padding:5px 8px; border-bottom:1px solid var(--line); }
#calls td:first-child { width:42%; }
#calls th { color:var(--muted); font-weight:normal; font-size:12px; }
code { font:12px ui-monospace, monospace; background:var(--card); border:1px solid var(--line); border-radius:4px; padding:1px 4px; overflow-wrap:anywhere; }
#calls p { color:var(--muted); margin:4px 0 8px; }
</style>
</head>
<body>
<header>
  <h1>CRS Power Monitor</h1>
  <label>Serial or IP <input id="serial" placeholder="0109"></label>
  <label>Mode <select id="mode"><option value="read">Read only</option><option value="stress">Stress test</option></select></label>
  <label>NCO (MHz) <input id="nco" type="number" value="500" step="any"></label>
  <label>Update (Hz) <input id="rate" type="number" value="2" min="0.01" step="any"></label>
  <span class="mods" role="group" aria-label="Modules with a tone">Modules&nbsp;
    <button class="on" data-mod="1" aria-pressed="true">1</button><button class="on" data-mod="2" aria-pressed="true">2</button><button class="on" data-mod="3" aria-pressed="true">3</button><button class="on" data-mod="4" aria-pressed="true">4</button>
  </span>
  <button class="primary" id="start">Start</button>
  <button id="stop">Stop</button>
  <button id="csv">Export CSV</button>
  <button id="png">Export PNG</button>
  <div id="status">Not connected.</div>
</header>
<nav>
  <button class="on" data-tab="monitor">Monitor</button>
  <button data-tab="calls">Calls</button>
</nav>
<section id="calls" hidden>
  <p>Every board call the server makes, in order, and where each plotted value comes from. <code>m</code> runs over modules 1–4.</p>
  <p>The calls are tuber calls, the protocol rfmux uses. <code>d.method(args, key=value)</code> below is one call, sent as
    <code>{"object": "Dfmux", "method": "method", "args": [args], "kwargs": {"key": value}}</code>.
    A request is a JSON list of calls POSTed to <code>http://&lt;host&gt;/tuber</code>; the reply lists a
    <code>result</code> or an <code>error</code> for each call.</p>

  <p><b>Read only</b> (the default Mode) makes the read calls of steps 1, 3 and 4 and nothing else: the board is not changed.
    <b>Stress test</b> also makes the calls of steps 2 and 6, and the Modules buttons and NCO field apply only to it.</p>

  <h2>1. Connect (Start)</h2>
  <p>If a stress test is running, every module on its board is first disabled (step 2), which restores its DAC scale.</p>
  <table>
    <tr><th>Call</th><th>Purpose</th></tr>
    <tr><td><code>d.get_firmware_release()</code></td>
      <td>Check that the board answers, and save its firmware version. An entry of digits only is a serial, at host
        <code>rfmux&lt;serial&gt;.local</code>; any other entry is the host itself (IP address or hostname, with an optional <code>:port</code>).</td></tr>
    <tr><td><code>d.get_dac_scale("DBM", module=m)</code>, m = 1–4</td>
      <td>Save each module's DAC scale before any change. A disabled module goes back to this value.</td></tr>
  </table>

  <h2>2. Set the tones (Stress test: Start, and each Modules button press)</h2>
  <p>For each <b>enabled</b> module m (the Modules buttons; any of 1–4, or none):</p>
  <table>
    <tr><th>Call</th><th>Purpose</th></tr>
    <tr><td><code>d.clear_channels(module=m)</code></td><td>Remove all frequencies, phases and amplitudes on the module.</td></tr>
    <tr><td><code>d.set_nco_frequency(nco_hz, module=m)</code></td>
      <td>Set the NCO (NCO field, default 500 MHz). With no <code>target</code> this sets the DAC and the ADC NCO and picks the Nyquist zone.</td></tr>
    <tr><td><code>d.set_dac_scale(40.5e-3, "AMPS", module=m)</code></td>
      <td>Maximum DAC full-scale drive current, 40.5 mA: the upper limit that <code>set_dac_scale</code> accepts (<code>crs-mkids/c/src/crs_rfdc.cpp</code>).</td></tr>
    <tr><td><code>d.set_frequency(f[ch], channel=ch, module=m)</code><br>
      <code>d.set_amplitude(a, channel=ch, module=m)</code></td>
      <td>1,024 tones, one per channel (ch = 1–1024). <code>f[ch]</code> is drawn uniformly at random
      across NCO ± 250 MHz (500 MHz), a different set for each module, from Python's <code>random</code> with a fixed seed (<code>tone_seed</code> in the CSV).
      The same channels set the DAC tones and the ADC demodulators. Phases are not set.</td></tr>
  </table>
  <p>All the calls for one module (2,051 when enabled) go in one request.</p>
  <p>Tone amplitude <code>a = 0.5 / (CREST_FACTOR × √(1024 / 2)) ≈ 0.0063</code> of DAC full scale, so the summed tones peak at about 50 % of full scale.
    <code>CREST_FACTOR</code> = 3.5 is the rfmux default (<code>rfmux.core.transferfunctions</code>), and the peak estimate is the one rfmux's <code>take_netanal</code> uses.</p>
  <p>For each <b>disabled</b> module m: <code>d.clear_channels(module=m)</code>, <code>d.set_nco_frequency(0, module=m)</code>,
    then <code>d.set_dac_scale(&lt;value saved at Start&gt;, "DBM", module=m)</code>.
    Each sample stores the enabled modules in the <code>modules_on</code> CSV column (for example <code>1+3</code> or <code>none</code>).</p>
  <p>Not changed: <code>set_adc_attenuator</code>. Its value is read and saved for the record (step 3).</p>

  <h2>3. Record the conditions (Start, once)</h2>
  <table>
    <tr><th>Call</th><th>Saved as</th></tr>
    <tr><td><code>d.get_firmware_release()</code></td><td><code>firmware</code></td></tr>
    <tr><td>Values saved in step 1</td><td><code>dac_scale_dbm</code> (one value per module)</td></tr>
    <tr><td>Stress test: <code>d.get_dac_scale("DBM", module=&lt;first enabled module&gt;)</code></td><td><code>dac_scale_on_dbm</code> (the maximum, in dBm; empty if no module is enabled), with <code>dac_scale_on_amps</code> = 0.0405</td></tr>
    <tr><td><code>d.get_adc_attenuator(module=m)</code></td><td><code>adc_attenuator_db</code> (one value per module)</td></tr>
  </table>
  <p>These go in the <code>#</code> header lines of the CSV.</p>

  <h2>4. Read the sensors (at the Update rate, default 2 Hz)</h2>
  <table>
    <tr><th>Call</th><th>Returns</th></tr>
    <tr><td><code>d.dump_housekeeping()</code></td>
      <td><code>temperatures</code>, <code>voltages</code> and <code>currents</code>: one value for each member of
      <code>d.TEMPERATURE_SENSOR</code> (21), <code>d.VOLTAGE_SENSOR</code> (33) and <code>d.CURRENT_SENSOR</code> (10).
      One call; about 90 ms on 0109.</td></tr>
  </table>
  <p>On the board, <code>dump_housekeeping</code> calls these for each sensor (<code>crs-mkids/c/src/crs_hk.cpp</code>):</p>
  <table>
    <tr><th>Plot / CSV column</th><th>Board call</th><th>Hardware source</th></tr>
    <tr><td>Temperature <code>T:MB_*</code></td><td><code>get_motherboard_temperature(sensor)</code></td>
      <td>TMP421/TMP422 sensors next to each regulator, read through Linux hwmon (<code>temp1_input</code> = board, <code>temp2/3_input</code> = <code>_DIE</code>), m°C ÷ 1000. <code>MB_VCXO</code> and <code>MB_PLL1</code> come from the <code>pll1_tmp421</code> sensor.</td></tr>
    <tr><td>Temperature <code>T:RFSOC_PL</code>, <code>T:RFSOC_PS</code></td><td><code>get_motherboard_temperature(sensor)</code></td>
      <td>RFSoC internal monitor (<code>xilinx-ams</code>, IIO), <code>temp20</code> and <code>temp7</code>.</td></tr>
    <tr><td>Voltage <code>V:MB_*</code></td><td><code>get_motherboard_voltage(sensor)</code></td>
      <td>INA231 power monitor on each rail (<code>in1_input</code>), mV ÷ 1000. Measured at the regulator, not at the load.</td></tr>
    <tr><td>Voltage <code>V:RFSOC_*</code></td><td><code>get_motherboard_voltage(sensor)</code></td>
      <td>RFSoC internal monitor (<code>xilinx-ams</code>), <code>raw × scale ÷ 1000</code>. Measured at the RFSoC.</td></tr>
    <tr><td>Current <code>I:MB_*</code></td><td><code>get_motherboard_current(sensor)</code></td>
      <td>Calculated on the board as <code>get_motherboard_power(sensor) ÷ get_motherboard_voltage(sensor)</code>.
      Power is the INA231 <code>power1_input</code>, µW ÷ 10<sup>6</sup>.</td></tr>
  </table>

  <h2>5. Calculated on this computer</h2>
  <table>
    <tr><th>Value</th><th>Calculation</th></tr>
    <tr><td>Power <code>P:MB_*</code> (Power per rail plot)</td>
      <td><code>currents[rail] × voltages[rail]</code> for the 10 current rails. Because the board calculates current as power ÷ voltage,
      this is the INA231 power reading, the same as <code>d.get_motherboard_power(d.CURRENT_SENSOR.&lt;rail&gt;)</code>.</td></tr>
    <tr><td>Input power, current, voltage tiles</td><td>The latest <code>P:MB_VBP</code>, <code>I:MB_VBP</code>, <code>V:MB_VBP</code>. VBP is the board input rail, so it gives the total board power.</td></tr>
    <tr><td>Hottest sensor tile</td><td>The highest of the latest 21 temperatures.</td></tr>
    <tr><td>Temperature reference lines</td><td>70 °C (dotted) and 80 °C (dashed): the board and die maximums in <code>rfmux/tools/qc/test_crs_housekeeping.py</code>.</td></tr>
  </table>

  <h2>6. Stress test: Stop, or Ctrl+C in the monitor's window (disables every module m = 1–4)</h2>
  <table>
    <tr><th>Call</th><th>Purpose</th></tr>
    <tr><td><code>d.clear_channels(module=m)</code></td><td>Remove the tones.</td></tr>
    <tr><td><code>d.set_nco_frequency(0, module=m)</code></td><td>Set the NCO back to 0 Hz.</td></tr>
  </table>
</section>
<div id="monitor">
<div class="tiles">
  <div class="tile"><div class="k">Input power (VBP)</div><div class="v" id="t-p">–</div></div>
  <div class="tile"><div class="k">Input current (VBP)</div><div class="v" id="t-i">–</div></div>
  <div class="tile"><div class="k">Input voltage (VBP)</div><div class="v" id="t-v">–</div></div>
  <div class="tile"><div class="k">Hottest sensor</div><div class="v" id="t-t">–</div></div>
  <div class="tile"><div class="k">Elapsed</div><div class="v" id="t-e">–</div></div>
</div>
<div class="grid">
  <div class="plot" id="P"></div>
  <div class="plot" id="T"></div>
  <div class="plot" id="V"></div>
  <div class="plot" id="I"></div>
</div>
</div>
<script>
const $ = id => document.getElementById(id);
const rateHz = () => parseFloat($("rate").value);
const MAX_POINTS = 2000;
const PLOTS = { P: ["Power per rail", "W"], T: ["Temperature", "°C"], V: ["Voltage", "V"], I: ["Current", "A"] };
let rows = [], keys = {}, connected = false;
const modButtons = [...document.querySelectorAll("[data-mod]")];
const selected = () => modButtons.filter(b => b.classList.contains("on")).map(b => +b.dataset.mod);
function showModules(on) {
  for (const b of modButtons) {
    const v = on.includes(+b.dataset.mod);
    b.classList.toggle("on", v); b.setAttribute("aria-pressed", v);
  }
}
const modText = on => on.length ? "modules " + on.join(", ") : "no modules";
const stress = () => $("mode").value === "stress";
function showMode() {
  for (const b of modButtons) b.disabled = !stress();
  $("nco").disabled = !stress();
}
$("mode").onchange = showMode;
showMode();

const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function layout(id) {
  const [title, unit] = PLOTS[id];
  const l = {
    title: { text: title, font: { size: 14 } }, paper_bgcolor: css("--card"), plot_bgcolor: css("--card"),
    font: { color: css("--fg"), size: 11 }, margin: { l: 50, r: 10, t: 36, b: 36 },
    xaxis: { type: "date", gridcolor: css("--line") }, yaxis: { title: unit, gridcolor: css("--line") },
    legend: { font: { size: 9 } }, uirevision: id,
  };
  if (id === "T") l.shapes = [70, 80].map(y => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y,
    line: { color: css("--bad"), dash: y === 70 ? "dot" : "dash", width: 1 } }));
  return l;
}

function redraw() {
  if (!rows.length) return;
  // ponytail: every k-th sample, at most MAX_POINTS per line, hides spikes
  // between drawn samples; the CSV keeps every sample.
  const k = Math.ceil(rows.length / MAX_POINTS);
  const shown = rows.filter((_, i) => i % k === 0 || i === rows.length - 1);
  const t = shown.map(r => new Date(r.time * 1000));
  for (const id in PLOTS) {
    keys[id] ??= Object.keys(rows[0]).filter(k => k.startsWith(id + ":"));
    // Traces keep their order (so their colours); legendrank lists the
    // temperature sensors by their highest reading so far, hottest first.
    const hottest = id === "T" ? Object.fromEntries(keys.T.map(key => [key, rows.reduce((m, r) => Math.max(m, r[key]), -Infinity)])) : {};
    const traces = keys[id].map(key => ({
      x: t, y: shown.map(r => r[key]), name: key.slice(2), mode: "lines",
      line: { width: key.endsWith("VBP") ? 3 : 1.2 },
      legendrank: id === "T" ? 1000 - hottest[key] : undefined,
    }));
    Plotly.react(id, traces, layout(id), { displaylogo: false, responsive: true });
  }
  const r = rows.at(-1);
  $("t-p").textContent = r["P:MB_VBP"].toFixed(1) + " W";
  $("t-i").textContent = r["I:MB_VBP"].toFixed(2) + " A";
  $("t-v").textContent = r["V:MB_VBP"].toFixed(2) + " V";
  const hot = keys.T.reduce((a, k) => r[k] > r[a] ? k : a);
  $("t-t").textContent = r[hot].toFixed(1) + " °C";
  $("t-t").parentElement.querySelector(".k").textContent = "Hottest: " + hot.slice(2);
  const s = Math.round(r.time - rows[0].time);
  $("t-e").textContent = `${Math.floor(s / 60)}m ${s % 60}s`;
}

async function poll() {
  try {
    const d = await (await fetch("/api/data?since=" + rows.length)).json();
    rows.push(...d.rows);
    if (d.meta.serial) $("serial").value ||= d.meta.serial;
    const m = d.meta;
    connected = !!m.serial;
    if (connected) showModules(d.enabled);
    status(d.error ? "Read error: " + d.error :
      m.serial && !m.tones_per_module ? `${d.running ? "Recording" : "Stopped"} · ${m.serial} · ${m.firmware} · read only · ${rows.length} samples` :
      m.serial ? `${d.running ? "Recording" : "Stopped"} · ${m.serial} · ${m.firmware} · NCO ${m.nco_hz / 1e6} MHz · ${m.tones_per_module} tones of ${m.tone_amplitude.toFixed(4)} across ${m.tone_band_hz.map(f => f / 1e6).join("–")} MHz, DAC scale ${m.dac_scale_on_amps * 1e3} mA, on ${modText(d.enabled)} · ${rows.length} samples`
               : "Not connected.", !!d.error);
    if (d.rows.length) redraw();
  } catch (e) { status("Server unreachable: " + e, true); }
}

function status(msg, err = false) { $("status").textContent = msg; $("status").className = err ? "err" : ""; }

$("start").onclick = async () => {
  const serial = $("serial").value.trim();
  if (!serial) return status("Enter a serial number or IP address.", true);
  status(stress() ? `Connecting to ${serial} and setting tones…` : `Connecting to ${serial}…`);
  const r = await fetch("/api/start", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ serial, stress: stress(), nco_hz: parseFloat($("nco").value) * 1e6, modules: selected(), rate_hz: rateHz() }) });
  if (!r.ok) return status("Start failed: " + await r.text(), true);
  rows = []; keys = {};
  for (const id in PLOTS) Plotly.purge(id);
  poll();
};
for (const b of modButtons) b.onclick = async () => {
  b.classList.toggle("on");
  if (!connected) return showModules(selected());
  modButtons.forEach(x => x.disabled = true);
  const r = await fetch("/api/modules", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ modules: selected() }) });
  showMode();
  if (!r.ok) status("Module change failed: " + await r.text(), true);
  poll();
};
$("stop").onclick = async () => { await fetch("/api/stop", { method: "POST" }); poll(); };
$("csv").onclick = () => { location.href = "/api/csv"; };
$("png").onclick = async () => {
  if (!rows.length) return;
  const w = 1000, h = 450, top = 150, ids = Object.keys(PLOTS);
  const canvas = Object.assign(document.createElement("canvas"), { width: w * 2, height: top + h * 2 });
  const ctx = canvas.getContext("2d");
  const font = getComputedStyle(document.body).fontFamily;
  ctx.fillStyle = css("--bg"); ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = css("--fg"); ctx.font = `bold 22px ${font}`;
  ctx.fillText("CRS Power Monitor", 16, 32);
  ctx.fillStyle = css("--muted"); ctx.font = `15px ${font}`;
  ctx.fillText(`exported ${new Date().toLocaleString()}`, 260, 32);
  ctx.fillText($("status").textContent, 16, 58);
  const tiles = [...document.querySelectorAll(".tile")], tw = (canvas.width - 16) / tiles.length;
  tiles.forEach((t, i) => {
    const x = 16 + i * tw;
    ctx.fillStyle = css("--card"); ctx.strokeStyle = css("--line");
    ctx.fillRect(x, 72, tw - 12, 66); ctx.strokeRect(x, 72, tw - 12, 66);
    ctx.fillStyle = css("--muted"); ctx.font = `13px ${font}`;
    ctx.fillText(t.querySelector(".k").textContent, x + 10, 92);
    ctx.fillStyle = css("--fg"); ctx.font = `26px ${font}`;
    ctx.fillText(t.querySelector(".v").textContent, x + 10, 126);
  });
  await Promise.all(ids.map(async (id, i) => {
    const img = new Image();
    img.src = await Plotly.toImage(id, { format: "png", width: w, height: h });
    await img.decode();
    ctx.drawImage(img, (i % 2) * w, top + Math.floor(i / 2) * h);
  }));
  const a = document.createElement("a");
  a.download = `power_${$("serial").value}_${new Date().toISOString().slice(0, 19).replace(/:/g, "")}.png`;
  a.href = canvas.toDataURL("image/png");
  a.click();
};
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  document.querySelectorAll("nav button").forEach(x => x.classList.toggle("on", x === b));
  $("monitor").hidden = b.dataset.tab !== "monitor";
  $("calls").hidden = b.dataset.tab !== "calls";
  if (!$("monitor").hidden) for (const id in PLOTS) if (rows.length) Plotly.Plots.resize(id);
});
matchMedia("(prefers-color-scheme: dark)").onchange = () => { keys = {}; redraw(); };
poll();
let timer = setInterval(poll, 1000 / rateHz());
$("rate").onchange = async () => {
  if (!(rateHz() > 0)) return status("Update rate must be above 0 Hz.", true);
  clearInterval(timer);
  timer = setInterval(poll, 1000 / rateHz());
  const r = await fetch("/api/rate", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rate_hz: rateHz() }) });
  if (!r.ok) status("Rate change failed: " + await r.text(), true);
};
</script>
</body>
</html>
"""


try:
    import click
except ImportError:  # a copy run on its own needs the standard library only
    pass
else:
    @click.command(context_settings={"ignore_unknown_options": True,
                                     "help_option_names": []})
    @click.argument("args", nargs=-1, type=click.UNPROCESSED)
    def cli(args):
        """CRS board power and thermal monitor (a web page)."""
        main(list(args), prog="rfmux monitor")


if __name__ == "__main__":
    main()
