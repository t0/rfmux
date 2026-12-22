"""Boards resolve themselves when first used, against stub tuber servers."""

import asyncio
import http.server
import json
import rlcompleter
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import rfmux

pytestmark = pytest.mark.portable


class Board(http.server.ThreadingHTTPServer):
    """Answers as a board with one method, get_name."""

    def __init__(self, port=0, before_resolve=lambda: None):
        super().__init__(("127.0.0.1", port), Handler)
        self.hostname = f"127.0.0.1:{self.server_address[1]}"
        self.before_resolve = before_resolve
        self.resolves = 0
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def stop(self):
        self.shutdown()
        self.server_close()


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps([self.answer(c) for c in json.loads(body)]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def answer(self, call):
        if "method" in call:
            return {"result": self.server.hostname}
        self.server.before_resolve()
        self.server.resolves += 1
        return {"result": {"methods": {"get_name": {"__doc__": "Name"}},
                           "properties": {"UNITS": {"VOLTS": "volts"}}}}

    def log_message(self, *args):
        pass


@pytest.fixture
def boards():
    """Start a stub board; every one is stopped afterwards."""
    started = []

    def start(**kwargs):
        started.append(Board(**kwargs))
        return started[-1]

    yield start
    for b in started:
        b.stop()


def _session(*hostnames):
    s = rfmux.HardwareMap()
    s.add_all(rfmux.CRS(serial=str(i), hostname=h)
              for i, h in enumerate(hostnames))
    s.commit()
    return s


@pytest.mark.asyncio
async def test_a_board_is_usable_without_resolving_it(boards):
    b = boards()
    crs = _session(b.hostname).query(rfmux.CRS).one()
    assert await crs.get_name() == b.hostname
    assert crs.UNITS.VOLTS == "volts"
    with pytest.raises(AttributeError):
        crs.no_such_method


@pytest.mark.asyncio
async def test_a_constant_can_come_first(boards):
    crs = _session(boards().hostname).query(rfmux.CRS).one()
    units = crs.UNITS
    assert units.VOLTS == crs.UNITS.VOLTS == "volts"
    assert not hasattr(units, "FURLONGS")


@pytest.mark.asyncio
async def test_a_missing_method_fails_when_awaited(boards):
    crs = _session(boards().hostname).query(rfmux.CRS).one()
    with pytest.raises(AttributeError, match="no_such_method"):
        await crs.no_such_method()


@pytest.mark.asyncio
async def test_modules_and_queries_resolve_their_boards(boards):
    b = boards()
    assert await _session(b.hostname).query(rfmux.CRS).get_name() == [b.hostname]
    crs = _session(b.hostname).query(rfmux.CRS).one()
    assert await crs.module[1].get_name() == b.hostname


@pytest.mark.asyncio
async def test_boards_called_in_parallel_resolve_in_parallel(boards):
    # No board answers until all have been asked
    together = threading.Barrier(4, timeout=10)
    started = [boards(before_resolve=together.wait) for _ in range(4)]
    s = _session(*[b.hostname for b in started])
    names = await s.query(rfmux.CRS).get_name()
    assert set(names) == {b.hostname for b in started}


@pytest.mark.asyncio
async def test_only_the_board_used_is_asked(boards):
    used, unused = boards(), boards()
    s = _session(used.hostname, unused.hostname)
    crs = s.query(rfmux.CRS).filter_by(hostname=used.hostname).one()
    await crs.get_name()
    crs.UNITS.VOLTS
    assert (used.resolves, unused.resolves) == (1, 0)


@pytest.mark.asyncio
async def test_calls_that_first_use_a_board_together_ask_it_once(boards):
    b = boards()
    crs = _session(b.hostname).query(rfmux.CRS).one()
    calls = [asyncio.create_task(crs.get_name()) for _ in range(8)]
    await asyncio.sleep(0)   # all are waiting
    calls.pop(0).cancel()    # which is the others' business no more than this
    assert await asyncio.gather(*calls) == [b.hostname] * 7
    assert b.resolves == 1


@pytest.mark.asyncio
async def test_an_absent_board_can_be_retried(boards):
    absent = boards()
    port = absent.server_address[1]
    absent.stop()
    crs = _session(absent.hostname).query(rfmux.CRS).one()
    with pytest.raises(OSError):
        await crs.get_name()
    with pytest.raises(OSError):
        crs.UNITS.VOLTS
    boards(port=port)   # powered up
    assert await crs.get_name() == absent.hostname


def test_what_the_session_knows_needs_no_board(boards):
    b = boards()
    crs = _session(b.hostname).query(rfmux.CRS).one()
    repr(crs), repr(crs.get_name), crs.serial, crs.module[1], hasattr(crs, "_repr_html_")
    assert b.resolves == 0


@pytest.mark.parametrize("complete", ["crs.", "ds."])
def test_tab_completion_knows_a_boards_methods(boards, complete):
    ds = _session(boards().hostname).query(rfmux.CRS)
    names = rlcompleter.Completer({"ds": ds, "crs": ds.one()})
    assert names.complete(complete + "get_na", 0).startswith(complete + "get_name")


def test_tab_completion_does_not_wait_for_a_slow_board(boards):
    answer = threading.Event()
    ds = _session(boards(before_resolve=answer.wait).hostname).query(rfmux.CRS)
    crs = ds.one()
    for obj in (crs, ds):
        assert "serial" in dir(obj)
        assert "get_name" not in dir(obj)
    answer.set()
    for obj in (crs, ds):
        assert "get_name" in dir(obj)


def test_a_board_outside_any_session_resolves(boards):
    assert rfmux.CRS(serial="1", hostname=boards().hostname).UNITS.VOLTS == "volts"


def _in_a_thread(f):
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(f).result()


def test_another_thread_can_be_the_first_to_use_a_board(boards):
    b = boards()
    crs = _session(b.hostname).query(rfmux.CRS).one()
    assert _in_a_thread(lambda: asyncio.run(crs.get_name())) == b.hostname
    assert crs.UNITS.VOLTS == "volts"


def test_threads_can_first_use_a_board_together(boards):
    b = boards()
    crs = _session(b.hostname).query(rfmux.CRS).one()
    together = threading.Barrier(8)

    def use(i):
        together.wait()
        return crs.UNITS.VOLTS if i % 2 else asyncio.run(crs.get_name())

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(use, range(8))) == [b.hostname, "volts"] * 4
