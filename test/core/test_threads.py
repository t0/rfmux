#!/usr/bin/env -S PYTHONPATH=.. pytest-3 -v

"""
Threading tests.

SQLAlchemy has a rational threading model, with helpers that easily provide a
session-per-thread policy. These tests are intended to ensure we stay on the
straight and narrow path.

In hidfmux, HardwareMap objects were thinly wrapped SQLAlchemy Session objects.
However, this broke the threading model - a single Session object couldn't be
passed to threaded code.

Luckily, SQLAlchemy provides [1] a scoped_session object that defers
construction of the underlying Session and keeps a cached copy in thread-local
storage.  This should give us a single Session object per thread.

[1]: https://docs.sqlalchemy.org/en/20/orm/contextual.html#sqlalchemy.orm.scoped_session
"""

import asyncio
import contextlib
import gc
import os
import pytest
import rfmux
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

@pytest.mark.portable
def test_are_sessions_distinct_between_threads():
    '''Check that threads each get their own underlying Session / HardwareMap'''

    s = rfmux.load_session(
        """
        !HardwareMap
        - !CRS { serial: "0024" }
        """
    )

    results = []

    CHECKS = 2

    def call(hwm):
        # Convert the HWM from a scoped_session proxy into an actual
        # session. Otherwise, every thread gets the same proxy and our
        # checks fail even if the underlying calls would have been proxied.
        hwm = hwm()

        # Now pass this back to the main thread so we can check identities
        results.append(hwm)

    threads = [ threading.Thread(target=call, args=(s, )) for n in range(CHECKS) ]

    for t in threads:
        t.start()

    for t in threads:
        t.join()

    assert len(results) == CHECKS
    for j, x in enumerate(results):
        for k, y in enumerate(results):
            assert (j==k) ^ (x is not y), "Identical Session/HardwareMap objects found in different Threads!"


def in_a_thread(f):
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(f).result()


@pytest.fixture
def hwm():
    s = rfmux.HardwareMap()
    s.add(rfmux.Crate(serial="001", slots=[rfmux.CRS(serial="0024", slot=3)]))
    s.commit()
    return s


@pytest.mark.portable
def test_many_threads_can_query_a_hardware_map_at_once(hwm):
    together = threading.Barrier(20, timeout=20)

    def query(_):
        module = hwm.query(rfmux.CRS).one().module[1].module
        together.wait()  # with every session open
        return module

    with ThreadPoolExecutor(20) as pool:
        assert list(pool.map(query, range(20))) == [1] * 20
    assert hwm.query(rfmux.CRS).count() == 1


@pytest.mark.portable
def test_a_thread_can_read_while_another_writes(hwm):
    hwm.query(rfmux.CRS).one().slot = 4
    hwm.flush()  # a write transaction is open
    slot = lambda: hwm.query(rfmux.CRS).one().slot
    assert in_a_thread(slot) == 3
    hwm.commit()
    assert in_a_thread(slot) == 4


@pytest.mark.portable
def test_a_thread_can_commit_while_another_reads(hwm):
    def move():
        hwm.query(rfmux.CRS).one().slot = 4
        hwm.commit()

    rows = hwm.connection().exec_driver_sql("SELECT module FROM readout_modules")
    rows.fetchone()  # there are more
    in_a_thread(move)
    rows.close()
    hwm.rollback()
    assert hwm.query(rfmux.CRS).one().slot == 4


@pytest.mark.portable
def test_an_object_cannot_load_on_another_thread(hwm):
    crs = hwm.query(rfmux.CRS).one()
    with pytest.raises(RuntimeError, match="another thread"):
        in_a_thread(lambda: crs.module[1])
    assert crs.module[1].module == 1


@pytest.mark.portable
def test_a_board_can_be_named_on_another_thread(hwm):
    crs = hwm.query(rfmux.CRS).one()
    assert in_a_thread(lambda: repr(crs)) == "Crate(001).CRS(slot=3)"


@pytest.mark.portable
def test_a_macro_runs_on_another_thread_after_a_commit(hwm):
    @rfmux.macro(rfmux.CRS)
    async def answer(crs):
        return 42

    crs = hwm.query(rfmux.CRS).one()
    hwm.commit()  # unloads the board
    assert in_a_thread(lambda: asyncio.run(answer(crs))) == 42


@pytest.mark.portable
@pytest.mark.parametrize("collect", [gc.collect, lambda: in_a_thread(gc.collect)])
def test_an_unused_hardware_map_leaves_nothing_behind(
        collect, caplog, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    remove, removed = shutil.rmtree, []

    def rmtree(directory, **kwargs):
        if os.path.dirname(directory) == str(tmp_path):
            removed.append(os.listdir(directory))
        remove(directory, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    gc.collect()
    gc.disable()  # so that collect is what does it
    try:
        s = rfmux.HardwareMap()
        s.query(rfmux.CRS).all()
        assert list(tmp_path.iterdir())
        del s
        collect()
        collect()  # the first can revive a connection, to return it to its pool
    finally:
        gc.enable()
    assert not list(tmp_path.iterdir())
    # Closed first, as Windows needs: SQLite removes its log on closing
    assert removed == [["hardware_map.db"]]
    assert caplog.text == ""


@pytest.mark.portable
def test_a_hardware_map_in_use_at_exit_leaves_nothing_behind(tmp_path):
    code = (f"import tempfile; tempfile.tempdir = {str(tmp_path)!r}\n"
            "import rfmux\n"
            "s = rfmux.HardwareMap(); crs = s.query(rfmux.CRS).all()\n"
            "print(len(list(__import__('os').scandir(tempfile.tempdir))))")
    r = subprocess.run([sys.executable, "-c", code], text=True,
                       capture_output=True, check=True,
                       env={**os.environ, "CRS_EMBEDDED": "1"})
    assert (r.stdout.strip(), r.stderr) == ("1", "")
    assert not list(tmp_path.iterdir())


@pytest.mark.portable
def test_a_saved_hardware_map_is_loaded_as_a_copy(tmp_path):
    saved = tmp_path / "saved.db"
    s = rfmux.HardwareMap()
    s.add(rfmux.CRS(serial="0024", modules=[]))
    s.commit()
    with contextlib.closing(sqlite3.connect(saved)) as conn:
        s.connection().connection.driver_connection.backup(conn)

    for _ in range(2):  # the second sees none of what the first did
        copy = rfmux.HardwareMap(f"sqlite:///{saved}")
        assert [d.serial for d in copy.query(rfmux.CRS)] == ["0024"]
        copy.add(rfmux.CRS(serial="0025", modules=[]))
        copy.commit()
